"""Add fixed Gaussian controls to the archived v3 real candidate exposure pairs.

No HDF5 writes, re-registration, intensity matching, or CNN reinference.
Image metrics follow the original measured-pair convention (not synthetic v2).
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import skimage
from benchmark_archived_smoothers import METHODS, SIGMAS, smooth, write_csv
from validate_fidelity import EDGE_ESTIMATOR_PROTOCOL, edge_metrics, load_cut, sha256_file

from dccnn_arpes.evaluation import metrics as pair_metrics
from dccnn_arpes.evaluation.real_pairs import count_rate_normalize

PROTOCOL = "archived_real_fixed_gaussian_controls_v1"


def _conduct_comparison(low, high, cnn, window: tuple[float, float]) -> list[dict]:
    values = np.asarray(low.values, dtype=np.float64)
    input_sum = float(values.sum())
    reference_sum = float(np.sum(high.values))
    if not (input_sum > 0 and reference_sum > 0):
        raise ValueError("require positive full-image input and reference sums")
    ref_edge = edge_metrics(high, window)
    anchor = ref_edge["fit_anchor_ef"] if ref_edge["fit_ok"] else None
    methods = (low, *(low.copy(data=smooth(values, sigma)) for sigma in SIGMAS), cnn)
    results = []
    for method, candidate in zip(METHODS, methods, strict=True):
        # Also enforces exact grid/coordinate alignment; discard legacy whole-image
        # peak diagnostics. Physical parameters below use the separate v3 edge gate.
        image = pair_metrics.evaluate_pair(low, candidate, high)
        edge = edge_metrics(candidate, window, anchor_ef=anchor)
        candidate_sum = float(np.sum(candidate.values))
        fit_ok = bool(ref_edge["fit_ok"] and edge["fit_ok"])
        results.append({
            "method": method, "nrmse": image["nrmse"], "ssim": image["ssim"],
            "output_to_low_sum": candidate_sum / input_sum,
            "output_to_high_sum": candidate_sum / reference_sum,
            "fit_ok": fit_ok, "fit_reason": edge["fit_reason"] if ref_edge["fit_ok"] else "reference fit invalid",
            "ef_shift_meV": 1000 * (edge["ef_fit"] - ref_edge["ef_fit"]) if fit_ok else None,
            "width_rel_err": edge["w_fit"] / ref_edge["w_fit"] - 1 if fit_ok else None,
        })
    return results


def _verify_original(row: dict, item: dict) -> None:
    prefix = {"identity": "raw", "cnn": "den"}[item["method"]]
    if item["fit_ok"] != row[f"{prefix}_fit_ok"] or item["fit_reason"] != row[f"{prefix}_fit_reason"]:
        raise ValueError("stored fit validity/reason does not match recomputation")
    for key, atol in (("ef_shift_meV", 1e-4), ("width_rel_err", 1e-5)):
        prior, now = row[f"{prefix}_{key}"], item[key]
        if prior is None:
            if now is not None:
                raise ValueError(f"previously invalid {key} has a number")
        elif now is None or not np.isclose(prior, now, rtol=0.0, atol=atol):
            raise ValueError(f"stored {key} does not match recomputation")
    for key, old in (("output_to_low_sum", row["den_to_low_integral_ratio"] if prefix == "den" else 1.0),
                     ("output_to_high_sum", row[f"{prefix}_to_reference_integral_ratio"])):
        if not np.isclose(item[key], old, atol=1e-7, rtol=1e-7):
            raise ValueError(f"stored {key} does not match recomputation")


def plot_results(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"identity": "Untreated", "gaussian_0.5px": "Gaussian 0.5 px",
              "gaussian_1px": "Gaussian 1 px", "cnn": "CNN"}
    pairs = list(dict.fromkeys(row["pair_id"] for row in rows))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), layout="constrained")
    for ax, key, label in zip(axes, ("nrmse", "ssim"),
                             ("NRMSE (reference range)", "SSIM (uniform window)"), strict=True):
        for i, (method, color, marker) in enumerate(zip(METHODS,
                ("#6f6f6f", "#0072b2", "#009e73", "#d55e00"), ("o", "s", "D", "^"), strict=True)):
            selected = {row["pair_id"]: row[key] for row in rows if row["method"] == method}
            ax.scatter(np.arange(len(pairs)) + (i - 1.5)*0.13, [selected[p] for p in pairs],
                       label=titles[method], color=color, marker=marker, s=37)
        ax.set_xticks(range(len(pairs)), pairs)
        ax.set_ylabel(label)
        ax.set_xlabel("Candidate exposure pair")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Measured candidates: A2a and A2b share one high-exposure reference", fontsize=12)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(out / "real_pair_controls.png", dpi=180)
    fig.savefig(out / "real_pair_controls.pdf")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-summary", type=Path, required=True, help="Archived real-pair v3 summary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source = args.edge_summary.resolve(strict=True)
    archive = json.loads(source.read_text(encoding="utf-8"))
    if (archive["estimator_protocol"] != EDGE_ESTIMATOR_PROTOCOL
            or archive["thinning_protocol"] is not None or archive["same_spot_and_I0_verified"] is not False):
        raise ValueError("expected real candidate-pair v3 summary with unverified same spot and I0")
    if tuple(archive["alpha_window"]) != (-2.0, 6.0):
        raise ValueError("expected the archived -2 to +6 degree evaluation window")
    run_path = Path(archive["pipeline_run_path"]).resolve(strict=True)
    out = args.output.resolve()
    for input_root in (source.parent, run_path.parent):
        if out == input_root or out in input_root.parents or input_root in out.parents:
            raise ValueError("output must not overlap either archive")
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {out}")
    if sha256_file(run_path) != archive["pipeline_run_sha256"]:
        raise ValueError("pipeline run SHA-256 mismatch")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    checkpoint = Path(run["checkpoint"])
    if sha256_file(checkpoint) != archive["pipeline_checkpoint_sha256"]:
        raise ValueError("checkpoint SHA-256 mismatch")
    pairs = archive["pairs"]
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("archive must define a non-empty list of curated pairs")
    seen_ids: set[str] = set()
    for p in pairs:
        pid = p.get("pair_id")
        if not pid or pid in seen_ids:
            raise ValueError(f"duplicate or missing pair_id in archive: {pid!r}")
        seen_ids.add(pid)
        if not (0 < p["low_sweeps"] < p["high_sweeps"]):
            raise ValueError(f"invalid sweep counts for pair {pid!r}")
    results, manifest = [], []
    for prior in pairs:
        low, high = prior["low"], prior["high"]
        root = run_path.parent
        paths = {"low": root / "raw_h5" / f"{low}.h5", "high": root / "raw_h5" / f"{high}.h5",
                 "den": root / "denoised" / f"{low}_denoised.h5"}
        receipt = {key: prior[key] for key in ("pair_id", "low", "high", "low_sweeps", "high_sweeps")}
        arrays = []
        for key, path in paths.items():
            if path.resolve(strict=True) != Path(prior[f"{key}_path"]).resolve(strict=True):
                raise ValueError(f"unexpected archive path for {prior['pair_id']}/{key}")
            digest = sha256_file(path)
            if digest != prior[f"{key}_sha256"]:
                raise ValueError(f"archived HDF5 SHA-256 mismatch for {prior['pair_id']}/{key}")
            receipt.update({f"{key}_path": str(path), f"{key}_sha256": digest})
            sweeps = prior["high_sweeps" if key == "high" else "low_sweeps"]
            arrays.append(count_rate_normalize(load_cut(path), sweeps))
        receipt["energy_step_meV"] = float(1000 * np.median(np.diff(arrays[1].eV)))
        receipt["angle_step_deg"] = float(np.median(np.diff(arrays[1].alpha)))
        manifest.append(receipt)
        for item in _conduct_comparison(*arrays, tuple(archive["alpha_window"])):
            if item["method"] in ("identity", "cnn"):
                _verify_original(prior, item)
            results.append({"pair_id": prior["pair_id"], "low": low, "high": high, **item})
    info = {"protocol": PROTOCOL, "created_utc": datetime.now(UTC).isoformat(),
            "status": "post-hoc measurement comparison; neither spot nor I0 verified",
            "source": str(source), "source_sha256": sha256_file(source), "pipeline_run_sha256": sha256_file(run_path),
            "checkpoint_sha256": sha256_file(checkpoint), "thinning_protocol": None,
            "gaussian": {"sigma_px_both_axes": SIGMAS, "mode": "reflect", "truncate": 4.0, "dtype": "float64"},
            "sweep_normalization": "low and CNN / low sweeps; reference / high sweeps; no further scaling",
            "nrmse": "RMSE / (high-reference max - min); not the synthetic reference-standard-deviation convention",
            "ssim": "high-reference range; 7-pixel uniform window on these cuts; not Gaussian-weighted",
            "intensity": "plain sum of sweep-normalized pixels; output/input and output/high separated",
            "estimator_protocol": EDGE_ESTIMATOR_PROTOCOL, "alpha_window": archive["alpha_window"],
            "script_sha256": sha256_file(Path(__file__)),
            "smoother_script_sha256": sha256_file(Path(__file__).with_name("benchmark_archived_smoothers.py")),
            "edge_script_sha256": sha256_file(Path(__file__).with_name("validate_fidelity.py")),
            "image_metrics_sha256": sha256_file(Path(pair_metrics.__file__)),
            "numpy": np.__version__, "scipy": scipy.__version__, "skimage": skimage.__version__}
    payload = json.dumps({"protocol": info, "manifest": manifest, "rows": results}, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    write_csv(out / "scores.csv", results)
    plot_results(results, out)
    print(f"Verified archived hashes and v3 scores; wrote {len(results)} method rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
