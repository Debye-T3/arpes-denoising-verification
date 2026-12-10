"""Post-hoc fixed Gaussian controls on archived Poisson-v2 / edge-v3 inputs.

Read-only with respect to the archive. Reuses exact saved CNN predictions, checks
all archived inputs against the recorded Poisson generator, and reports every
condition. No sigma selection, renormalization, new training, or timing claims.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
import xarray as xr
from scipy.ndimage import gaussian_filter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import validate_fidelity as fidelity

BENCHMARK_PROTOCOL = "archived_fixed_gaussian_controls_v1"
SIGMAS = (0.5, 1.0)
METHODS = ("identity", "gaussian_0.5px", "gaussian_1px", "cnn")


def smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Fixed isotropic pixel-space smoothing, float64, reflect boundaries."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("smoothing requires finite two-dimensional data")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    return gaussian_filter(array, sigma=sigma, mode="reflect", truncate=4.0)


def metrics(reference: xr.DataArray, candidate: xr.DataArray, input_sum: float,
            truth_edges: dict, alpha_window: tuple[float, float]) -> dict:
    xr.align(reference, candidate, join="exact")
    x = np.asarray(reference.values, dtype=np.float64)
    y = np.asarray(candidate.values, dtype=np.float64)
    if x.shape != y.shape or not np.isfinite(y).all() or input_sum <= 0:
        raise ValueError("unaligned/nonfinite candidate or nonpositive input integral")
    std = float(np.std(x)) or 1.0
    anchor = truth_edges["fit_anchor_ef"] if truth_edges["fit_ok"] else None
    edges = fidelity.edge_metrics(candidate, alpha_window, anchor_ef=anchor)
    if not truth_edges["fit_ok"]:
        edges.update(fit_ok=False, fit_reason="reference fit invalid")
    fit_ok = bool(truth_edges["fit_ok"] and edges["fit_ok"])
    return {
        "nrmse": float(np.sqrt(np.mean((y - x) ** 2)) / std),
        "ssim": fidelity.ssim(x, y),
        "integral_ratio": float(np.sum(y) / input_sum),
        "fit_ok": fit_ok, "fit_reason": edges["fit_reason"],
        "ef_shift_meV": float(1e3 * (edges["ef_fit"] - truth_edges["ef_fit"])) if fit_ok else None,
        "width_rel_err": float(edges["w_fit"] / truth_edges["w_fit"] - 1) if fit_ok else None,
    }


def aggregate(rows: list[dict]) -> list[dict]:
    groups = sorted({(r["reference"], r["fraction"], r["method"]) for r in rows})
    result = []
    for ref, fraction, method in groups:
        selected = [r for r in rows if (r["reference"], r["fraction"], r["method"]) == (ref, fraction, method)]
        item = {"reference": ref, "fraction": fraction, "method": method,
                "n": len(selected), "n_fit_valid": sum(r["fit_ok"] for r in selected)}
        for metric in ("nrmse", "ssim", "integral_ratio", "ef_shift_meV", "width_rel_err"):
            values = [r[metric] for r in selected if r[metric] is not None and np.isfinite(r[metric])]
            item[metric + "_mean"] = float(np.mean(values)) if values else None
            item[metric + "_sd"] = float(np.std(values, ddof=0)) if values else None
        result.append(item)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_archived_metric(row: dict, measured: dict, method: str) -> None:
    suffix = "thin" if method == "identity" else "den"
    for metric in ("nrmse", "ssim"):
        if not np.isclose(measured[metric], float(row[f"{metric}_{suffix}"]), rtol=1e-7, atol=1e-9):
            raise ValueError(f"archived {metric} mismatch for {method}")
    if method == "cnn" and not np.isclose(measured["integral_ratio"], float(row["integral_ratio"]), rtol=1e-7):
        raise ValueError("archived CNN integral mismatch")
    if measured["fit_ok"] != (row[f"fit_ok_{suffix}"] == "True" and row["fit_ok_truth"] == "True"):
        raise ValueError("archived edge validity mismatch")
    if measured["fit_ok"]:
        old_shift = 1e3 * (float(row[f"ef_fit_{suffix}"]) - float(row["ef_fit_truth"]))
        if not np.isclose(measured["ef_shift_meV"], old_shift, atol=1e-4, rtol=1e-6):
            raise ValueError("archived EF shift mismatch")
        old_width_rel = float(row[f"w_fit_{suffix}"]) / float(row["w_fit_truth"]) - 1
        if not np.isclose(measured["width_rel_err"], old_width_rel, atol=1e-5, rtol=1e-6):
            raise ValueError("archived Fermi width mismatch")


def plot_results(summary: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refs = sorted({r["reference"] for r in summary})
    fig, axes = plt.subplots(len(refs), 2, figsize=(11.5, 3.6 * len(refs)), squeeze=False,
                             constrained_layout=True)
    fractions = [1 / 3, 0.4444, 1 / 9]
    colors = ("#7b7b7b", "#0072b2", "#009e73", "#d55e00")
    for ri, ref in enumerate(refs):
        for method, color in zip(METHODS, colors, strict=True):
            records = [next(r for r in summary if r["reference"] == ref and r["fraction"] == f and r["method"] == method)
                       for f in fractions]
            for ci, metric in enumerate(("nrmse", "integral_ratio")):
                axes[ri, ci].errorbar(np.arange(3), [r[metric + "_mean"] for r in records],
                    yerr=[r[metric + "_sd"] for r in records], color=color, marker="o", capsize=3,
                    linewidth=1.5, label=method)
        for ci in (0, 1):
            ax = axes[ri, ci]
            ax.set_xticks(range(3), ["1/3", "0.4444 (~4/9)", "1/9"])
            ax.set_xlabel("Conditional Poisson count fraction")
            ax.set_title(ref)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.15)
        axes[ri, 0].set_ylabel("NRMSE vs measured reference (lower better)")
        axes[ri, 1].set_ylabel("Output / synthetic-input integral")
        axes[ri, 1].axhspan(0.95, 1.05, color="#aaaaaa", alpha=0.15)
        axes[ri, 1].set_ylim(0.90, 1.06)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Exploratory controls: identical saved inputs; 5 seeds; mean +/- population SD", fontsize=12)
    fig.savefig(output / "fixed_controls.png", dpi=180)
    fig.savefig(output / "fixed_controls.pdf")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True, help="Contains per-reference v3 archive subdirectories")
    parser.add_argument("--references", nargs="+", default=None, help="Optional reference subdirectory names; defaults to all subdirectories with protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    archive, output = args.archive_root.resolve(), args.output.resolve()
    if output == archive or archive in output.parents or output in archive.parents:
        raise ValueError("output must not overlap archived data")
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "protocol": BENCHMARK_PROTOCOL, "analysis_status": "post-hoc exploratory controls; not preregistered",
        "created_utc": datetime.now(UTC).isoformat(),
        "archive_root": str(archive), "methods": list(METHODS), "gaussian_sigmas_pixels": list(SIGMAS),
        "gaussian": {"mode": "reflect", "truncate": 4.0, "dtype": "float64", "renormalize": False},
        "sigma_selection": "two fixed controls; no optimization or best-case selection",
        "estimator_protocol": fidelity.EDGE_ESTIMATOR_PROTOCOL,
        "script_sha256": fidelity.sha256_file(Path(__file__)),
        "metric_script_sha256": fidelity.sha256_file(SCRIPT_DIR / "validate_fidelity.py"),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "uncertainty": "mean +/- population SD over conditional Poisson seeds, not material/spot uncertainty",
        "integral_definition": "sum(method output) / sum(archived synthetic input)",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows, manifest = [], []
    reference_info = []
    ref_names = (
        list(args.references)
        if args.references
        else sorted(
            p.name
            for p in archive.iterdir()
            if p.is_dir() and (p / "protocol.json").is_file() and (p / "fidelity.csv").is_file()
        )
    )
    if not ref_names:
        raise ValueError(f"no archive subdirectories with protocol.json and fidelity.csv found under {archive}")
    for name in ref_names:
        folder = archive / name
        ppath, cpath = folder / "protocol.json", folder / "fidelity.csv"
        p = json.loads(ppath.read_text(encoding="utf-8"))
        if p["protocol"] != fidelity.THINNING_PROTOCOL or p["estimator_protocol"] != fidelity.EDGE_ESTIMATOR_PROTOCOL:
            raise ValueError("stale archive protocol; require Poisson-v2 and edge-v3")
        if p["seeds"] != 5 or p["fractions"] != [1 / 3, 0.4444, 1 / 9]:
            raise ValueError("expected complete three-fraction, five-seed archive")
        ref_path, ckpt = Path(p["reference"]), Path(p["checkpoint"])
        if fidelity.sha256_file(ref_path) != p["reference_sha256"] or fidelity.sha256_file(ckpt) != p["checkpoint_sha256"]:
            raise ValueError("reference/checkpoint hash mismatch")
        ref = fidelity.load_cut(ref_path)
        truth_edges = fidelity.edge_metrics(ref, tuple(p["alpha_window"]))
        reference_info.append({"reference": name, "energy_step_eV": float(np.median(np.diff(ref.eV))),
            "angle_step_deg": float(np.median(np.diff(ref.alpha))), "reference_edges": truth_edges})
        with cpath.open(encoding="utf-8", newline="") as handle:
            old_rows = list(csv.DictReader(handle))
        indexed = {(float(r["fraction"]), int(r["seed"])): r for r in old_rows}
        expected = {(f, seed) for f in p["fractions"] for seed in range(p["seeds"])}
        if len(indexed) != len(old_rows) or set(indexed) != expected:
            raise ValueError("missing or duplicate archived metric rows")
        with xr.open_dataset(ref_path) as dataset:
            variable = next(iter(dataset.data_vars))
            native = dataset[variable].load()
        paths = list((folder / "raw_h5").glob("*.h5"))
        if len(paths) != 15:
            raise ValueError("expected exactly 15 saved inputs per reference")
        seen = set()
        for thin_path in sorted(paths):
            match = re.fullmatch(re.escape(name) + r"_thin([0-9.]+)_s([0-9]+)\.h5", thin_path.name)
            if not match:
                raise ValueError(f"unrecognized saved input name: {thin_path.name}")
            specification, seed = float(match[1]), int(match[2])
            fraction = fidelity.resolve_fraction(specification)
            key = fraction, seed
            if key not in indexed or key in seen:
                raise ValueError("unmatched or duplicate saved input")
            seen.add(key)
            thin = fidelity.load_cut(thin_path)
            xr.align(ref, thin, join="exact")
            rng = np.random.default_rng(p["rng_seed_start"] + seed)
            regenerated = fidelity.poisson_thin_rate(native.values, fraction, rng).astype(np.float32)
            regenerated = xr.DataArray(regenerated, dims=native.dims).transpose("eV", "alpha").values
            if not np.array_equal(thin.values, regenerated):
                raise ValueError("saved input differs pixelwise from recorded Poisson protocol")
            den_path = folder / "denoised" / (thin_path.stem + "_denoised.h5")
            den = fidelity.load_cut(den_path)
            input_values = np.asarray(thin.values, dtype=np.float64)
            input_sum = float(np.sum(input_values))
            candidates = {"identity": thin,
                          "gaussian_0.5px": thin.copy(data=smooth(input_values, SIGMAS[0])),
                          "gaussian_1px": thin.copy(data=smooth(input_values, SIGMAS[1])), "cnn": den}
            manifest.append({"reference": name, "fraction": fraction, "seed": seed,
                "reference_path": str(ref_path), "reference_sha256": p["reference_sha256"],
                "archive_protocol_sha256": fidelity.sha256_file(ppath), "archive_csv_sha256": fidelity.sha256_file(cpath),
                "input_path": str(thin_path), "input_sha256": fidelity.sha256_file(thin_path),
                "cnn_path": str(den_path), "cnn_sha256": fidelity.sha256_file(den_path),
                "checkpoint_sha256": p["checkpoint_sha256"], "input_regeneration_max_abs": 0.0})
            for method, candidate in candidates.items():
                values = metrics(ref, candidate, input_sum, truth_edges, tuple(p["alpha_window"]))
                if method in ("identity", "cnn"):
                    check_archived_metric(indexed[key], values, method)
                rows.append({"reference": name, "fraction": fraction, "seed": seed, "method": method, **values})
            print(f"verified {name} fraction={fraction:g} seed={seed}", flush=True)
        if seen != expected:
            raise ValueError("incomplete saved input coverage")
    summary = aggregate(rows)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "summary.csv", summary)
    (output / "input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"protocol": protocol,
        "reference_info": reference_info, "summary": summary}, indent=2, allow_nan=False), encoding="utf-8")
    paired = []
    for ref, fraction in sorted({(r["reference"], r["fraction"]) for r in rows}):
        for method in METHODS[:-1]:
            differences = []
            for seed in range(5):
                control = next(r for r in rows if (r["reference"], r["fraction"], r["seed"], r["method"]) == (ref, fraction, seed, method))
                cnn = next(r for r in rows if (r["reference"], r["fraction"], r["seed"], r["method"]) == (ref, fraction, seed, "cnn"))
                differences.append(cnn["nrmse"] - control["nrmse"])
            paired.append({"reference": ref, "fraction": fraction, "control": method, "n": 5,
                "delta_cnn_minus_control_nrmse_mean": float(np.mean(differences)),
                "delta_cnn_minus_control_nrmse_sd": float(np.std(differences)),
                "cnn_lower_nrmse_count": sum(d < 0 for d in differences)})
    write_csv(output / "paired_deltas.csv", paired)
    lines = ["# Fixed controls on archived synthetic inputs", "",
        "Post-hoc; same 30 saved inputs; no sigma optimization; all six conditions.",
        "Mean +/- population SD; fit width is a Fermi model parameter, not a peak FWHM.",
        "Measured high-exposure references are noisy, not noise-free truth. Reflect Gaussian sums are conserved by construction.", "",
        "| ref | fraction | method | NRMSE | SSIM | output/input integral | EF shift meV | width error | valid fits |",
        "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        ef = "n/a" if r["ef_shift_meV_mean"] is None else f"{r['ef_shift_meV_mean']:+.3f} +/- {r['ef_shift_meV_sd']:.3f}"
        width = "n/a" if r["width_rel_err_mean"] is None else f"{100*r['width_rel_err_mean']:+.2f}%"
        lines.append(f"| {r['reference']} | {r['fraction']:.6g} | {r['method']} | {r['nrmse_mean']:.5f} +/- {r['nrmse_sd']:.5f} | "
            f"{r['ssim_mean']:.5f} | {r['integral_ratio_mean']:.6f} | {ef} | {width} | {r['n_fit_valid']}/{r['n']} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_results(summary, output)
    print(f"Completed {len(rows)} method evaluations in {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
