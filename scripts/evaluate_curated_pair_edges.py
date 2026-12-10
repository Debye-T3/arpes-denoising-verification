"""Exploratory same-window Fermi-edge evaluation of curated real exposure pairs.

Example:
    uv run python scripts/evaluate_curated_pair_edges.py \
        --pipeline-dir ./outputs/pipeline_pairs \
        --pair P1,cut_low,1,cut_high,3 \
        --output ./outputs/real_pair_edges

Sweeps are manually reviewed candidate metadata, NOT same-spot or I0 proof.
Reference and candidates use the same reference raw-gradient fitting window.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import xarray as xr
from validate_fidelity import EDGE_ESTIMATOR_PROTOCOL, edge_metrics, sha256_file

from dccnn_arpes.evaluation.real_pairs import count_rate_normalize
from dccnn_arpes.io import load_cut

THINNING_PROTOCOL = None  # Real low/high acquisitions; no synthetic resampling.
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def parse_pair(spec: str) -> tuple[str, str, float, str, float]:
    parts = spec.split(",")
    if len(parts) != 5:
        raise ValueError("pair must be ID,LOW_STEM,LOW_SWEEPS,HIGH_STEM,HIGH_SWEEPS")
    pair_id, low, low_sweeps_raw, high, high_sweeps_raw = parts
    if not all(_SAFE_NAME.fullmatch(part) for part in (pair_id, low, high)):
        raise ValueError("pair id and stems must be simple filenames without paths")
    low_sweeps, high_sweeps = float(low_sweeps_raw), float(high_sweeps_raw)
    if not (math.isfinite(low_sweeps) and math.isfinite(high_sweeps)
            and 0 < low_sweeps < high_sweeps):
        raise ValueError("require finite positive low sweeps < high sweeps")
    return pair_id, low, low_sweeps, high, high_sweeps


def _finite_or_none(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-dir", required=True, type=Path)
    parser.add_argument("--pair", required=True, action="append")
    parser.add_argument("--alpha-window", nargs=2, type=float, default=[-2.0, 6.0])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    pairs = [parse_pair(spec) for spec in args.pair]
    if len({item[0] for item in pairs}) != len(pairs):
        parser.error("duplicate pair ids")
    pipeline_dir = args.pipeline_dir.resolve(strict=True)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to reuse nonempty output directory: {output}")
    window = tuple(args.alpha_window)
    run_path = pipeline_dir / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for pair_id, low, low_sweeps, high, high_sweeps in pairs:
        low_path = pipeline_dir / "raw_h5" / f"{low}.h5"
        high_path = pipeline_dir / "raw_h5" / f"{high}.h5"
        den_path = pipeline_dir / "denoised" / f"{low}_denoised.h5"
        paths = (low_path, high_path, den_path)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        low_da = count_rate_normalize(load_cut(low_path), low_sweeps)
        high_da = count_rate_normalize(load_cut(high_path), high_sweeps)
        den_da = count_rate_normalize(load_cut(den_path), low_sweeps)
        # A physically meaningless pixel-wise comparison must not silently
        # proceed when the DA30 conversion yielded different energy/angle axes.
        xr.align(low_da, high_da, den_da, join="exact")
        high_edge = edge_metrics(high_da, window)
        anchor = high_edge["fit_anchor_ef"] if high_edge["fit_ok"] else None
        low_edge = edge_metrics(low_da, window, anchor_ef=anchor)
        den_edge = edge_metrics(den_da, window, anchor_ef=anchor)
        if not high_edge["fit_ok"]:
            for candidate in (low_edge, den_edge):
                candidate.update({"fit_ok": False, "fit_reason": "reference fit invalid",
                                  "ef_fit": float("nan"), "w_fit": float("nan")})
        row: dict[str, object] = {
            "pair_id": pair_id, "low": low, "high": high,
            "low_sweeps": low_sweeps, "high_sweeps": high_sweeps,
            "low_path": str(low_path), "high_path": str(high_path), "den_path": str(den_path),
            "low_sha256": sha256_file(low_path), "high_sha256": sha256_file(high_path),
            "den_sha256": sha256_file(den_path),
            "reference_anchor_eV": _finite_or_none(high_edge["fit_anchor_ef"]),
            "reference_ef_eV": _finite_or_none(high_edge["ef_fit"]),
            "reference_width_meV": _finite_or_none(1e3 * high_edge["w_fit"]),
            "raw_fit_ok": bool(low_edge["fit_ok"]),
            "raw_fit_reason": low_edge["fit_reason"],
            "den_fit_ok": bool(den_edge["fit_ok"]),
            "den_fit_reason": den_edge["fit_reason"],
            "raw_ef_eV": _finite_or_none(low_edge["ef_fit"]),
            "den_ef_eV": _finite_or_none(den_edge["ef_fit"]),
            "raw_width_meV": _finite_or_none(1e3 * low_edge["w_fit"]),
            "den_width_meV": _finite_or_none(1e3 * den_edge["w_fit"]),
            "den_to_low_integral_ratio": _finite_or_none(
                np.nansum(den_da.values) / np.nansum(low_da.values)),
            "raw_to_reference_integral_ratio": _finite_or_none(
                np.nansum(low_da.values) / np.nansum(high_da.values)),
            "den_to_reference_integral_ratio": _finite_or_none(
                np.nansum(den_da.values) / np.nansum(high_da.values)),
        }
        for prefix, candidate in (("raw", low_edge), ("den", den_edge)):
            if high_edge["fit_ok"] and candidate["fit_ok"]:
                row[f"{prefix}_ef_shift_meV"] = (
                    1e3 * (float(candidate["ef_fit"]) - float(high_edge["ef_fit"])))
                row[f"{prefix}_width_rel_err"] = (
                    (float(candidate["w_fit"]) - float(high_edge["w_fit"]))
                    / float(high_edge["w_fit"]))
            else:
                row[f"{prefix}_ef_shift_meV"] = None
                row[f"{prefix}_width_rel_err"] = None
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "estimator_protocol": EDGE_ESTIMATOR_PROTOCOL,
        "thinning_protocol": THINNING_PROTOCOL,
        "alpha_window": list(window),
        "pipeline_run_path": str(run_path),
        "pipeline_run_sha256": sha256_file(run_path),
        "pipeline_checkpoint_sha256": run["checkpoint_sha256"],
        "same_spot_and_I0_verified": False,
        "pairs": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['pair_id']}: raw EF shift {row['raw_ef_shift_meV']} meV; "
              f"den EF shift {row['den_ef_shift_meV']} meV; "
              f"den/input integral {row['den_to_low_integral_ratio']:.4f}")
    print(f"output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
