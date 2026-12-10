"""Validation harness: synthetic Poisson thinning + fidelity metrics.

For a high-exposure reference cut, generate Poisson-thinned copies at a
requested count fraction, denoise them with the residual CNN, and measure
(1) pixel-level error against the reference, and (2) Fermi-edge position and
width against the reference. Multiple seeds give mean/sd.

Usage:
    uv run python scripts/validate_fidelity.py \
        --reference "./outputs/pipeline_demo/raw_h5/ref_cut.h5" \
        --checkpoint "./outputs/experiments/demo_run/best.pt" \
        --fractions 3 9 --seeds 5 --output "./outputs/fidelity_demo"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dccnn_arpes.inference import denoise_file
from dccnn_arpes.io import load_cut

THINNING_PROTOCOL = "poisson_rate_fraction_v2"
EDGE_ESTIMATOR_PROTOCOL = "reference_gradient_window_quality_v3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_fraction(specification: float) -> float:
    if not np.isfinite(specification) or specification <= 0:
        raise ValueError("fraction specification must be positive and finite")
    fraction = 1.0 / specification if specification >= 1.0 else specification
    if not (0 < fraction <= 1):
        raise ValueError("resolved count fraction must be in (0, 1]")
    return fraction


def poisson_thin_rate(
    reference_rate: np.ndarray, count_fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Return a low-exposure *rate* with E[y]=x, Var[y]=x/f.

    Reference values are treated as count-rate estimates. This is a Poisson
    resimulation, not literal thinning of the already noisy recorded counts.
    """
    if not np.isfinite(count_fraction) or not 0 < count_fraction <= 1:
        raise ValueError("count_fraction must lie in (0, 1]")
    values = np.asarray(reference_rate, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("reference rate must contain finite values")
    return rng.poisson(np.clip(values, 0, None) * count_fraction) / count_fraction


def fermi(energy, baseline, amplitude, ef, width):
    with np.errstate(over="ignore"):
        return baseline + amplitude / (np.exp((energy - ef) / width) + 1.0)


def _edge_inputs(energy: np.ndarray, edc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    energy, edc = np.asarray(energy, dtype=float), np.asarray(edc, dtype=float)
    if energy.ndim != 1 or edc.shape != energy.shape or energy.size < 15:
        raise ValueError("edge requires at least 15 aligned energy/EDC samples")
    if not np.isfinite(energy).all() or not np.isfinite(edc).all():
        raise ValueError("nonfinite energy or EDC")
    if not np.all(np.diff(energy) > 0):
        raise ValueError("edge energy axis must increase strictly")
    return energy, edc


def _edge_contrast(energy: np.ndarray, edc: np.ndarray) -> None:
    """Reject constant/linear spectra before an optimizer invents a Fermi edge."""
    gradient = -np.gradient(edc, energy)
    peak = float(np.max(gradient))
    typical = float(np.median(np.abs(gradient)))
    if peak <= max(1e-8, 1.5 * typical) or np.ptp(edc) <= 1e-8:
        raise ValueError("no identifiable falling edge (insufficient slope contrast)")


def edge_fit(
    edc_energy: np.ndarray, edc: np.ndarray, *, anchor_ef: float | None = None
) -> tuple[float, float]:
    energy, values = _edge_inputs(edc_energy, edc)
    if anchor_ef is None:
        ef0 = float(energy[np.argmin(np.gradient(values, energy))])
    else:
        if not np.isfinite(anchor_ef) or not energy[0] <= anchor_ef <= energy[-1]:
            raise ValueError("reference anchor outside measured energy axis")
        ef0 = float(anchor_ef)
    window = (energy > ef0 - 0.12) & (energy < ef0 + 0.04)
    x, y = energy[window], values[window]
    if x.size < 15:
        raise ValueError("Fermi fit window has insufficient samples")
    _edge_contrast(x, y)
    step = float(np.median(np.diff(x)))
    width_min = max(step / 4, 1e-5)
    width_max = min(0.08, float(np.ptp(x)) / 2)
    ef_min = max(float(x[0]), ef0 - 0.03)
    ef_max = min(float(x[-1]), ef0 + 0.03)
    if width_min >= width_max or ef_min >= ef_max:
        raise ValueError("fit bounds cannot be defined within measured window")
    baseline = float(np.percentile(y, 5))
    amplitude = float(np.ptp(y))
    p0 = [baseline, amplitude, float(np.clip(ef0, ef_min, ef_max)), 0.01]
    bounds = ([-np.inf, 0, ef_min, width_min], [np.inf, np.inf, ef_max, width_max])
    try:
        popt, _ = curve_fit(fermi, x, y, p0=p0, bounds=bounds, maxfev=40000)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Fermi fit optimizer failed: {exc}") from exc
    ef, width = float(popt[2]), float(popt[3])
    if not np.isfinite(popt).all() or not energy[0] <= ef <= energy[-1]:
        raise ValueError("Fermi fit returned nonphysical or off-detector parameters")
    residual = y - fermi(x, *popt)
    r2 = 1.0 - float(np.sum(residual**2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
    if r2 < 0.8 or popt[1] < 0.02 * amplitude:
        raise ValueError(f"Fermi fit fails quality gate (R2={r2:.3f})")
    if width >= 0.95 * width_max:
        raise ValueError("Fermi width approaches upper fit bound; edge unresolved")
    # Optimizer convergence at an EF bound is not evidence of a resolved edge:
    # the real A2a denoised cut previously returned the exact +30 meV bound.
    if min(ef - ef_min, ef_max - ef) <= max(step / 2, 1e-5):
        raise ValueError("Fermi EF approaches fit bound; edge unresolved")
    return ef, width


def edge_cumulative(edc_energy: np.ndarray, edc: np.ndarray) -> tuple[float, float]:
    """Model-free sensitivity check; return NaNs when no edge is identifiable."""
    try:
        edc_energy, edc = _edge_inputs(edc_energy, edc)
        _edge_contrast(edc_energy, edc)
    except ValueError:
        return float("nan"), float("nan")
    sigma = 3.0
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(edc, radius, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    derivative = -np.gradient(smoothed, edc_energy)
    derivative = np.clip(derivative, 0.0, None)
    if derivative.sum() <= 1e-8 or np.max(derivative) <= 1.5 * np.median(derivative):
        return float("nan"), float("nan")
    cdf = np.cumsum(derivative)
    cdf /= cdf[-1]
    ef = float(np.interp(0.5, cdf, edc_energy))
    e10 = float(np.interp(0.1, cdf, edc_energy))
    e90 = float(np.interp(0.9, cdf, edc_energy))
    return ef, abs(e10 - e90)


def edge_metrics(
    da, alpha_window: tuple[float, float], *, anchor_ef: float | None = None
) -> dict[str, float | bool | str]:
    eV = np.asarray(da.coords["eV"].values, dtype=float)
    alpha = np.asarray(da.coords["alpha"].values, dtype=float)
    mask = (alpha >= alpha_window[0]) & (alpha <= alpha_window[1])
    if not mask.any():
        raise ValueError("alpha window contains no pixels")
    edc = np.asarray(da.values[:, mask], dtype=np.float64).mean(axis=1)
    try:
        energy, values = _edge_inputs(eV, edc)
        # Keep the reference's raw-gradient *window center*, not its fitted EF:
        # shifting the window after fitting changes EF even for an identical EDC.
        fit_anchor = (float(energy[np.argmin(np.gradient(values, energy))])
                      if anchor_ef is None else float(anchor_ef))
        ef_fit, w_fit = edge_fit(energy, values, anchor_ef=fit_anchor)
        fit_ok, reason = True, "ok"
    except ValueError as exc:
        fit_anchor = float("nan") if anchor_ef is None else float(anchor_ef)
        ef_fit, w_fit = float("nan"), float("nan")
        fit_ok, reason = False, str(exc)
    ef_cum, w_cum = edge_cumulative(eV, edc)
    return {
        "ef_fit": ef_fit, "w_fit": w_fit, "ef_cum": ef_cum, "w_cum": w_cum,
        "fit_anchor_ef": fit_anchor, "fit_ok": fit_ok, "fit_reason": reason,
    }


def ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    span = float(np.nanmax(reference) - np.nanmin(reference)) or 1.0
    return float(
        structural_similarity(
            reference, candidate, data_range=span, gaussian_weights=True, sigma=1.5
        )
    )


def _fraction_tag(fraction: float) -> str:
    """Human-readable label for a thinning fraction (1/N or a direct ratio)."""
    return f"1/{fraction:g}" if fraction >= 1 else f"f={fraction:g}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="High-exposure canonical HDF5.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fractions", nargs="+", type=float, default=[3], help="Thin to 1/N counts (N>=1) or a direct fraction (0<f<1).")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha-window", nargs=2, type=float, default=[-2.0, 6.0])
    args = parser.parse_args(argv)

    if args.seeds <= 0 or not args.fractions:
        parser.error("seeds must be positive and at least one fraction is required")
    fractions = [resolve_fraction(specification) for specification in args.fractions]
    if len(set(fractions)) != len(fractions):
        parser.error("duplicate resolved fractions would overwrite outputs")

    reference_path = Path(args.reference).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to reuse nonempty output directory: {output}")
    (output / "raw_h5").mkdir(parents=True, exist_ok=True)
    (output / "denoised").mkdir(parents=True, exist_ok=True)
    provenance = {
        "protocol": THINNING_PROTOCOL,
        "estimator_protocol": EDGE_ESTIMATOR_PROTOCOL,
        "edge_window_anchor": "reference raw-gradient minimum; shared by reference and candidates",
        "formula": "poisson(reference_rate * fraction) / fraction",
        "reference": str(reference_path),
        "reference_sha256": sha256_file(reference_path),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "fractions": fractions,
        "seeds": args.seeds,
        "rng_seed_start": 1000,
        "alpha_window": args.alpha_window,
    }
    (output / "protocol.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )

    dataset = xr.open_dataset(reference_path).load()
    variable = next(iter(dataset.data_vars))
    truth_da = load_cut(reference_path)
    truth = np.asarray(truth_da.values, dtype=np.float64)
    truth_metrics = edge_metrics(truth_da, tuple(args.alpha_window))
    rows: list[dict] = []

    for fraction, thin_fraction in zip(args.fractions, fractions, strict=True):
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            thinned = poisson_thin_rate(dataset[variable].values, thin_fraction, rng)
            thin_ds = dataset.copy(deep=True)
            thin_ds[variable] = (dataset[variable].dims, thinned.astype(np.float32))
            thin_path = output / "raw_h5" / f"{reference_path.stem}_thin{fraction}_s{seed}.h5"
            thin_ds.to_netcdf(thin_path, engine="h5netcdf")
            denoised_path = denoise_file(thin_path, checkpoint, output / "denoised")

            thin_da = load_cut(thin_path)
            den_da = load_cut(denoised_path)
            thin_values = np.asarray(thin_da.values, dtype=np.float64)
            den_values = np.asarray(den_da.values, dtype=np.float64)
            std = float(np.nanstd(truth)) or 1.0
            anchor = truth_metrics["fit_anchor_ef"] if truth_metrics["fit_ok"] else None
            thin_edges = edge_metrics(thin_da, tuple(args.alpha_window), anchor_ef=anchor)
            den_edges = edge_metrics(den_da, tuple(args.alpha_window), anchor_ef=anchor)
            if not truth_metrics["fit_ok"]:
                for metrics in (thin_edges, den_edges):
                    metrics.update({"ef_fit": float("nan"), "w_fit": float("nan"),
                                    "fit_ok": False, "fit_reason": "reference fit invalid"})
            row = {
                "reference": reference_path.name,
                "fraction": thin_fraction,
                "seed": seed,
                "nrmse_thin": float(np.sqrt(np.nanmean((thin_values - truth) ** 2)) / std),
                "nrmse_den": float(np.sqrt(np.nanmean((den_values - truth) ** 2)) / std),
                "ssim_thin": ssim(truth, thin_values),
                "ssim_den": ssim(truth, den_values),
                "integral_ratio": float(np.nansum(den_values) / np.nansum(thin_values)),
                "ef_truth": truth_metrics["ef_cum"],
                "w_truth": truth_metrics["w_cum"],
                "ef_fit_truth": truth_metrics["ef_fit"],
                "w_fit_truth": truth_metrics["w_fit"],
                "fit_ok_truth": truth_metrics["fit_ok"],
                "fit_reason_truth": truth_metrics["fit_reason"],
            }
            for prefix, values in (("thin", thin_edges), ("den", den_edges)):
                for key, value in values.items():
                    row[f"{key}_{prefix}"] = value
            rows.append(row)
            print(
                f"{_fraction_tag(fraction)} seed={seed}: NRMSE {row['nrmse_thin']:.4f}->{row['nrmse_den']:.4f}; "
                f"EF cum {row['ef_cum_thin']:.4f}/{row['ef_cum_den']:.4f}/{row['ef_truth']:.4f}",
                flush=True,
            )

    fields = list(rows[0].keys())
    with (output / "fidelity.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_lines = [
        "# Synthetic-thinning fidelity summary",
        "",
        f"- protocol: `{THINNING_PROTOCOL}` (`Poisson(reference_rate × f) / f`; fixes fractional-input inverse formula)",
        f"- edge estimator: `{EDGE_ESTIMATOR_PROTOCOL}` (same reference-gradient window for all spectra)",
        f"- reference: `{reference_path}` (a noisy measurement, not noise-free ground truth)",
        f"- checkpoint: `{checkpoint}`",
        f"- alpha window: {args.alpha_window}",
        "- integral ratio: denoised / synthetic input (not denoised / reference)",
        f"- seeds per fraction: {args.seeds}",
        "",
        "| fraction | n | EF shift cum (meV) | EF shift fit (meV) | width rel err cum | width rel err fit | NRMSE thin→den | SSIM thin→den | integral |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    def mean_sd(values: list[float]) -> tuple[float | None, float | None]:
        valid = [float(value) for value in values if np.isfinite(value)]
        return (statistics.mean(valid), statistics.pstdev(valid)) if valid else (None, None)

    def display(value: float | None, *, percent: bool = False) -> str:
        if value is None:
            return "n/a"
        return f"{100 * value:+.1f}%" if percent else f"{value:+.2f}"

    summary: dict[str, dict] = {}
    for fraction in args.fractions:
        thin_fraction = resolve_fraction(fraction)
        subset = [row for row in rows if abs(row["fraction"] - thin_fraction) < 1e-9]
        fit_rows = [row for row in subset if row["fit_ok_truth"] and row["fit_ok_den"]]
        cum_rows = [row for row in subset if np.isfinite(row["ef_truth"]) and np.isfinite(row["ef_cum_den"])]
        ef_shift = [1e3 * (row["ef_cum_den"] - row["ef_truth"]) for row in cum_rows]
        ef_shift_fit = [1e3 * (row["ef_fit_den"] - row["ef_fit_truth"]) for row in fit_rows]
        width_rel = [(row["w_cum_den"] - row["w_truth"]) / row["w_truth"]
                     for row in cum_rows if np.isfinite(row["w_truth"]) and row["w_truth"] > 0]
        width_rel_fit = [(row["w_fit_den"] - row["w_fit_truth"]) / row["w_fit_truth"]
                         for row in fit_rows if row["w_fit_truth"] > 0]
        ef_cum_mean, ef_cum_sd = mean_sd(ef_shift)
        ef_fit_mean, ef_fit_sd = mean_sd(ef_shift_fit)
        width_cum_mean, width_cum_sd = mean_sd(width_rel)
        width_fit_mean, width_fit_sd = mean_sd(width_rel_fit)
        summary[_fraction_tag(fraction)] = {
            "n": len(subset), "n_fit_valid": len(fit_rows),
            "n_fit_failed": len(subset) - len(fit_rows), "n_cum_valid": len(cum_rows),
            "ef_shift_cum_mean_meV": ef_cum_mean, "ef_shift_cum_sd_meV": ef_cum_sd,
            "ef_shift_fit_mean_meV": ef_fit_mean, "ef_shift_fit_sd_meV": ef_fit_sd,
            "width_rel_err_cum_mean": width_cum_mean, "width_rel_err_cum_sd": width_cum_sd,
            "width_rel_err_fit_mean": width_fit_mean, "width_rel_err_fit_sd": width_fit_sd,
            "nrmse_thin_mean": statistics.mean(row["nrmse_thin"] for row in subset),
            "nrmse_den_mean": statistics.mean(row["nrmse_den"] for row in subset),
            "ssim_thin_mean": statistics.mean(row["ssim_thin"] for row in subset),
            "ssim_den_mean": statistics.mean(row["ssim_den"] for row in subset),
            "integral_mean": statistics.mean(row["integral_ratio"] for row in subset),
        }
        item = summary[_fraction_tag(fraction)]
        summary_lines.append(
            f"| {_fraction_tag(fraction)} | {item['n']} (fit {item['n_fit_valid']}/{item['n']}) | "
            f"{display(ef_cum_mean)} ± {display(ef_cum_sd)} | "
            f"{display(ef_fit_mean)} ± {display(ef_fit_sd)} | "
            f"{display(width_cum_mean, percent=True)} ± {display(width_cum_sd, percent=True)} | "
            f"{display(width_fit_mean, percent=True)} | "
            f"{item['nrmse_thin_mean']:.4f}→{item['nrmse_den_mean']:.4f} | "
            f"{item['ssim_thin_mean']:.4f}→{item['ssim_den_mean']:.4f} | {item['integral_mean']:.4f} |"
        )
    (output / "summary.json").write_text(
        json.dumps({"protocol": provenance, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    (output / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"summary: {output / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
