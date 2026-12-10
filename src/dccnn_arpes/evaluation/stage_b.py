"""Stage B physical-fidelity and image-quality evaluator for 2D ARPES cuts.

Implements raw-count-domain inference scaling, empirical Poisson-thinning and
synthetic oracle evaluation, normalized 2D Laplacian noise-floor estimation,
Fermi-Dirac edge fitting (exact 10-90% CDF width), reference-locked multi-offset
MDC Lorentzian fitting, joint pass/fail gating, Wilson 95% confidence intervals,
and sustained 80% usability frontiers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import convolve, gaussian_filter, gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.special import expit
from skimage.metrics import structural_similarity

from dccnn_arpes.data.transforms import IntensityTransform
from dccnn_arpes.inference import tiled_predict
from dccnn_arpes.inference.pipeline import _inference_tile_size, _load_inference_model

_DEFAULT_CRITERIA_PATH = Path(__file__).resolve().parents[3] / "configs" / "criteria_stage_b.json"
_DEFAULT_KERNEL = np.array(
    [
        [1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0],
        [-1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0],
        [1.0 / 6.0, -1.0 / 3.0, 1.0 / 6.0],
    ],
    dtype=float,
)

METHODS = (
    "identity",
    "gaussian_0.5px",
    "gaussian_1.0px",
    "cnn_prod_old",
    "cnn_6b_legacy_last",
    "cnn_6b_corrected_last",
)
ALPHA_WINDOW = (-2.0, 6.0)
_KB_EV_PER_K = 8.617333262e-5
_MODEL_CACHE: dict[tuple[str, str], tuple[torch.nn.Module, int, str, tuple[int, int]]] = {}


def load_criteria(path: str | Path | None = None) -> dict[str, Any]:
    """Load Stage B criteria JSON, falling back to repository config."""
    target = Path(path) if path is not None else _DEFAULT_CRITERIA_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def _criteria_kernel() -> np.ndarray:
    if _DEFAULT_CRITERIA_PATH.is_file():
        criteria = load_criteria(_DEFAULT_CRITERIA_PATH)
        return np.array(
            criteria["truth_design"]["empirical_sweep"]["noise_floor_estimator"]["kernel"],
            dtype=float,
        )
    return _DEFAULT_KERNEL.copy()


def seed(fi: int, s: int, ref_index: int) -> int:
    """Deterministic seed schedule for count-fraction and replicate sweeps."""
    return 20261129 + 100003 * fi + 7919 * s + 17 * (ref_index + 1)


def draw(x_ref: np.ndarray, f: float, fi: int, s: int, ref_index: int) -> np.ndarray:
    """Draw a Poisson-thinned raw-count spectrum at exposure fraction ``f``."""
    return (
        np.random.default_rng(seed(fi, s, ref_index))
        .poisson(np.clip(x_ref, 0.0, None) * f)
        .astype(float)
    )


def cnn_predict(raw: np.ndarray, checkpoint: str | Path, device: str = "cpu") -> np.ndarray:
    """Run raw-count-domain tiled inference without dividing by exposure fraction."""
    path = Path(checkpoint).resolve()
    key = (str(path), str(device))
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns)
    if key not in _MODEL_CACHE or _MODEL_CACHE[key][3] != signature:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model, state, loaded_sha = _load_inference_model(path)
        if loaded_sha != digest:
            raise ValueError("checkpoint changed during load")
        _MODEL_CACHE[key] = (
            model.to(device).eval(),
            _inference_tile_size(state),
            digest,
            signature,
        )
    model, tile, _, _ = _MODEL_CACHE[key]
    transform = IntensityTransform()
    stats = transform.fit(raw)
    x = torch.from_numpy(transform.forward(raw, stats).astype(np.float32))[None, None].to(device)
    with torch.inference_mode():
        pred = tiled_predict(model, x, tile_size=tile, overlap=tile // 4)
    return np.clip(transform.inverse(pred[0, 0].cpu().numpy(), stats), 0.0, None)


def candidates(
    drawn: np.ndarray,
    f: float,
    checkpoints: dict[str, str | Path] | None = None,
    device: str = "cpu",
    predict=cnn_predict,
) -> dict[str, np.ndarray]:
    """Generate rescaled baseline and CNN candidate spectra on the reference scale."""
    scaled = drawn / f
    result: dict[str, np.ndarray] = {
        "identity": scaled,
        "gaussian_0.5px": gaussian_filter(scaled, 0.5, mode="reflect", truncate=4.0),
        "gaussian_1.0px": gaussian_filter(scaled, 1.0, mode="reflect", truncate=4.0),
    }
    for name, path in (checkpoints or {}).items():
        result[name] = predict(drawn, path, device=device) / f
    return result


def noise_variance_reference(ref: np.ndarray, above_ef_mask: np.ndarray) -> dict[str, float]:
    """Estimate reference noise variance via normalized 2D Laplacian MAD."""
    kernel = _criteria_kernel()
    residual = convolve(np.asarray(ref, float), kernel, mode="reflect")
    norm = float(np.sqrt(np.sum(kernel * kernel)))

    def mad(values: np.ndarray) -> float:
        return float((1.4826 * np.median(np.abs(values - np.median(values))) / norm) ** 2)

    return {
        "above_ef": mad(residual[np.asarray(above_ef_mask, bool)]),
        "full": mad(residual),
    }


def metrics(
    out: np.ndarray,
    ref: np.ndarray,
    sigma2_ref_hat: float = 0.0,
    mu: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute image-fidelity, noise-floor-adjusted, and optional oracle metrics."""
    mse = float(np.mean((out - ref) ** 2))
    std = float(np.std(ref))
    nf = mse - sigma2_ref_hat
    result: dict[str, float] = {
        "mse": mse,
        "nrmse_std": float(np.sqrt(mse) / std) if std > 0 else float("nan"),
        "mse_nf_unclipped": nf,
        "nrmse_nf": float(np.sqrt(max(nf, 0.0)) / std) if std > 0 else float("nan"),
        "integral_ratio": float(np.sum(out) / np.sum(ref)) if np.sum(ref) != 0 else float("nan"),
    }
    span = float(np.ptp(ref))
    if span > 0:
        result["ssim_gauss"] = float(
            structural_similarity(
                ref,
                out,
                data_range=span,
                win_size=7,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
        result["ssim_uniform7"] = float(
            structural_similarity(
                ref,
                out,
                data_range=span,
                win_size=7,
                gaussian_weights=False,
                use_sample_covariance=False,
            )
        )
    else:
        result["ssim_gauss"] = float("nan")
        result["ssim_uniform7"] = float("nan")
    if mu is not None:
        oracle = float(np.mean((out - mu) ** 2))
        mu_std = float(np.std(mu))
        result.update(
            mse_oracle=oracle,
            nrmse_oracle=float(np.sqrt(oracle) / mu_std) if mu_std > 0 else float("nan"),
            mse_nf_vs_xref=mse - float(np.mean(mu)),
        )
    return result


def smooth_template(ref: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Construct a smoothed positive intensity template."""
    return np.clip(gaussian_filter(ref, sigma), 0.0, None)


def synthetic_pair(
    mu: np.ndarray, f: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw independent high-count reference and f-count input from oracle ``mu``."""
    return rng.poisson(mu).astype(float), rng.poisson(f * mu).astype(float)


def analytic_fd_lorentz(
    ev: np.ndarray,
    al: np.ndarray,
    ef: float,
    temperature_K: float = 26.0,
    peak: float = 0.0,
    gamma: float = 0.6,
) -> np.ndarray:
    """Pure analytical Fermi-Dirac x Lorentzian 2D ARPES spectrum (no real-data origin)."""
    fd = expit(-(np.asarray(ev)[:, None] - ef) / (_KB_EV_PER_K * temperature_K))
    lor = 1.0 / (1.0 + ((np.asarray(al)[None, :] - peak) / gamma) ** 2)
    return 5.0 + 200.0 * fd * lor


def edge_model(
    ev: np.ndarray,
    b0: float,
    amplitude: float,
    ef: float,
    sigma: float,
    temperature_K: float = 26.0,
) -> np.ndarray:
    """Resolution-broadened Fermi-Dirac edge model with constant background."""
    ev_arr = np.asarray(ev, float)
    de = min(abs(float(np.median(np.diff(ev_arr)))) / 8.0, 0.00025)
    grid = np.arange(ev_arr[0] - 6.0 * sigma, ev_arr[-1] + 6.0 * sigma + de, de)
    fd = expit(-(grid - ef) / (_KB_EV_PER_K * temperature_K))
    conv = gaussian_filter1d(fd, sigma / de, mode="nearest", truncate=4.0)
    return b0 + amplitude * np.interp(ev_arr, grid, conv)


def edge_width(ef: float, sigma: float, temperature_K: float = 26.0) -> float:
    """Exact 10%-90% cumulative-derivative Fermi-edge width in meV."""
    grid = np.linspace(ef - 0.08, ef + 0.08, 4001)
    curve = edge_model(grid, 0.0, 1.0, ef, sigma, temperature_K)
    deriv = np.maximum(-np.gradient(curve, grid), 0.0)
    cdf = np.cumsum(deriv)
    cdf /= cdf[-1]
    return float((np.interp(0.9, cdf, grid) - np.interp(0.1, cdf, grid)) * 1000.0)


def fit_edge(
    ev: np.ndarray,
    edc: np.ndarray,
    temperature_K: float = 26.0,
    variant: str = "A",
) -> dict[str, Any]:
    """Fit a local Fermi edge around the steepest negative gradient anchor."""
    ev_arr = np.asarray(ev, float)
    edc_arr = np.asarray(edc, float)
    if variant not in ("A", "B"):
        raise ValueError(variant)
    anchor = float(ev_arr[np.argmin(np.gradient(edc_arr, ev_arr))])
    win = (
        ((ev_arr > anchor - 0.12) & (ev_arr < anchor + 0.04))
        if variant == "A"
        else (np.abs(ev_arr - anchor) < 0.08)
    )
    x, y = ev_arr[win], edc_arr[win]
    if len(x) < 15:
        return {"fit_ok": False, "reason": "insufficient local samples", "anchor_eV": anchor}
    try:
        p, cov = curve_fit(
            lambda e, b, a, ef, s: edge_model(e, b, a, ef, s, temperature_K),
            x,
            y,
            p0=[float(np.percentile(y, 5)), max(float(np.ptp(y)), 1.0), anchor, 0.01],
            bounds=(
                [-np.inf, 0.0, max(x[0], anchor - 0.03), 0.001],
                [np.inf, np.inf, min(x[-1], anchor + 0.03), min(0.08, np.ptp(x) / 2.0)],
            ),
            maxfev=10000,
        )
        width = edge_width(p[2], p[3], temperature_K)
        denom = max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
        r2 = 1.0 - float(np.sum((y - edge_model(x, *p, temperature_K)) ** 2) / denom)
        return {
            "fit_ok": True,
            "ef_eV": float(p[2]),
            "sigma_EF_meV": float(np.sqrt(max(cov[2, 2], 0.0)) * 1000.0),
            "w1090_meV": width,
            "sigma_resolution_meV": float(p[3] * 1000.0),
            "r2": r2,
            "anchor_eV": anchor,
            "n_window": len(x),
        }
    except (RuntimeError, ValueError) as exc:
        return {"fit_ok": False, "reason": str(exc)}


def lorentz(
    al: np.ndarray, b0: float, b1: float, amplitude: float, pos: float, gamma: float
) -> np.ndarray:
    """Single Lorentzian peak on a linear background."""
    return b0 + b1 * (al - np.mean(al)) + amplitude / (1.0 + ((al - pos) / gamma) ** 2)


def fit_mdc(
    al: np.ndarray, intensity: np.ndarray, center: float | None = None
) -> dict[str, Any]:
    """Fit a single Lorentzian MDC peak within +/-4.5 degrees of ``center``."""
    al_arr = np.asarray(al, float)
    int_arr = np.asarray(intensity, float)
    if center is None:
        smooth = gaussian_filter1d(int_arr, 3.0, mode="reflect")
        peaks, _ = find_peaks(smooth, prominence=max(float(np.ptp(smooth)) * 0.015, 1e-9))
        interior = peaks[(al_arr[peaks] > al_arr[0] + 4.5) & (al_arr[peaks] < al_arr[-1] - 4.5)]
        center = (
            float(al_arr[interior[np.argmax(smooth[interior])]])
            if len(interior)
            else float(al_arr[np.argmax(smooth)])
        )
    mask = np.abs(al_arr - center) <= 4.5
    al_sub, int_sub = al_arr[mask], int_arr[mask]
    try:
        p, cov = curve_fit(
            lorentz,
            al_sub,
            int_sub,
            p0=[float(np.min(int_sub)), 0.0, float(np.ptp(int_sub)), center, 0.8],
            bounds=(
                [-np.inf, -np.inf, 0.0, max(al_sub[0], center - 2.0), 1e-4],
                [np.inf, np.inf, np.inf, min(al_sub[-1], center + 2.0), 4.5],
            ),
            maxfev=10000,
        )
        y = lorentz(al_sub, *p)
        denom = float(np.sum((int_sub - np.mean(int_sub)) ** 2))
        return {
            "fit_ok": True,
            "r2": float(1.0 - np.sum((int_sub - y) ** 2) / denom) if denom > 0 else float("nan"),
            "pos": float(p[3]),
            "sigma_pos": float(np.sqrt(max(cov[3, 3], 0.0))),
            "fwhm": float(2.0 * p[4]),
            "alpha_center": center,
        }
    except (RuntimeError, ValueError) as exc:
        return {"fit_ok": False, "reason": str(exc)}


def mdc_three(
    ev: np.ndarray,
    al: np.ndarray,
    image: np.ndarray,
    ef: float,
    reference: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Fit MDC peaks at -20, -50, and -100 meV below ``ef`` using reference-locked centers."""
    result: list[dict[str, Any]] = []
    for offset in (-20.0, -50.0, -100.0):
        mask = np.abs((ev - ef) * 1000.0 - offset) <= 5.0
        if np.any(mask):
            locked = fit_mdc(al, np.mean(reference[mask], axis=0)) if reference is not None else None
            fitted = fit_mdc(
                al,
                np.mean(image[mask], axis=0),
                center=locked["alpha_center"] if locked and locked["fit_ok"] else None,
            )
        else:
            fitted = {"fit_ok": False, "reason": "empty energy window"}
        result.append({"offset_meV": offset, **fitted})
    return result


def judge(
    ref_edge: dict[str, Any],
    cand_edge: dict[str, Any],
    ref_mdc: list[dict[str, Any]],
    cand_mdc: list[dict[str, Any]],
    ev: np.ndarray,
    al: np.ndarray,
    ref: np.ndarray,
    can: np.ndarray,
    window: np.ndarray,
) -> dict[str, Any]:
    """Evaluate pre-registered Fermi-edge, integral, and MDC physical-fidelity gates."""
    step = abs(float(np.median(np.diff(ev)))) * 1000.0
    angle = abs(float(np.median(np.diff(al))))
    er = float(np.sum(can[window]) / np.sum(ref[window]))
    full = float(np.sum(can) / np.sum(ref))
    ok = ref_edge["fit_ok"] and cand_edge["fit_ok"] and ref_edge.get("r2", 1.0) >= 0.80
    delta = abs(cand_edge["ef_eV"] - ref_edge["ef_eV"]) * 1000.0 if ok else float("nan")
    sigma = float(
        np.hypot(ref_edge.get("sigma_EF_meV", np.nan), cand_edge.get("sigma_EF_meV", np.nan))
    )
    shift = bool(ok and delta <= 2.0 * max(sigma, 0.05))
    step_ok = bool(ok and delta <= step)
    width = bool(ok and abs(cand_edge["w1090_meV"] / ref_edge["w1090_meV"] - 1.0) <= 0.10)
    integral = bool(abs(er - 1.0) <= 0.05)
    mrows: list[dict[str, Any]] = []
    for a, b in zip(ref_mdc, cand_mdc):
        evaluable = bool(a["fit_ok"] and a.get("r2", -np.inf) >= 0.90 and a["fwhm"] > 0.0)
        diff = abs(a["pos"] - b["pos"]) if evaluable and b["fit_ok"] else float("nan")
        mrows.append(
            {
                "mdc_evaluable": evaluable,
                "ref_fit_ok": a["fit_ok"],
                "pass_shift": bool(
                    evaluable
                    and b["fit_ok"]
                    and diff <= max(2.0 * np.hypot(a["sigma_pos"], b["sigma_pos"]), 0.5 * angle)
                ),
                "pass_step": bool(evaluable and b["fit_ok"] and diff <= angle),
                "pass_width": bool(
                    evaluable and b["fit_ok"] and abs(b["fwhm"] / a["fwhm"] - 1.0) <= 0.15
                ),
            }
        )
    joint = shift and width and integral
    return {
        "dEF_meV": delta,
        "pass_shift": shift,
        "pass_step": step_ok,
        "pass_width": width,
        "pass_integral": integral,
        "edc_window_ratio": er,
        "integral_ratio": full,
        "pass_joint_ef": joint,
        "mdc": mrows,
        "pass_joint_with_mdc": bool(
            joint
            and any(r["mdc_evaluable"] for r in mrows)
            and all(r["pass_shift"] and r["pass_width"] for r in mrows if r["mdc_evaluable"])
        ),
    }


def count_axis(
    drawn: np.ndarray, window: np.ndarray, g: tuple[float, float] = (0.22, 4.7)
) -> dict[str, Any]:
    """Summarize raw-count exposure observables on the drawn spectrum."""
    crop = drawn[window]
    return {
        "edc_window_total_intensity": float(np.sum(crop)),
        "edc_window_mean_per_pixel": float(np.mean(crop)),
        "cut_median_intensity": float(np.median(drawn)),
        "cut_p90_intensity": float(np.percentile(drawn, 90)),
        "effective_gain_g_range": list(g),
    }


def evaluate_case(
    ev: np.ndarray,
    al: np.ndarray,
    ref: np.ndarray,
    drawn: np.ndarray,
    f: float,
    method: str,
    checkpoint: str | Path | None = None,
    device: str = "cpu",
    temperature_K: float = 26.0,
    mu: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one complete Stage B physical-fidelity and image-quality evaluation."""
    mask = (al >= ALPHA_WINDOW[0]) & (al <= ALPHA_WINDOW[1])
    window = np.broadcast_to(mask, ref.shape)
    edc_ref = np.mean(ref[:, mask], axis=1)
    ref_edge = fit_edge(ev, edc_ref, temperature_K)
    ef = ref_edge["ef_eV"] if ref_edge["fit_ok"] else float(ev[np.argmin(np.gradient(edc_ref, ev))])
    above = np.broadcast_to(ev[:, None] > ef, ref.shape)
    floor = noise_variance_reference(ref, above)
    can = candidates(drawn, f, {method: checkpoint} if checkpoint else {}, device=device)[method]
    cand_edge = fit_edge(ev, np.mean(can[:, mask], axis=1), temperature_K)
    ref_mdc = mdc_three(ev, al, ref, ef)
    cand_mdc = mdc_three(ev, al, can, ef, reference=ref)
    return {
        "method": method,
        "metrics": metrics(can, ref, floor["above_ef"], mu),
        "noise_floor": floor,
        "reference_edge": ref_edge,
        "candidate_edge": cand_edge,
        "reference_mdc": ref_mdc,
        "candidate_mdc": cand_mdc,
        "decision": judge(ref_edge, cand_edge, ref_mdc, cand_mdc, ev, al, ref, can, window),
        "count_axis": count_axis(drawn, window),
    }


def wilson(success: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    """Wilson score confidence interval for a binomial pass rate."""
    p = success / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / den
    half = z * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / den
    return {"pass_rate": p, "ci_low": float(center - half), "ci_high": float(center + half)}


def frontiers(rows: list[dict[str, Any]], threshold: float = 0.8) -> dict[str, float | None]:
    """Compute first-reach and sustained >=80% count-fraction usability frontiers."""
    ordered = sorted(rows, key=lambda r: r["f"])
    first = next((r["f"] for r in ordered if r["pass_rate"] >= threshold), None)
    sustained = next(
        (r["f"] for i, r in enumerate(ordered) if all(x["pass_rate"] >= threshold for x in ordered[i:])),
        None,
    )
    return {"first_reach_80pct": first, "sustained_80pct": sustained}
