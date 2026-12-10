"""Generate physically meaningful ARPES denoising showcase figures from pure synthetic spectra.

Produces four multi-panel figures under ``--output``:
  1. ``fig1_arpes_2d_comparison.png``: Oracle, noisy input, Gaussian(1 px), CNN denoised, and residual.
  2. ``fig2_edc_fermi_edge.png``: Angle-integrated EDCs, Fermi-edge zoom, FD fits, and EDC residuals.
  3. ``fig3_mdc_dispersion.png``: Multi-energy MDC cuts (-20, -50, -100 meV) with Lorentzian fits.
  4. ``fig4_usability_and_tradeoff.png``: Stage B usability frontier across count fractions f and
     image-vs-physics fidelity quadrant plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dccnn_arpes.data.noise import NoiseParameters, synthesize_noisy
from dccnn_arpes.evaluation import stage_b

_KB_EV_PER_K = 8.617333262e-5


def build_dispersive_arpes_oracle(
    *,
    n_ev: int = 192,
    n_alpha: int = 192,
    temperature_K: float = 26.0,
    resolution_eV: float = 0.005,
    ef_eV: float = 0.0,
    peak_intensity: float = 450.0,
    seed_angle: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a pure analytical dispersive ARPES cut with resolution-broadened Fermi edge.

    Constructs a single dominant sharp quasiparticle branch (weakly parabolic
    around ``alpha = seed_angle + 0.5`` with a subtle kink below -50 meV) plus
    an inelastic Shirley-like background and thermal Fermi-Dirac cutoff.
    """
    ev = np.linspace(-0.18, 0.06, n_ev, dtype=np.float64)
    al = np.linspace(-10.0, 10.0, n_alpha, dtype=np.float64)

    # Energy-dependent momentum center and self-energy broadening (kink-like linewidth growth)
    binding = np.maximum(ef_eV - ev, 0.0)
    k_center = seed_angle + 0.4 + 14.0 * binding - 24.0 * np.maximum(binding - 0.055, 0.0)
    gamma_0 = 0.32
    gamma_k = gamma_0 + 0.9 * binding  # sharp near E_F (~0.64 deg FWHM), broader deeper

    # Conserve 1D momentum spectral weight (~ 1/gamma_k) so angle-integrated EDC shows a flat FD step
    lorentz = (gamma_0 / gamma_k[:, None]) / (
        1.0 + ((al[None, :] - k_center[:, None]) / gamma_k[:, None]) ** 2
    )
    secondary = 0.18 / (1.0 + ((al[None, :] + 4.2 + 8.0 * binding[:, None]) / 0.90) ** 2)
    flat_bg = 0.05

    spectral = peak_intensity * (0.90 * lorentz + secondary + flat_bg)

    # Resolution-broadened Fermi-Dirac cutoff along energy
    de = abs(float(ev[1] - ev[0]))
    fd_raw = expit(-(ev - ef_eV) / (_KB_EV_PER_K * temperature_K))
    fd_broad = gaussian_filter1d(fd_raw, sigma=resolution_eV / de, mode="nearest", truncate=4.0)

    oracle = spectral * fd_broad[:, None] + 8.0
    return ev, al, oracle


def _style_axes() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def plot_fig1_2d_comparison(
    ev: np.ndarray,
    al: np.ndarray,
    oracle: np.ndarray,
    noisy: np.ndarray,
    gauss1: np.ndarray,
    denoised: np.ndarray,
    out_path: Path,
) -> None:
    """Plot 2D (eV, alpha) maps for Oracle, Noisy, Gaussian-1px, CNN, and CNN Residual."""
    _style_axes()
    ev_meV = ev * 1000.0
    extent = [float(al.min()), float(al.max()), float(ev_meV.min()), float(ev_meV.max())]
    vmax = float(np.percentile(oracle, 99.6))

    fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.4), constrained_layout=True)
    panels = [
        ("A. Oracle Truth (Noiseless)", oracle, "inferno", 0.0, vmax),
        ("B. Noisy Input (Shot + Stripes)", noisy, "inferno", 0.0, vmax),
        ("C. Gaussian (sigma = 1.0 px)", gauss1, "inferno", 0.0, vmax),
        ("D. Residual CNN Denoised", denoised, "inferno", 0.0, vmax),
        ("E. Removed Noise (Raw - CNN)", noisy - denoised, "RdBu_r", None, None),
    ]
    res_lim = float(np.percentile(np.abs(noisy - denoised), 99.2))
    for idx, (ax, (title, data, cmap, lo, hi)) in enumerate(zip(axes, panels, strict=True)):
        if lo is None:
            lo, hi = -res_lim, res_lim
        im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=lo, vmax=hi)
        ax.axhline(0.0, color="cyan" if cmap == "inferno" else "black", ls="--", lw=0.9, alpha=0.85)
        if idx == 0:
            for off in (-20.0, -50.0, -100.0):
                ax.axhline(off, color="white", ls=":", lw=0.8, alpha=0.75)
            ax.axvline(stage_b.ALPHA_WINDOW[0], color="lime", ls="-.", lw=0.8, alpha=0.7)
            ax.axvline(stage_b.ALPHA_WINDOW[1], color="lime", ls="-.", lw=0.8, alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel("Angle alpha (deg)")
        if idx == 0:
            ax.set_ylabel("E - E_F (meV)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Synthetic Dispersive ARPES Cut: Quasiparticle Band, Fermi Cutoff (E_F = 0), and Noise Removal",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_fig2_edc_fermi_edge(
    ev: np.ndarray,
    al: np.ndarray,
    oracle: np.ndarray,
    noisy: np.ndarray,
    gauss1: np.ndarray,
    denoised: np.ndarray,
    out_path: Path,
) -> dict[str, Any]:
    """Plot angle-integrated EDCs, Fermi-edge zoom with FD fits, and EDC residuals."""
    _style_axes()
    mask = (al >= stage_b.ALPHA_WINDOW[0]) & (al <= stage_b.ALPHA_WINDOW[1])
    ev_meV = ev * 1000.0

    edcs = {
        "Oracle": np.mean(oracle[:, mask], axis=1),
        "Noisy Input": np.mean(noisy[:, mask], axis=1),
        "Gaussian (1.0 px)": np.mean(gauss1[:, mask], axis=1),
        "Residual CNN": np.mean(denoised[:, mask], axis=1),
    }
    # Evaluate Fermi-edge fits away from the -180 meV boundary margin so edge-pixel
    # convolution effects do not hijack the steepest-gradient anchor.
    fit_mask = ev >= -0.12
    fits = {
        name: stage_b.fit_edge(ev[fit_mask], y[fit_mask], temperature_K=26.0)
        for name, y in edcs.items()
    }
    ref_fit = fits["Oracle"]
    ref_sum = float(np.sum(edcs["Oracle"]))

    colors = {
        "Oracle": "#111111",
        "Noisy Input": "#888888",
        "Gaussian (1.0 px)": "#1f77b4",
        "Residual CNN": "#c0262d",
    }

    fig, (ax_full, ax_zoom, ax_res) = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)

    # Panel A: Full EDC
    for name, y in edcs.items():
        lw = 2.0 if name in ("Oracle", "Residual CNN") else 1.2
        alpha = 0.55 if name == "Noisy Input" else 0.95
        ax_full.plot(ev_meV, y, label=name, color=colors[name], lw=lw, alpha=alpha)
    ax_full.axvline(0.0, color="#444444", ls="--", lw=0.9)
    ax_full.axvspan(-45.0, 35.0, color="#f2f2f2", alpha=0.8, zorder=0, label="Fermi-edge zoom")
    ax_full.set_title("A. Angle-Integrated EDC ([-2, +6] deg)")
    ax_full.set_xlabel("E - E_F (meV)")
    ax_full.set_ylabel("Mean Intensity (counts)")
    ax_full.legend(frameon=False, loc="upper right")

    # Panel B: Zoomed Fermi edge with fitted E_F and W10-90 annotations
    zoom = (ev_meV >= -45.0) & (ev_meV <= 35.0)
    info_lines = []
    for name in ("Oracle", "Noisy Input", "Gaussian (1.0 px)", "Residual CNN"):
        y = edcs[name]
        if name == "Noisy Input":
            ax_zoom.scatter(ev_meV[zoom], y[zoom], s=14, color=colors[name], alpha=0.65, label=name)
        else:
            ax_zoom.plot(ev_meV[zoom], y[zoom], color=colors[name], lw=1.9, label=name)
        fit = fits[name]
        ratio = float(np.sum(y)) / ref_sum
        if fit.get("fit_ok") and ref_fit.get("fit_ok"):
            def_meV = (fit["ef_eV"] - ref_fit["ef_eV"]) * 1000.0
            dw_pct = (fit["w1090_meV"] / ref_fit["w1090_meV"] - 1.0) * 100.0
            info_lines.append(
                f"{name}: dEF={def_meV:+.2f} meV, dW={dw_pct:+.1f}%, IR={ratio:.3f}"
            )
    ax_zoom.axvline(0.0, color="#444444", ls="--", lw=0.9)
    ax_zoom.set_title("B. Fermi-Edge Fidelity (T = 26 K)")
    ax_zoom.set_xlabel("E - E_F (meV)")
    ax_zoom.set_ylabel("Mean Intensity (counts)")
    ax_zoom.text(
        0.03,
        0.05,
        "\n".join(info_lines),
        transform=ax_zoom.transAxes,
        fontsize=7.8,
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
    )
    ax_zoom.legend(frameon=False, loc="upper right")

    # Panel C: EDC residuals relative to Oracle truth
    ref_edc = edcs["Oracle"]
    for name in ("Noisy Input", "Gaussian (1.0 px)", "Residual CNN"):
        res = edcs[name] - ref_edc
        rms = float(np.sqrt(np.mean(res**2)))
        ax_res.plot(
            ev_meV,
            res,
            color=colors[name],
            lw=1.4 if name != "Noisy Input" else 1.0,
            alpha=0.7 if name == "Noisy Input" else 0.95,
            label=f"{name} (RMS={rms:.1f})",
        )
    ax_res.axhline(0.0, color="#111111", ls="--", lw=0.9)
    ax_res.set_title("C. EDC Error vs Oracle (Candidate - Oracle)")
    ax_res.set_xlabel("E - E_F (meV)")
    ax_res.set_ylabel("Intensity Residual (counts)")
    ax_res.legend(frameon=False, loc="best")

    fig.suptitle(
        "Physical Observable Check I: Fermi-Edge Position, Width (W10-90), and Spectral Weight",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return fits


def plot_fig3_mdc_dispersion(
    ev: np.ndarray,
    al: np.ndarray,
    oracle: np.ndarray,
    noisy: np.ndarray,
    gauss1: np.ndarray,
    denoised: np.ndarray,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Plot MDC cuts at -20, -50, -100 meV showing dispersion & Lorentzian peak width."""
    _style_axes()
    offsets = (-20.0, -50.0, -100.0)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), constrained_layout=True)
    summary: list[dict[str, Any]] = []

    for ax, off in zip(axes, offsets, strict=True):
        emask = np.abs(ev * 1000.0 - off) <= 5.0
        mdc_oracle = np.mean(oracle[emask], axis=0)
        mdc_noisy = np.mean(noisy[emask], axis=0)
        mdc_gauss = np.mean(gauss1[emask], axis=0)
        mdc_cnn = np.mean(denoised[emask], axis=0)

        f_oracle = stage_b.fit_mdc(al, mdc_oracle)
        center = f_oracle.get("alpha_center", 0.0) if f_oracle.get("fit_ok") else 0.0
        f_noisy = stage_b.fit_mdc(al, mdc_noisy, center=center)
        f_gauss = stage_b.fit_mdc(al, mdc_gauss, center=center)
        f_cnn = stage_b.fit_mdc(al, mdc_cnn, center=center)

        win = np.abs(al - center) <= 3.0
        ax.scatter(al[win], mdc_noisy[win], s=16, color="#888888", alpha=0.6, label="Noisy Input")
        ax.plot(al[win], mdc_oracle[win], color="#111111", lw=2.0, label="Oracle Truth")
        ax.plot(al[win], mdc_gauss[win], color="#1f77b4", lw=1.6, ls="--", label="Gaussian (1.0 px)")
        ax.plot(al[win], mdc_cnn[win], color="#c0262d", lw=1.9, label="Residual CNN")

        notes = []
        for label, fit in (("Oracle", f_oracle), ("Noisy", f_noisy), ("Gauss1", f_gauss), ("CNN", f_cnn)):
            if fit.get("fit_ok") and f_oracle.get("fit_ok"):
                dfwhm = (fit["fwhm"] / f_oracle["fwhm"] - 1.0) * 100.0
                dpos = fit["pos"] - f_oracle["pos"]
                notes.append(
                    f"{label}: alpha={fit['pos']:.2f} ({dpos:+.3f}), FWHM={fit['fwhm']:.2f} ({dfwhm:+.1f}%)"
                )
        ax.set_title(f"MDC @ E - E_F = {off:.0f} meV")
        ax.set_xlabel("Angle alpha (deg)")
        ax.set_ylabel("Intensity (counts)")
        ax.text(
            0.03,
            0.97,
            "\n".join(notes),
            transform=ax.transAxes,
            fontsize=7.4,
            verticalalignment="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#ccc"},
        )
        if off == -20.0:
            ax.legend(frameon=False, loc="lower right")
        summary.append(
            {
                "offset_meV": off,
                "oracle": f_oracle,
                "noisy": f_noisy,
                "gaussian_1.0px": f_gauss,
                "residual_cnn": f_cnn,
            }
        )

    fig.suptitle(
        "Physical Observable Check II: Quasiparticle MDC Peak Position & Intrinsic Width Preservation",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return summary


def plot_fig4_usability_and_tradeoff(csv_path: Path, out_path: Path) -> None:
    """Plot Stage B usability frontier across count fractions and image-vs-physics tradeoff."""
    _style_axes()
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return

    methods = ("identity", "gaussian_0.5px", "gaussian_1.0px", "residual_cnn")
    labels = {
        "identity": "Identity (Raw / f)",
        "gaussian_0.5px": "Gaussian (0.5 px)",
        "gaussian_1.0px": "Gaussian (1.0 px)",
        "residual_cnn": "Residual CNN",
    }
    colors = {
        "identity": "#666666",
        "gaussian_0.5px": "#2ca02c",
        "gaussian_1.0px": "#1f77b4",
        "residual_cnn": "#c0262d",
    }

    linestyles = {
        "identity": ":",
        "gaussian_0.5px": "--",
        "gaussian_1.0px": "-.",
        "residual_cnn": "-",
    }

    fractions = sorted({float(r["fraction"]) for r in rows})
    fig, (ax_front, ax_quad) = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)

    # Panel A: Joint physics pass rate vs exposure fraction f (with Wilson 95% CI)
    for m in methods:
        ys, err_lo, err_hi = [], [], []
        for f in fractions:
            sub = [r for r in rows if r["method"] == m and float(r["fraction"]) == f]
            ok = sum(1 for r in sub if str(r["pass_joint_with_mdc"]).lower() == "true")
            ci = stage_b.wilson(ok, len(sub))
            p = ci["pass_rate"] * 100.0
            ys.append(p)
            err_lo.append(max(0.0, p - ci["ci_low"] * 100.0))
            err_hi.append(max(0.0, ci["ci_high"] * 100.0))
        ax_front.errorbar(
            fractions,
            ys,
            yerr=[err_lo, err_hi],
            marker="o",
            capsize=3,
            lw=2.0,
            ls=linestyles[m],
            color=colors[m],
            label=labels[m],
        )
    ax_front.axhline(80.0, color="black", ls="--", lw=1.0, label="80% Usability Frontier")
    ax_front.set_xscale("log")
    ax_front.minorticks_off()
    ax_front.set_xticks(fractions)
    ax_front.set_xticklabels([f"{f:g}" for f in fractions])
    ax_front.set_ylim(-5.0, 108.0)
    ax_front.set_title("A. Stage B Joint Physical Pass Rate vs Exposure Fraction f")
    ax_front.set_xlabel("Exposure Count Fraction f (log scale)")
    ax_front.set_ylabel("Joint Physics Gate Pass Rate (%)")
    ax_front.legend(frameon=False, loc="lower right")

    # Panel B: Image Fidelity (SSIM) vs Physical Fidelity (|dEF| meV)
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        xs = [float(r["ssim_gauss"]) for r in sub]
        ys = [abs(float(r["dEF_meV"])) for r in sub]
        ax_quad.scatter(xs, ys, s=42, alpha=0.85, color=colors[m], label=labels[m])
    ax_quad.axvline(0.90, color="#333333", ls="--", lw=1.0)
    ax_quad.set_title("B. Image Fidelity (SSIM) vs Fermi-Edge Shift |dEF|")
    ax_quad.set_xlabel("Gaussian-Weighted SSIM (>= 0.90 image gate)")
    ax_quad.set_ylabel("|dE_F| vs Reference (meV)")
    ax_quad.legend(frameon=False, loc="upper left")

    fig.suptitle(
        "Dual-Layer Verification: Exposure Usability Frontier and Image-Physics Trade-off",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_showcase_from_checkpoint(
    *,
    checkpoint_path: Path,
    eval_csv_path: Path | None,
    output_dir: Path,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Run checkpoint on the pure analytical dispersive oracle and emit all showcase figures."""
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ev, al, oracle = build_dispersive_arpes_oracle()
    rng = np.random.default_rng(seed + 7)
    noisy = synthesize_noisy(
        oracle,
        NoiseParameters(
            poisson_peak_counts=120.0,
            background_fraction=0.0,
            stripe_probability=1.0,
            stripe_fraction=0.025,
        ),
        rng,
    )
    gauss1 = gaussian_filter(noisy, 1.0, mode="reflect", truncate=4.0)
    denoised = stage_b.cnn_predict(noisy, checkpoint_path, device="cpu")

    fig1 = output_dir / "fig1_arpes_2d_comparison.png"
    fig2 = output_dir / "fig2_edc_fermi_edge.png"
    fig3 = output_dir / "fig3_mdc_dispersion.png"
    plot_fig1_2d_comparison(ev, al, oracle, noisy, gauss1, denoised, fig1)
    edge_fits = plot_fig2_edc_fermi_edge(ev, al, oracle, noisy, gauss1, denoised, fig2)
    mdc_fits = plot_fig3_mdc_dispersion(ev, al, oracle, noisy, gauss1, denoised, fig3)

    generated = {
        "fig1_arpes_2d_comparison": str(fig1),
        "fig2_edc_fermi_edge": str(fig2),
        "fig3_mdc_dispersion": str(fig3),
        "edge_fits": edge_fits,
        "mdc_fits": mdc_fits,
    }
    if eval_csv_path is not None and eval_csv_path.is_file():
        fig4 = output_dir / "fig4_usability_and_tradeoff.png"
        plot_fig4_usability_and_tradeoff(eval_csv_path, fig4)
        generated["fig4_usability_and_tradeoff"] = str(fig4)
    (output_dir / "showcase_metrics.json").write_text(
        json.dumps(generated, indent=2), encoding="utf-8"
    )
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained denoiser .pt path.")
    parser.add_argument("--eval-csv", type=Path, default=None, help="Optional Stage B metrics CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "minimal_repro" / "figures",
        help="Output directory for showcase figures.",
    )
    args = parser.parse_args(argv)

    result = generate_showcase_from_checkpoint(
        checkpoint_path=args.checkpoint,
        eval_csv_path=args.eval_csv,
        output_dir=args.output,
    )
    print(f"Generated physics showcase figures under {args.output}")
    for key in (
        "fig1_arpes_2d_comparison",
        "fig2_edc_fermi_edge",
        "fig3_mdc_dispersion",
        "fig4_usability_and_tradeoff",
    ):
        if key in result:
            print(f"  - {key}: {result[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
