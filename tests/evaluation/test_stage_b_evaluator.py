"""Unit and scale-invariance tests T1-T4 for the Stage B evaluator."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

from dccnn_arpes.evaluation.stage_b import (
    analytic_fd_lorentz,
    candidates,
    draw,
    edge_model,
    fit_edge,
    fit_mdc,
    frontiers,
    judge,
    mdc_three,
    metrics,
    noise_variance_reference,
    synthetic_pair,
    wilson,
)


def test_t1_analytic_recovery_and_rejection():
    ev = np.linspace(-0.2, 0.1, 601)
    al = np.linspace(-5.0, 5.0, 201)
    fit = fit_edge(ev, edge_model(ev, 7.0, 100.0, 0.0, 0.006))
    assert fit["fit_ok"] and abs(fit["ef_eV"]) < 0.001
    assert abs(fit["sigma_resolution_meV"] - 6.0) < 0.3

    grid = np.linspace(-0.08, 0.08, 8001)
    profile = gaussian_filter1d(
        expit(-grid / (8.617333262e-5 * 26.0)),
        0.006 / (grid[1] - grid[0]),
        mode="nearest",
    )
    cdf = np.cumsum(np.maximum(-np.gradient(profile, grid), 0.0))
    cdf /= cdf[-1]
    true_width = (np.interp(0.9, cdf, grid) - np.interp(0.1, cdf, grid)) * 1000.0
    assert abs(fit["w1090_meV"] - true_width) < 0.5

    x = 10.0 + 100.0 / (1.0 + ((al - 0.5) / 0.6) ** 2)
    m = fit_mdc(al, x)
    assert m["fit_ok"] and abs(m["pos"] - 0.5) < 0.01 and abs(m["fwhm"] - 1.2) < 0.02

    mask = np.ones((ev.size, al.size), bool)
    img = np.ones(mask.shape)
    failed = judge(fit, {**fit, "ef_eV": 0.03}, [m], [m], ev, al, img, img, mask)
    assert not failed["pass_joint_ef"]


def test_t2_noise_floor_unbiased_limit():
    rng = np.random.default_rng(4)
    mu = np.full((256, 256), 200.0) + np.linspace(0.0, 10.0, 256)[:, None]
    ref, inp = synthetic_pair(mu, 10000.0, rng)
    out = inp / 10000.0
    floor = noise_variance_reference(ref, np.ones(ref.shape, bool))
    assert abs(floor["above_ef"] - mu.mean()) / mu.mean() < 0.16
    x = metrics(out, ref, floor["above_ef"], mu)
    assert abs(x["mse_nf_unclipped"]) < 15.0 and abs(x["mse_nf_vs_xref"]) < 15.0
    assert x["mse_oracle"] < 0.1


def test_t3_same_scale_for_all_methods():
    ev = np.linspace(-0.16, 0.07, 241)
    al = np.linspace(-5.0, 5.0, 101)
    ref = analytic_fd_lorentz(ev, al, 0.0, peak=0.4, gamma=0.7)
    raw = draw(ref, 0.5, 1, 2, 0)
    base = candidates(raw, 0.5)
    mask = np.broadcast_to((al >= -2.0) & (al <= 6.0), ref.shape)
    edge_ref = fit_edge(ev, np.mean(ref, axis=1))
    mdc_ref = mdc_three(ev, al, ref, edge_ref["ef_eV"])
    for c in (0.05, 17.3):
        scaled = candidates(c * raw, 0.5)
        for name, out in base.items():
            assert np.allclose(scaled[name], c * out, rtol=1e-12, atol=1e-9)
            m0, m1 = metrics(out, ref), metrics(scaled[name], c * ref)
            for field in ("nrmse_std", "ssim_gauss", "integral_ratio"):
                assert np.isclose(m0[field], m1[field], rtol=1e-10)
            e0 = fit_edge(ev, np.mean(out, axis=1))
            e1 = fit_edge(ev, np.mean(scaled[name], axis=1))
            r1 = fit_edge(ev, np.mean(c * ref, axis=1))
            for field in ("ef_eV", "w1090_meV"):
                assert np.isclose(e0[field], e1[field], atol=1e-5)
            mm0 = mdc_three(ev, al, out, edge_ref["ef_eV"], reference=ref)
            mm1 = mdc_three(ev, al, scaled[name], r1["ef_eV"], reference=c * ref)
            for a, b in zip(mm0, mm1):
                assert np.isclose(a["pos"], b["pos"], atol=1e-4)
                assert np.isclose(a["fwhm"], b["fwhm"], atol=1e-4)
            j0 = judge(edge_ref, e0, mdc_ref, mm0, ev, al, ref, out, mask)
            j1 = judge(r1, e1, mdc_three(ev, al, c * ref, r1["ef_eV"]), mm1, ev, al, c * ref, scaled[name], mask)
            for field in ("dEF_meV", "edc_window_ratio", "integral_ratio"):
                assert np.isclose(j0[field], j1[field], atol=1e-3)
            for field in (
                "pass_shift",
                "pass_step",
                "pass_width",
                "pass_integral",
                "pass_joint_ef",
                "pass_joint_with_mdc",
            ):
                assert j0[field] == j1[field]


def test_t4_cnn_f1_raw_equivalence():
    ref = np.arange(100.0, dtype=float).reshape(10, 10)
    out = candidates(ref, 1.0, {"cnn_prod_old": "unused"}, predict=lambda x, p, device: x.copy())
    assert np.array_equal(out["cnn_prod_old"], ref)
    assert wilson(40, 50)["pass_rate"] == 0.8
    assert frontiers([{"f": 0.1, "pass_rate": 0.8}, {"f": 0.5, "pass_rate": 0.7}]) == {
        "first_reach_80pct": 0.1,
        "sustained_80pct": None,
    }
