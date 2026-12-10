"""Guard against accidentally *increasing* Poisson exposure during validation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "validate_fidelity.py"
spec = importlib.util.spec_from_file_location("validate_fidelity", SCRIPT)
assert spec is not None and spec.loader is not None
fidelity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fidelity)


def test_fraction_resolver() -> None:
    assert fidelity.resolve_fraction(3) == pytest.approx(1 / 3)
    assert fidelity.resolve_fraction(0.4444) == pytest.approx(0.4444)
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fidelity.resolve_fraction(invalid)


def test_poisson_thinning_preserves_rate_and_increases_variance() -> None:
    reference = np.full(200_000, 100.0)
    rng = np.random.default_rng(123)
    full = fidelity.poisson_thin_rate(reference, 1.0, rng)
    quarter = fidelity.poisson_thin_rate(reference, 0.25, rng)
    # Poisson(rate*f)/f has E=rate, Var=rate/f; the former inverse-f
    # implementation instead had Var=rate*f (a fourfold noise reduction).
    assert np.mean(quarter) == pytest.approx(100.0, abs=0.1)
    assert np.var(full) == pytest.approx(100.0, rel=0.03)
    assert np.var(quarter) == pytest.approx(400.0, rel=0.03)
    assert np.var(quarter) > np.var(full)


def test_poisson_thinning_rejects_invalid_fraction_and_nonfinite_input() -> None:
    rng = np.random.default_rng(4)
    for invalid in (0, -1, 2, float("nan")):
        with pytest.raises(ValueError):
            fidelity.poisson_thin_rate(np.array([10.0]), invalid, rng)
    with pytest.raises(ValueError):
        fidelity.poisson_thin_rate(np.array([float("nan")]), 0.5, rng)


def test_featureless_spectra_are_not_edges() -> None:
    energy = np.linspace(-0.3, 0.3, 121)
    for edc in (np.full_like(energy, 10.0), 10.0 - energy):
        with pytest.raises(ValueError):
            fidelity.edge_fit(energy, edc)
        ef, width = fidelity.edge_cumulative(energy, edc)
        assert np.isnan(ef) and np.isnan(width)


def test_fermi_edge_remains_identifiable() -> None:
    energy = np.linspace(-0.3, 0.1, 401)
    edc = fidelity.fermi(energy, 2.0, 15.0, -0.02, 0.012)
    ef, width = fidelity.edge_fit(energy, edc)
    assert ef == pytest.approx(-0.02, abs=0.002)
    assert width == pytest.approx(0.012, abs=0.002)
    ef_cum, width_cum = fidelity.edge_cumulative(energy, edc)
    assert ef_cum == pytest.approx(-0.02, abs=0.005)
    assert width_cum > 0


def test_out_of_range_and_nonfinite_edge_fits_are_rejected(monkeypatch) -> None:
    energy = np.linspace(-0.3, 0.1, 401)
    edc = fidelity.fermi(energy, 2.0, 15.0, -0.02, 0.012)

    def off_detector(*args, **kwargs):
        return np.array([2.0, 15.0, 2.5, 0.5]), np.eye(4)

    monkeypatch.setattr(fidelity, "curve_fit", off_detector)
    with pytest.raises(ValueError):
        fidelity.edge_fit(energy, edc)
    with pytest.raises(ValueError):
        fidelity.edge_fit(energy, np.where(energy > 0, np.nan, edc))


def test_ef_stuck_at_fit_bound_is_not_a_valid_edge() -> None:
    energy = np.linspace(-0.2, 0.1, 301)
    edc = fidelity.fermi(energy, 2.0, 15.0, 0.03, 0.01)
    # Anchor 0 sets an upper EF bound at +0.03 eV. A good-looking residual
    # cannot justify reporting an optimum pinned to that search limit.
    with pytest.raises(ValueError, match="EF approaches fit bound"):
        fidelity.edge_fit(energy, edc, anchor_ef=0.0)


def test_reference_anchor_does_not_switch_to_a_competing_edge() -> None:
    energy = np.linspace(-0.4, 0.1, 501)
    reference = fidelity.fermi(energy, 2.0, 15.0, -0.02, 0.012)
    # The spurious, sharper earlier step wins the candidate's unrestricted gradient.
    candidate = reference + fidelity.fermi(energy, 0.0, 25.0, -0.25, 0.003)
    reference_ef, _ = fidelity.edge_fit(energy, reference)
    try:
        candidate_ef, _ = fidelity.edge_fit(energy, candidate, anchor_ef=reference_ef)
    except ValueError:
        return  # Explicitly unidentifiable is preferable to a false reported shift.
    assert candidate_ef == pytest.approx(reference_ef, abs=0.03)


def test_reference_and_identical_candidate_share_the_exact_fit_window() -> None:
    energy = np.linspace(-0.2, 0.12, 321)
    alpha = np.linspace(-2.0, 6.0, 13)
    # A second broad component makes the optimized EF differ from the initial
    # steepest-gradient landmark: re-centering on EF used to shift the window.
    spectrum = (fidelity.fermi(energy, 2, 15, -0.005, 0.02)
                + fidelity.fermi(energy, 0, 8, 0.04, 0.05))
    cut = xr.DataArray(
        np.broadcast_to(spectrum[:, None], (energy.size, alpha.size)),
        dims=("eV", "alpha"), coords={"eV": energy, "alpha": alpha},
    )
    reference = fidelity.edge_metrics(cut, (-2.0, 6.0))
    assert reference["fit_ok"]
    assert abs(reference["ef_fit"] - reference["fit_anchor_ef"]) > 0.001
    duplicate = fidelity.edge_metrics(
        cut, (-2.0, 6.0), anchor_ef=reference["fit_anchor_ef"]
    )
    assert duplicate["fit_ok"]
    assert duplicate["ef_fit"] == pytest.approx(reference["ef_fit"], abs=1e-10)
    assert duplicate["w_fit"] == pytest.approx(reference["w_fit"], abs=1e-10)


def test_all_invalid_fits_remain_traceable_without_destroying_other_metrics(tmp_path, monkeypatch) -> None:
    reference = tmp_path / "flat.h5"
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"test checkpoint, not used for inference")
    energy = np.linspace(-0.3, 0.1, 65)
    alpha = np.linspace(-2.0, 6.0, 13)
    xr.DataArray(
        np.full((energy.size, alpha.size), 10.0, dtype=np.float32),
        dims=("eV", "alpha"),
        coords={"eV": energy, "alpha": alpha},
        name="cut",
    ).to_netcdf(reference, engine="h5netcdf")
    monkeypatch.setattr(fidelity, "denoise_file", lambda source, _check, _out: source)
    output = tmp_path / "new-output"
    assert fidelity.main([
        "--reference", str(reference), "--checkpoint", str(checkpoint),
        "--fractions", "3", "--seeds", "2", "--output", str(output),
    ]) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))["summary"]["1/3"]
    assert summary["n"] == 2
    assert summary["n_fit_valid"] == 0
    assert summary["n_fit_failed"] == 2
    assert summary["ef_shift_fit_mean_meV"] is None
    assert summary["width_rel_err_fit_mean"] is None
    assert summary["integral_mean"] == pytest.approx(1.0)
    rows = (output / "fidelity.csv").read_text(encoding="utf-8")
    assert "fit_reason_truth" in rows
    assert "fit_ok_den" in rows


def test_same_poisson_but_old_estimator_cache_is_rejected(tmp_path) -> None:
    compare_spec = importlib.util.spec_from_file_location("compare_fidelity", SCRIPT.with_name("compare_fidelity.py"))
    assert compare_spec is not None and compare_spec.loader is not None
    compare = importlib.util.module_from_spec(compare_spec)
    compare_spec.loader.exec_module(compare)
    reference, checkpoint = tmp_path / "ref.h5", tmp_path / "best.pt"
    reference.write_bytes(b"reference")
    checkpoint.write_bytes(b"checkpoint")
    output = tmp_path / "old-cache"
    output.mkdir()
    (output / "summary.json").write_text(json.dumps({"protocol": {
        "protocol": "poisson_rate_fraction_v2",
        "estimator_protocol": "reference_gradient_window_v2",
        "reference_sha256": compare.sha256_file(reference),
        "checkpoint_sha256": compare.sha256_file(checkpoint),
        "fractions": [1 / 3], "seeds": 2, "alpha_window": [-2.0, 6.0],
    }, "summary": {"1/3": {"n": 2}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="stale fidelity cache"):
        compare.run_reference(reference, checkpoint, [3.0], 2, output, (-2.0, 6.0))
