"""Guard real-pair conventions, held-view archive checks and fit exclusions."""
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import benchmark_curated_pair_smoothers as bench
from validate_fidelity import fermi


def make_edge() -> xr.DataArray:
    energy = np.linspace(-0.3, 0.1, 161)
    alpha = np.linspace(-3, 7, 23)
    profile = fermi(energy, 1.5, 10, -0.02, 0.012)
    return xr.DataArray(profile[:, None] * (1 + .02 * alpha[None, :]),
                         dims=("eV", "alpha"), coords={"eV": energy, "alpha": alpha})


def test_measured_pair_nrmse_and_ssim_keep_original_definitions():
    high = make_edge()
    low = high * 1.1
    cnn = low.copy(data=low.values * 0.8)
    rows = {row["method"]: row for row in bench._conduct_comparison(low, high, cnn, (-2, 6))}
    assert set(rows) == set(bench.METHODS)
    span = float(np.ptp(high.values))
    raw = rows["identity"]
    assert raw["nrmse"] == pytest.approx(np.sqrt(np.mean((low.values - high.values)**2)) / span)
    assert raw["ssim"] == pytest.approx(structural_similarity(high.values, low.values, win_size=7, data_range=span))
    for method in bench.METHODS[1:3]:
        assert rows[method]["output_to_low_sum"] == pytest.approx(1.0, abs=1e-14)
        assert rows[method]["output_to_high_sum"] == pytest.approx(1.1, abs=1e-14)
    assert rows["cnn"]["output_to_low_sum"] == pytest.approx(0.8)
    assert rows["cnn"]["output_to_high_sum"] == pytest.approx(0.88)
    assert rows["cnn"]["ef_shift_meV"] == pytest.approx(0.0, abs=1e-4)


def test_grid_mismatch_rejected_without_reinterpolation():
    high = make_edge()
    with pytest.raises(ValueError, match="coordinates must match exactly"):
        bench._conduct_comparison(high, high, high.assign_coords(alpha=high.alpha + 0.01), (-2, 6))


def test_invalid_archived_edge_cannot_acquire_a_numeric_result():
    old = {"den_fit_ok": False, "den_fit_reason": "off window", "den_ef_shift_meV": None,
           "den_width_rel_err": None, "den_to_low_integral_ratio": 0.94, "den_to_reference_integral_ratio": 0.9}
    row = {"method": "cnn", "fit_ok": False, "fit_reason": "off window", "ef_shift_meV": None,
           "width_rel_err": None, "output_to_low_sum": 0.94, "output_to_high_sum": 0.9}
    bench._verify_original(old, row)
    with pytest.raises(ValueError, match="previously invalid"):
        bench._verify_original(old, {**row, "ef_shift_meV": 0.0})
    with pytest.raises(ValueError, match="output_to_high_sum"):
        bench._verify_original(old, {**row, "output_to_high_sum": 0.94})
