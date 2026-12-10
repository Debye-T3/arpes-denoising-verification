"""Tests for fixed, read-only smoothing controls and metric comparability."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_archived_smoothers.py"
spec = importlib.util.spec_from_file_location("benchmark_archived_smoothers", SCRIPT)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def cut(values: np.ndarray) -> xr.DataArray:
    return xr.DataArray(values, dims=("eV", "alpha"),
        coords={"eV": np.linspace(-0.3, 0.1, values.shape[0]),
                "alpha": np.linspace(-2, 6, values.shape[1])})


@pytest.mark.parametrize("sigma", [0.5, 1.0])
def test_reflect_smoothing_preserves_sum_and_constant(sigma):
    rng = np.random.default_rng(17)
    x = rng.poisson(10.0, size=(65, 21)).astype(float)
    before = x.copy()
    y = benchmark.smooth(x, sigma)
    np.testing.assert_array_equal(x, before)
    assert y.shape == x.shape and np.min(y) >= 0
    assert y.sum() == pytest.approx(x.sum(), rel=1e-14)
    np.testing.assert_allclose(benchmark.smooth(np.full_like(x, 7.0), sigma), 7.0)


def test_invalid_smoothing_is_rejected():
    for sigma in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            benchmark.smooth(np.ones((21, 21)), sigma)
    with pytest.raises(ValueError):
        benchmark.smooth(np.array([1.0]), 0.5)
    with pytest.raises(ValueError):
        benchmark.smooth(np.full((21, 21), np.nan), 0.5)


def test_identity_metrics_and_shared_fit_anchor():
    energy = np.linspace(-0.3, 0.1, 101)
    edc = benchmark.fidelity.fermi(energy, 2, 15, -0.02, 0.012)
    da = cut(np.repeat(edc[:, None], 21, axis=1))
    truth = benchmark.fidelity.edge_metrics(da, (-2, 6))
    score = benchmark.metrics(da, da.copy(), float(da.sum()), truth, (-2, 6))
    assert score["nrmse"] == 0
    assert score["ssim"] == pytest.approx(1.0)
    assert score["integral_ratio"] == 1.0
    assert score["fit_ok"]
    assert score["ef_shift_meV"] == pytest.approx(0.0, abs=1e-8)
    assert score["width_rel_err"] == pytest.approx(0.0, abs=1e-8)
    # A candidate on a different physical coordinate grid cannot be compared.
    with pytest.raises(ValueError):
        benchmark.metrics(da, da.assign_coords(eV=da.eV + 0.01), float(da.sum()), truth, (-2, 6))


def test_invalid_edge_keeps_image_metrics_without_fake_zero_shift():
    da = cut(np.ones((65, 21)))
    truth = benchmark.fidelity.edge_metrics(da, (-2, 6))
    score = benchmark.metrics(da, da.copy(), float(da.sum()), truth, (-2, 6))
    assert not score["fit_ok"]
    assert score["fit_reason"] == "reference fit invalid"
    assert score["ef_shift_meV"] is None
    assert score["width_rel_err"] is None
    assert score["nrmse"] == 0 and score["integral_ratio"] == 1
    summary = benchmark.aggregate([{"reference": "flat", "fraction": 1/3, "method": "identity", **score}])[0]
    assert summary["n_fit_valid"] == 0 and summary["ef_shift_meV_mean"] is None


def test_aggregation_uses_population_sd_and_all_seeds():
    rows = [{"reference": "test", "fraction": 1/3, "method": "identity", "fit_ok": True,
             "nrmse": float(i), "ssim": 1.0, "integral_ratio": 1.0,
             "ef_shift_meV": float(i), "width_rel_err": 0.0} for i in range(5)]
    summary = benchmark.aggregate(rows)[0]
    assert summary["n"] == summary["n_fit_valid"] == 5
    assert summary["nrmse_mean"] == 2.0
    assert summary["nrmse_sd"] == pytest.approx(np.sqrt(2.0))


def test_archived_metric_mismatch_stops_comparison():
    stored = {"nrmse_den": "0.1", "ssim_den": "0.9", "integral_ratio": "0.95",
              "fit_ok_den": "True", "fit_ok_truth": "True", "ef_fit_den": "1.001", "ef_fit_truth": "1",
              "w_fit_den": "0.011", "w_fit_truth": "0.01"}
    measured = {"nrmse": 0.1, "ssim": 0.9, "integral_ratio": 0.95, "fit_ok": True,
                "ef_shift_meV": 1.0, "width_rel_err": 0.1}
    benchmark.check_archived_metric(stored, measured, "cnn")
    for key in ("nrmse", "ssim", "integral_ratio", "ef_shift_meV", "width_rel_err"):
        with pytest.raises(ValueError):
            benchmark.check_archived_metric(stored, {**measured, key: 100.0}, "cnn")


def test_output_inside_archive_is_rejected_before_mutation(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    output = archive / "wrong-output"
    with pytest.raises(ValueError, match="overlap"):
        benchmark.main(["--archive-root", str(archive), "--output", str(output)])
    assert not output.exists()


def test_existing_output_is_not_overwritten(tmp_path):
    archive, output = tmp_path / "archive", tmp_path / "existing"
    archive.mkdir()
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        benchmark.main(["--archive-root", str(archive), "--output", str(output)])
    assert sentinel.read_text(encoding="utf-8") == "original"
