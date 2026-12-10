"""Mixed-branch regression: a 3D DA30 ZIP map must never enter the 2D cut/CNN path.

Locked before the minimal integration (RSI task A, step 3): the ZIP map branch may
write only the canonical HDF5, QC, index entry and a Manager request; the 2D PXT/TXT
branch keeps loading the cut and running the CNN denoiser unchanged.
"""

from __future__ import annotations

import importlib.util
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_pipeline.py"
spec = importlib.util.spec_from_file_location("run_pipeline_map_branch", SCRIPT)
assert spec is not None and spec.loader is not None
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def write_map_h5(path: Path, depth: int = 5, height: int = 4, width: int = 3) -> np.ndarray:
    """Write a canonical 3D map (beta, alpha, eV) and return its values."""
    values = np.arange(depth * height * width, dtype=np.float32).reshape(depth, height, width)
    data = xr.DataArray(
        values,
        dims=("beta", "alpha", "eV"),
        coords={
            "beta": np.linspace(-14.0, 14.0, depth),
            "alpha": np.linspace(-1.0, 1.0, height),
            "eV": np.linspace(39.0, 41.0, width),
        },
        name="Finemap",
        attrs={"source_format": "zip", "selected_region": "Finemap"},
    )
    data.to_netcdf(path, engine="h5netcdf")
    return values


def write_cut_h5(path: Path, attrs: dict) -> None:
    data = xr.DataArray(
        np.arange(20, dtype=np.float32).reshape(4, 5),
        dims=("eV", "alpha"),
        coords={"eV": np.linspace(-0.3, 0.1, 4), "alpha": np.linspace(-10, 10, 5)},
        name="cut",
        attrs=attrs,
    )
    data.to_netcdf(path, engine="h5netcdf")


def test_three_d_map_writes_canonical_h5_only_and_skips_cut_path(tmp_path, monkeypatch):
    source = tmp_path / "sample_map.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("Spectrum_Finemap.bin", b"\0" * 8)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"placeholder weights")
    h5 = tmp_path / "sample_map.h5"
    values = write_map_h5(h5)
    manager = tmp_path / "ImageTool Manager.exe"
    manager.write_bytes(b"placeholder exe")
    calls = {"denoise": 0}
    requested = []

    def forbidden_denoise(*_args, **_kwargs):
        calls["denoise"] += 1
        raise AssertionError("a 3D map must not run the 2D CNN denoiser")

    monkeypatch.setattr(pipeline, "denoise_file", forbidden_denoise)
    monkeypatch.setattr(
        pipeline, "load_cut",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("a 3D map must not load a 2D cut")),
    )
    monkeypatch.setattr(
        pipeline, "launch_imagetool_preview",
        lambda _m, path: requested.append(str(path)) or {"status": "launched_unconfirmed", "h5": str(path)},
    )
    convert = lambda *_a, **_k: {"success": True, "output_path": str(h5)}

    run_dir = tmp_path / "run"
    row = pipeline.process_file(
        source, run_dir, checkpoint, tmp_path, convert, manager, zip_region="Finemap"
    )

    assert row["status"] == "ok", row.get("error")
    assert row["artifact_kind"] == "map_3d"
    assert calls["denoise"] == 0
    assert row["denoised_h5"] is None
    assert row["denoise_seconds"] is None
    assert row["canonical_h5"] == str(h5)
    assert requested == [str(h5)]
    assert row["imagetool_preview"]["status"] == "launched_unconfirmed"
    assert Path(row["preview_png"]).is_file()
    assert row["qc"]["shape"] == [5, 4, 3]
    assert row["qc"]["intensity"]["sum"] == float(np.sum(values, dtype=np.float64))
    assert len(row["qc"]["beta_slices"]) == 2
    assert not (run_dir / "denoised").exists()

    pipeline.write_index(run_dir, [row])
    index_text = (run_dir / "index.csv").read_text(encoding="utf-8")
    assert "map_3d" in index_text
    pipeline.write_summary(run_dir, [row])
    assert (run_dir / "summary.md").is_file()


def test_two_d_cut_branch_keeps_load_cut_and_denoise_semantics(tmp_path, monkeypatch):
    source = tmp_path / "cut.txt"
    source.write_bytes(b"labelled txt")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"placeholder weights")
    attrs = {
        "source_reader": "da30_txt",
        "source_reader_protocol": "da30_labelled_txt_v1",
        "intensity_source_path": str(source.resolve()),
        "intensity_source_sha256": sha256(b"labelled txt").hexdigest(),
    }
    h5 = tmp_path / "cut.h5"
    write_cut_h5(h5, attrs)
    denoised = tmp_path / "cut_denoised.h5"
    write_cut_h5(denoised, attrs)
    seen = []
    monkeypatch.setattr(pipeline, "denoise_file", lambda *_a: seen.append("denoise") or denoised)
    monkeypatch.setattr(pipeline, "write_figure", lambda _a, _b, path, _t: path.write_bytes(b"PNG"))
    convert = lambda *_a, **_k: {"success": True, "output_path": str(h5)}

    row = pipeline.process_file(source, tmp_path / "run", checkpoint, tmp_path, convert)

    assert row["status"] == "ok", row.get("error")
    assert row["artifact_kind"] == "cut_2d"
    assert seen == ["denoise"]
    assert row["denoised_h5"] == str(denoised)
    assert row["qc"]["nrmse_by_std"] is not None


def test_zip_region_is_listed_and_validated_before_conversion(tmp_path):
    archive = tmp_path / "map.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("Spectrum_Finemap.bin", b"\0" * 8)
        handle.writestr("Spectrum_Rmap.bin", b"\0" * 8)
        handle.writestr("Finemap.ini", "[SES]\n")

    assert pipeline.zip_region_names(archive) == ["Finemap", "Rmap"]
    assert pipeline.require_zip_region(archive, "finemap") == "Finemap"
    assert pipeline.require_zip_region(archive, None) == ""  # multi-region needs an explicit choice
    with pytest.raises(ValueError, match="Available regions"):
        pipeline.require_zip_region(archive, "Missing")
