"""Opt-in ImageTool Manager launch never implies that a user saw the H5."""

from __future__ import annotations

import importlib.util
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_pipeline.py"
spec = importlib.util.spec_from_file_location("run_pipeline_preview", SCRIPT)
assert spec is not None and spec.loader is not None
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def test_manager_launch_passes_only_generated_h5_and_does_not_claim_display(tmp_path, monkeypatch):
    manager = tmp_path / "ImageTool Manager.exe"
    manager.write_bytes(b"test executable placeholder")
    h5 = tmp_path / "generated.h5"
    h5.write_bytes(b"h5 placeholder")
    calls = []
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *args, **kwargs: (
        calls.append((args, kwargs)) or SimpleNamespace(pid=123)
    ))

    result = pipeline.launch_imagetool_preview(manager, h5)
    assert result["status"] == "launched_unconfirmed"
    assert result["pid"] == 123
    assert calls == [(([str(manager), str(h5)],), {
        "cwd": str(manager.parent), "close_fds": True,
    })]


def test_manager_launch_failure_is_traceable_without_reclassifying_denoising(tmp_path, monkeypatch):
    manager = tmp_path / "ImageTool Manager.exe"
    h5 = tmp_path / "generated.h5"
    assert pipeline.launch_imagetool_preview(manager, h5)["status"] == "launch_failed"
    h5.write_bytes(b"h5 placeholder")
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *_a, **_kw: (
        (_ for _ in ()).throw(OSError("preview test failure"))
    ))
    result = pipeline.launch_imagetool_preview(manager, h5)
    assert result["status"] == "launch_failed"
    assert "preview test failure" in result["error"]


def test_pipeline_report_and_index_record_opt_in_launch_not_view(tmp_path, monkeypatch):
    source, checkpoint, manager = (
        tmp_path / "source.pxt", tmp_path / "best.pt", tmp_path / "ImageTool Manager.exe"
    )
    sidecar = source.with_suffix(".txt")
    for path in (source, sidecar, checkpoint, manager):
        path.write_bytes(b"placeholder")
    converted, denoised = tmp_path / "raw.h5", tmp_path / "denoised.h5"
    converted.write_bytes(b"converted")
    denoised.write_bytes(b"denoised")
    energy, alpha = np.linspace(-0.1, 0.1, 15), np.linspace(-2, 2, 13)
    values = 15 + np.arange(15)[:, None] + np.arange(13)[None, :]
    cut = xr.DataArray(
        values, dims=("eV", "alpha"), coords={"eV": energy, "alpha": alpha},
        attrs={
            "source_reader": "txt_sidecar",
            "source_reader_protocol": "da30_labelled_txt_v1",
            "intensity_source_path": str(sidecar.resolve()),
            "intensity_source_sha256": sha256(b"placeholder").hexdigest(),
        },
    )
    monkeypatch.setattr(pipeline, "denoise_file", lambda *_args: denoised)
    monkeypatch.setattr(pipeline, "load_cut", lambda _path: cut)
    monkeypatch.setattr(pipeline, "write_figure", lambda _a, _b, path, _title: path.write_bytes(b"PNG"))
    monkeypatch.setattr(pipeline.subprocess, "Popen", lambda *_args, **_kwargs: SimpleNamespace(pid=456))
    convert_file = lambda *_args, **_kwargs: {"success": True, "output_path": str(converted)}
    run_dir = tmp_path / "run"

    row = pipeline.process_file(source, run_dir, checkpoint, tmp_path, convert_file, manager)
    assert row["status"] == "ok"
    assert row["imagetool_preview"]["status"] == "launched_unconfirmed"
    assert Path(row["preview_png"]).is_file()
    assert "loader/view must be confirmed" in (run_dir / "reports" / "source" / "report.md").read_text()
    assert json.loads((run_dir / "reports" / "source" / "report.json").read_text())[
        "imagetool_preview"]["pid"] == 456
    pipeline.write_index(run_dir, [row])
    pipeline.write_summary(run_dir, [row])
    assert "launched_unconfirmed" in (run_dir / "index.csv").read_text()
    assert json.loads((run_dir / "summary.json").read_text())[
        "n_preview_launched_unconfirmed"] == 1
