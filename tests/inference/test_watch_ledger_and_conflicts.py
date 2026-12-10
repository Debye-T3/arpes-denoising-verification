"""Unit tests for persistent --watch ledger, same-name conflict alerts, and 1-to-1 report binding."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_pipeline

from dccnn_arpes.io.xarray_h5 import write_cut
from dccnn_arpes.models import ResidualDenoiser2D


def _smoke_checkpoint(path: Path) -> None:
    model = ResidualDenoiser2D(channels=4, blocks=1)
    torch.save(
        {
            "schema_version": 2,
            "model_state": model.state_dict(),
            "optimizer_state": {},
            "scaler_state": {},
            "epoch": 2,
            "best_metric": 0.25,
            "config": {
                "model": {"name": "residual_denoiser_2d", "channels": 4, "blocks": 1},
                "data": {"crop_size": [8, 8]},
                "smoke_test": True,
                "scientific_use": False,
            },
            "hashes": {"data_sha256": "a" * 64},
            "versions": {"device": "cpu"},
            "smoke_test": True,
            "scientific_use": False,
        },
        path,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_fake_converter(payload_by_sha: dict[str, xr.DataArray]):
    def _convert(source: Path, raw_dir: Path, meta: dict, preview_enabled: bool = False, **kwargs):
        raw_dir.mkdir(parents=True, exist_ok=True)
        src_sha = meta.get("intensity_source_sha256") or _sha256(source)
        da = payload_by_sha[src_sha]
        stem = Path(meta.get("source_path") or source).stem
        out = raw_dir / f"{stem}.h5"
        idx = 1
        while out.exists():
            out = raw_dir / f"{stem}_{idx}.h5"
            idx += 1
        out_da = da.copy()
        out_da.attrs = {
            **da.attrs,
            "source_reader": "da30_pxt",
            "frame_type": "igor_wave",
            "intensity_source_path": str(meta.get("intensity_source_path", source)),
            "intensity_source_sha256": src_sha,
        }
        write_cut(out_da, out)
        return {"success": True, "output_path": str(out), "message": "ok"}

    return _convert


def _run_watch_cycles(monkeypatch, argv: list[str], sleep_side_effect) -> int:
    monkeypatch.setattr("sys.argv", ["run_pipeline.py", *argv])

    def _sleep(_sec):
        sleep_side_effect()

    monkeypatch.setattr(run_pipeline.time, "sleep", _sleep)
    return run_pipeline.main(argv)


def test_watch_ledger_persists_across_restart_and_isolates_same_name_conflict(tmp_path: Path, monkeypatch):
    in_dir = tmp_path / "incoming"
    out_dir = tmp_path / "output"
    in_dir.mkdir()

    ckpt = tmp_path / "best.pt"
    _smoke_checkpoint(ckpt)

    da_a = xr.DataArray(
        np.arange(12.0, dtype=np.float32).reshape(3, 4),
        dims=("eV", "alpha"),
        coords={"eV": [10.0, 10.5, 11.0], "alpha": [-2.0, 0.0, 2.0, 4.0]},
        attrs={"sample_id": "s1"},
    )
    da_b = xr.DataArray(
        (np.arange(12.0, dtype=np.float32).reshape(3, 4) + 50.0),
        dims=("eV", "alpha"),
        coords={"eV": [10.0, 10.5, 11.0], "alpha": [-2.0, 0.0, 2.0, 4.0]},
        attrs={"sample_id": "s2"},
    )

    pxt = in_dir / "sample.pxt"
    bytes_a = b"FAKE_PXT_CONTENT_ALPHA" * 8
    bytes_b = b"FAKE_PXT_CONTENT_BETA_" * 8
    sha_a = hashlib.sha256(bytes_a).hexdigest()
    sha_b = hashlib.sha256(bytes_b).hexdigest()

    monkeypatch.setattr(run_pipeline, "import_converter", lambda _root: _make_fake_converter({sha_a: da_a, sha_b: da_b}))
    monkeypatch.setattr(run_pipeline, "write_figure", lambda _r, _d, png, _n: png.write_bytes(b"png"))

    pxt.write_bytes(bytes_a)

    # Run 1: two watch polls let watch_ready stabilize and convert sample.pxt once
    calls = {"n": 0}

    def stop_after_3():
        calls["n"] += 1
        if calls["n"] >= 3:
            raise KeyboardInterrupt

    _run_watch_cycles(
        monkeypatch,
        ["--input", str(in_dir), "--output", str(out_dir), "--checkpoint", str(ckpt), "--watch", "--interval", "0.01"],
        stop_after_3,
    )

    orig_h5 = out_dir / "raw_h5" / "sample.h5"
    orig_rep = out_dir / "reports" / "sample" / "report.json"
    assert orig_h5.is_file() and orig_rep.is_file()
    orig_h5_sha = _sha256(orig_h5)
    orig_rep_sha = _sha256(orig_rep)
    ledger = json.loads((out_dir / "watch_ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1
    assert ledger["entries"][0]["artifact_stem"] == "sample"

    # Run 2 (M4 restart with same unchanged file): zero re-conversion and no sample_1.h5
    calls["n"] = 0
    _run_watch_cycles(
        monkeypatch,
        ["--input", str(in_dir), "--output", str(out_dir), "--checkpoint", str(ckpt), "--watch", "--interval", "0.01"],
        stop_after_3,
    )
    assert [p.name for p in (out_dir / "raw_h5").glob("*.h5")] == ["sample.h5"]
    assert _sha256(orig_h5) == orig_h5_sha
    assert _sha256(orig_rep) == orig_rep_sha

    # Run 3 (M5 in-session replacement with different content, plus mtime change)
    step = {"n": 0}

    def replace_mid_session():
        step["n"] += 1
        if step["n"] == 1:
            pxt.write_bytes(bytes_b)
            os.utime(pxt, (pxt.stat().st_atime + 5, pxt.stat().st_mtime + 5))
        elif step["n"] >= 5:
            raise KeyboardInterrupt

    _run_watch_cycles(
        monkeypatch,
        ["--input", str(in_dir), "--output", str(out_dir), "--checkpoint", str(ckpt), "--watch", "--interval", "0.01"],
        replace_mid_session,
    )

    # Original sample.h5 and reports/sample/report.json must remain byte-identical
    assert _sha256(orig_h5) == orig_h5_sha
    assert _sha256(orig_rep) == orig_rep_sha

    # Suffixed artifact and 1-to-1 bound report must exist
    suff_h5 = out_dir / "raw_h5" / "sample_1.h5"
    suff_rep = out_dir / "reports" / "sample_1" / "report.json"
    assert suff_h5.is_file() and suff_rep.is_file()
    rep1 = json.loads(suff_rep.read_text(encoding="utf-8"))
    assert rep1["source_sha256"] == sha_b
    assert Path(rep1["canonical_h5"]).resolve() == suff_h5.resolve()
    assert rep1["artifact_stem"] == "sample_1"
    assert "conflict_alert" in rep1

    # Explicit conflict record exists under conflicts/
    conflict_files = list((out_dir / "conflicts").glob("*.json"))
    assert len(conflict_files) == 1
    c_data = json.loads(conflict_files[0].read_text(encoding="utf-8"))
    assert c_data["original_sha256"] == sha_a
    assert c_data["incoming_sha256"] == sha_b
    assert c_data["original_report"] == str(orig_rep)

    # index.csv preserves both rows across restart
    rows = list(csv.DictReader((out_dir / "index.csv").open(encoding="utf-8")))
    assert len(rows) == 2
