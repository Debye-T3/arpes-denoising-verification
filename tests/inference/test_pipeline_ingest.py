"""The scientific batch path must not infer from an unverified DA30 PXT."""

from __future__ import annotations

import importlib.util
import json
from hashlib import sha256
from pathlib import Path

import pytest
import xarray as xr

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_pipeline.py"
spec = importlib.util.spec_from_file_location("run_pipeline_ingest", SCRIPT)
assert spec is not None and spec.loader is not None
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def test_malformed_sidecar_is_reported_without_binary_retry(tmp_path, monkeypatch):
    source = tmp_path / "cut.pxt"
    source.write_bytes(b"placeholder PXT")
    source.with_suffix(".txt").write_bytes(b"malformed TXT")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"not used")
    attempts = []
    inference = []

    def convert(path, *_args, **options):
        attempts.append((path, options.get("pxt_require_txt")))
        raise ValueError("cannot find a complete labelled 2D export")

    monkeypatch.setattr(pipeline, "denoise_file", lambda *args: inference.append(args))
    run_dir = tmp_path / "run"
    row = pipeline.process_file(source, run_dir, checkpoint, tmp_path, convert)

    assert row["status"] == "failed"
    assert "cannot find a complete labelled 2D export" in row["error"]
    assert attempts == [(source, True)]
    assert not inference
    assert not list(run_dir.rglob("*.h5"))
    report = json.loads((run_dir / "reports" / "cut" / "report.json").read_text("utf-8"))
    assert report["status"] == "failed"
    assert "canonical_h5" not in report


@pytest.mark.parametrize("suffix, reader", [(".pxt", "txt_sidecar"), (".txt", "da30_txt")])
@pytest.mark.parametrize("reported_source_matches", [True, False])
def test_labelled_intensity_provenance_gates_inference(
    tmp_path, monkeypatch, suffix, reader, reported_source_matches
):
    source = tmp_path / f"cut{suffix}"
    text = source.with_suffix(".txt")
    source.write_bytes(b"input metadata")
    text.write_bytes(b"active intensity source")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test placeholder")
    expected_sha = sha256(b"active intensity source").hexdigest()
    path = tmp_path / "cut.h5"
    cut = xr.DataArray(
        [[1, 3], [2, 5]],
        dims=("eV", "alpha"),
        coords={"eV": [50, 51], "alpha": [-1, 1]},
        attrs={
            "source_reader": reader,
            "source_reader_protocol": "da30_labelled_txt_v1",
            "intensity_source_path": str(text.resolve()),
            "intensity_source_sha256": expected_sha if reported_source_matches else "0" * 64,
        },
    )
    cut.to_netcdf(path, engine="h5netcdf")
    inference = []
    monkeypatch.setattr(pipeline, "denoise_file", lambda *args: inference.append(args) or path)
    monkeypatch.setattr(pipeline, "write_figure", lambda _a, _b, path, _title: path.write_bytes(b"PNG"))
    convert = lambda *_args, **_kwargs: {"success": True, "output_path": str(path)}
    run_dir = tmp_path / "run"
    pipeline.process_file(source, run_dir, checkpoint, tmp_path, convert)
    report = json.loads((run_dir / "reports" / "cut" / "report.json").read_text("utf-8"))

    if reported_source_matches:
        assert len(inference) == 1
        assert report["status"] == "ok"
        assert report["ingest"] == {"status": "accepted_labelled_txt", **cut.attrs}
    else:
        assert not inference
        assert report["status"] == "failed"
        assert report["ingest"]["status"] == "rejected_labelled_txt"
        assert "DA30 TXT provenance mismatch" in report["error"]
        assert "canonical_h5" not in report
