"""Tests for release sanitization auditing, double-blind export, and minimal reproduction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_release import audit_tree
from export_anonymous_snapshot import export_anonymous_snapshot
from reproduce_minimal import run_minimal_reproduction


def test_release_repository_passes_public_audit():
    repo_root = Path(__file__).resolve().parents[1]
    report = audit_tree(repo_root, mode="public")
    assert report["ok"] is True, report


def test_audit_detects_forbidden_binary_and_path_leaks(tmp_path):
    for rel in (
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "configs/criteria_stage_b.json",
        "checksums/MANIFEST.sha256.template",
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("clean\n", encoding="utf-8")

    (tmp_path / "weights.pt").write_bytes(b"fake")
    (tmp_path / "leaky.py").write_text('PATH = "D:/Projects/secret"\nREPO = "https://github.com/Debye-T3/DCCNN"\n', encoding="utf-8")

    report = audit_tree(tmp_path, mode="public")
    assert report["ok"] is False
    assert "weights.pt" in report["forbidden_binaries"]
    assert any(item["rule"] == "windows_drive_path" for item in report["text_findings"])
    assert any(item["rule"] == "legacy_private_repo" for item in report["text_findings"])


def test_export_anonymous_snapshot_passes_anonymous_audit(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    dest = tmp_path / "anon_snapshot"
    result = export_anonymous_snapshot(repo_root, dest, redact_license_holder=True)
    assert result["audit"]["ok"] is True
    assert (dest / "scripts" / "reproduce_minimal.py").is_file()
    anon_readme = (dest / "README.md").read_text(encoding="utf-8")
    anon_pyproject = (dest / "pyproject.toml").read_text(encoding="utf-8")
    assert "NSRL" not in anon_readme
    assert "BL13U" not in anon_readme
    assert "Debye-T3" not in anon_readme
    assert "Debye-T3" not in anon_pyproject


def test_minimal_pure_synthetic_reproduction_end_to_end(tmp_path):
    out_dir = tmp_path / "minimal_repro"
    summary = run_minimal_reproduction(
        out_dir,
        epochs=1,
        samples_per_epoch=4,
        replicates=2,
        fractions=(0.20, 0.75),
    )
    assert summary["status"] == "ok"
    assert summary["pipeline_status"] == "ok"
    assert Path(summary["pipeline_compare_png"]).is_file()
    assert Path(summary["stage_b_csv"]).is_file()
    loaded = json.loads((out_dir / "repro_summary.json").read_text(encoding="utf-8"))
    assert set(loaded["method_frontiers"]) == {
        "identity",
        "gaussian_0.5px",
        "gaussian_1.0px",
        "residual_cnn",
    }
