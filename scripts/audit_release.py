"""Automated sanitization, binary-exclusion, and anonymity audit for release trees."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "outputs",
    "workspace",
    "dist",
    "build",
}

FORBIDDEN_SUFFIXES = {
    ".h5",
    ".hdf5",
    ".pxt",
    ".pxp",
    ".ibw",
    ".pt",
    ".pth",
    ".ckpt",
    ".zip",
    ".png",
    ".pdf",
}

REQUIRED_FILES = (
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "configs/criteria_stage_b.json",
    "checksums/MANIFEST.sha256.template",
)

PUBLIC_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_drive_path", re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/](?:Users|Projects|Data|ZhouHY)")),
    ("unc_or_user_home", re.compile(r"C:[\\/]Users[\\/]|/Users/[A-Za-z0-9._-]+")),
    ("author_or_handle", re.compile(r"\b(?:ZhouHY|maxzhy)\b", re.IGNORECASE)),
    ("legacy_private_repo", re.compile(r"Debye-T3/DCCNN", re.IGNORECASE)),
    ("internal_converter", re.compile(r"convert_imagetool_demo")),
    ("workstation_gpu", re.compile(r"RTX\s*5080", re.IGNORECASE)),
    (
        "real_sample_id",
        re.compile(
            r"\b(?:nbvt\d+|th00\d{2}|NiNS\d+|Fe0\.33\w*|NiNbSe2|CrSBr|ZrSe(?:_\d+)?)\b",
            re.IGNORECASE,
        ),
    ),
)

ANONYMOUS_EXTRA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("beamline_or_facility", re.compile(r"\b(?:NSRL|BL13U)\b", re.IGNORECASE)),
    ("owner_handle", re.compile(r"\bDebye-T3\b", re.IGNORECASE)),
    ("upstream_github_url", re.compile(r"https?://github\.com/[^\s)>\"']+", re.IGNORECASE)),
)


def audit_tree(
    root: Path,
    *,
    mode: str = "public",
    extra_patterns: list[str] | None = None,
    check_required: bool = True,
) -> dict[str, Any]:
    """Audit ``root`` for binary leaks, machine paths, sample IDs, and anonymity leaks."""
    if mode not in ("public", "anonymous"):
        raise ValueError(f"unsupported audit mode: {mode!r}")
    root = root.resolve()
    patterns = list(PUBLIC_FORBIDDEN_PATTERNS)
    if mode == "anonymous":
        patterns.extend(ANONYMOUS_EXTRA_PATTERNS)
    for raw in extra_patterns or ():
        patterns.append((f"custom:{raw}", re.compile(re.escape(raw), re.IGNORECASE)))

    missing_required = (
        [rel for rel in REQUIRED_FILES if not (root / rel).is_file()] if check_required else []
    )
    forbidden_binaries: list[str] = []
    text_findings: list[dict[str, Any]] = []
    scanned_files = 0

    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden_binaries.append(rel.as_posix())
            continue
        # Skip self-definition patterns inside audit_release.py / export_anonymous_snapshot.py
        if rel.as_posix() in {
            "scripts/audit_release.py",
            "scripts/export_anonymous_snapshot.py",
            "tests/test_release_audit.py",
        }:
            continue
        scanned_files += 1
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            forbidden_binaries.append(f"{rel.as_posix()} (non-utf8 binary)")
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, regex in patterns:
                match = regex.search(line)
                if match:
                    text_findings.append(
                        {
                            "file": rel.as_posix(),
                            "line": lineno,
                            "rule": label,
                            "match": match.group(0),
                        }
                    )

    ok = not missing_required and not forbidden_binaries and not text_findings
    return {
        "root": str(root),
        "mode": mode,
        "ok": ok,
        "scanned_files": scanned_files,
        "missing_required": missing_required,
        "forbidden_binaries": forbidden_binaries,
        "text_findings": text_findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root to audit.",
    )
    parser.add_argument(
        "--mode",
        choices=("public", "anonymous"),
        default="public",
        help="Audit strictness: public (sanitized) or anonymous (double-blind).",
    )
    parser.add_argument(
        "--forbid",
        action="append",
        default=[],
        help="Additional case-insensitive literal substring to forbid.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the JSON audit report.",
    )
    args = parser.parse_args(argv)

    report = audit_tree(args.root, mode=args.mode, extra_patterns=args.forbid)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
