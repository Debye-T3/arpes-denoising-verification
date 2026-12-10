"""Export a double-blind anonymous review snapshot from the sanitized release tree."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_release import SKIP_DIRS, audit_tree

TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".txt", ".template"}

ANONYMIZE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bNSRL\s+BL13U\b", re.IGNORECASE), "[ANONYMIZED_FACILITY_BEAMLINE]"),
    (re.compile(r"\bNSRL\b", re.IGNORECASE), "[ANONYMIZED_FACILITY]"),
    (re.compile(r"\bBL13U\b", re.IGNORECASE), "[ANONYMIZED_BEAMLINE]"),
    (re.compile(r"https?://github\.com/[^\s)>\"']+", re.IGNORECASE), "[ANONYMIZED_REPOSITORY_URL]"),
    (re.compile(r"\bDebye-T3\b", re.IGNORECASE), "[ANONYMIZED_OWNER]"),
)


def export_anonymous_snapshot(
    source_root: Path,
    destination: Path,
    *,
    redact_license_holder: bool = False,
    overwrite: bool = False,
) -> dict[str, object]:
    """Copy whitelisted source files to ``destination`` with double-blind redactions."""
    source_root = source_root.resolve()
    destination = destination.resolve()
    if destination == source_root or source_root in destination.parents or destination in source_root.parents:
        raise ValueError("destination must not overlap source_root")
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"destination already exists: {destination}")
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    copied = 0
    for src_path in sorted(source_root.rglob("*")):
        rel = src_path.relative_to(source_root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if not src_path.is_file():
            continue
        dst_path = destination / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if src_path.suffix.lower() in TEXT_SUFFIXES or src_path.name in {"LICENSE", ".gitignore", ".gitattributes"}:
            content = src_path.read_text(encoding="utf-8")
            if rel.as_posix() not in {
                "scripts/audit_release.py",
                "scripts/export_anonymous_snapshot.py",
                "tests/test_release_audit.py",
            }:
                for pattern, replacement in ANONYMIZE_SUBS:
                    content = pattern.sub(replacement, content)
                if redact_license_holder and src_path.name in {"LICENSE", "README.md"}:
                    content = re.sub(
                        r"Hyperhaven",
                        "[ANONYMIZED_UPSTREAM_HOLDER_RESTORE_MIT_ON_PUBLICATION]",
                        content,
                        flags=re.IGNORECASE,
                    )
            dst_path.write_text(content, encoding="utf-8", newline="\n")
        else:
            shutil.copy2(src_path, dst_path)
        copied += 1

    extra = ["Hyperhaven"] if redact_license_holder else []
    audit = audit_tree(destination, mode="anonymous", extra_patterns=extra)
    if not audit["ok"]:
        raise RuntimeError(f"anonymous snapshot failed audit: {audit}")
    return {"copied_files": copied, "destination": str(destination), "audit": audit}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Source sanitized release repository.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination directory.")
    parser.add_argument(
        "--redact-license-holder",
        action="store_true",
        help="Also redact the upstream MIT copyright holder name for strict double-blind review.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing destination.")
    args = parser.parse_args(argv)

    result = export_anonymous_snapshot(
        args.source,
        args.output,
        redact_license_holder=args.redact_license_holder,
        overwrite=args.overwrite,
    )
    print(f"Exported {result['copied_files']} files to {result['destination']} (anonymous audit PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
