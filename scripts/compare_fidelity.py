"""Compare synthetic-thinning fidelity across checkpoints and references.

Wraps ``validate_fidelity.py``: for every checkpoint x reference pair it runs
the fidelity evaluation (or reuses an existing summary.json) and aggregates
the results into comparison.csv / comparison.md.

Example:

    uv run python scripts/compare_fidelity.py \
        --check "baseline=./checkpoints/baseline.pt" "linear=./checkpoints/linear.pt" \
        --references ref_a.h5 ref_b.h5 ref_c.h5 \
        --fractions 3 0.4444 9 --seeds 5 \
        --output ./outputs/fidelity_compare
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("validate_fidelity.py")
PROTOCOL = "poisson_rate_fraction_v2"
ESTIMATOR_PROTOCOL = "reference_gradient_window_quality_v3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolved_fraction(fraction: float) -> float:
    if not 0 < fraction < float("inf"):
        raise ValueError("fraction must be finite and positive")
    return 1.0 / fraction if fraction >= 1.0 else fraction


FIELDS = [
    "checkpoint",
    "reference",
    "fraction",
    "n",
    "n_fit_valid",
    "n_fit_failed",
    "n_cum_valid",
    "ef_shift_cum_mean_meV",
    "ef_shift_cum_sd_meV",
    "ef_shift_fit_mean_meV",
    "ef_shift_fit_sd_meV",
    "width_rel_err_cum_mean",
    "width_rel_err_cum_sd",
    "width_rel_err_fit_mean",
    "nrmse_thin_mean",
    "nrmse_den_mean",
    "ssim_thin_mean",
    "ssim_den_mean",
    "integral_mean",
]


def parse_pairs(items: list[str]) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    for item in items:
        if "=" not in item:
            raise SystemExit(f"expected NAME=PATH, got {item!r}")
        name, raw = item.split("=", 1)
        pairs.append((name.strip(), Path(raw).expanduser().resolve()))
    return pairs


def run_reference(
    reference: Path,
    checkpoint: Path,
    fractions: list[float],
    seeds: int,
    outdir: Path,
    alpha_window: tuple[float, float],
) -> dict[str, dict]:
    summary_path = outdir / "summary.json"
    if summary_path.exists():
        record = json.loads(summary_path.read_text(encoding="utf-8"))
        meta = record.get("protocol", {})
        expected = {
            "protocol": PROTOCOL,
            "estimator_protocol": ESTIMATOR_PROTOCOL,
            "reference_sha256": sha256_file(reference),
            "checkpoint_sha256": sha256_file(checkpoint),
            "fractions": [resolved_fraction(value) for value in fractions],
            "seeds": seeds,
            "alpha_window": list(alpha_window),
        }
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"incompatible/stale fidelity cache at {summary_path}; choose a fresh --output"
            )
        return record["summary"]
    outdir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(SCRIPT),
        "--reference",
        str(reference),
        "--checkpoint",
        str(checkpoint),
        "--fractions",
        *(str(value) for value in fractions),
        "--seeds",
        str(seeds),
        "--output",
        str(outdir),
        "--alpha-window",
        *(str(value) for value in alpha_window),
    ]
    print("running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return json.loads(summary_path.read_text(encoding="utf-8"))["summary"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", nargs="+", required=True, help="NAME=PATH checkpoint entries.")
    parser.add_argument("--references", nargs="+", required=True)
    parser.add_argument("--fractions", nargs="+", type=float, default=[3.0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha-window", nargs=2, type=float, default=[-2.0, 6.0])
    args = parser.parse_args(argv)

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for name, checkpoint in parse_pairs(args.check):
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        for raw_reference in args.references:
            reference = Path(raw_reference).expanduser().resolve()
            per_globals = output / name / reference.stem
            summary = run_reference(
                reference,
                checkpoint,
                args.fractions,
                args.seeds,
                per_globals,
                (args.alpha_window[0], args.alpha_window[1]),
            )
            for fraction, metrics in summary.items():
                rows.append(
                    {
                        "checkpoint": name,
                        "reference": reference.stem,
                        "fraction": fraction,
                        "n": metrics.get("n"),
                        **{field: metrics.get(field) for field in FIELDS if field in metrics},
                    }
                )

    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Fidelity comparison",
        "",
        "Criteria: EF shift <= 1 energy step, edge width relative error <= 10%, integral ratio 0.95-1.05.",
        "",
    ]
    for name, _ in parse_pairs(args.check):
        subset = [row for row in rows if row["checkpoint"] == name]
        if not subset:
            continue
        lines += [f"## {name}", "", "| reference | fraction | n | fit valid | EF cum (meV) | EF fit (meV) | width cum | width fit | NRMSE thin | NRMSE den | SSIM thin | SSIM den | integral |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in subset:
            def fmt(value, digits=4):
                return "n/a" if value is None else f"{value:.{digits}f}"

            lines.append(
                "| {reference} | {fraction} | {n} | {fit_valid} | {efc} | {eff} | {wc} | {wf} | {nt} | {nd} | {st} | {sd} | {integral} |".format(
                    reference=row["reference"],
                    fraction=row["fraction"],
                    n=row["n"],
                    fit_valid=row.get("n_fit_valid"),
                    efc=fmt(row.get("ef_shift_cum_mean_meV"), 2),
                    eff=fmt(row.get("ef_shift_fit_mean_meV"), 2),
                    wc=fmt(row.get("width_rel_err_cum_mean")),
                    wf=fmt(row.get("width_rel_err_fit_mean")),
                    nt=fmt(row.get("nrmse_thin_mean")),
                    nd=fmt(row.get("nrmse_den_mean")),
                    st=fmt(row.get("ssim_thin_mean")),
                    sd=fmt(row.get("ssim_den_mean")),
                    integral=fmt(row.get("integral_mean")),
                )
            )
        lines.append("")
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output / 'comparison.csv'} and {output / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
