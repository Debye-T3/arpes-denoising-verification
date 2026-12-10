"""Recompute live self-consistency gating vs offline dual-layer criteria and integral sensitivity.

Parameterizes the v6.9 post-hoc aggregation over Stage B sweep CSV outputs without
hardcoded workstation directories.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

F_GRID = [0.02, 0.05, 0.1, 0.2, 0.3333, 0.5, 0.75]


def parse_bool(val: str) -> bool:
    return str(val).strip().lower() == "true"


def parse_float(val: str) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sust80_frontier(rates_by_f: dict[float, float]) -> str | float:
    for i, f in enumerate(F_GRID):
        if all(rates_by_f.get(f2, 0.0) >= 0.80 - 1e-12 for f2 in F_GRID[i:]):
            return f
    return "never"


def method_group(row: dict[str, str]) -> str:
    m = row["method"]
    if m in ("identity", "gaussian_0.5px", "gaussian_1.0px"):
        return m
    if m == "cnn_prod_old":
        return "cnn_prod_old"
    arm = row.get("arm", "")
    return f"cnn_{arm}" if arm else m


def finalize_cm(counts: dict[tuple[Any, ...], dict[str, int]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, v in sorted(counts.items()):
        tp, fp, tn, fn = v["tp"], v["fp"], v["tn"], v["fn"]
        fpr = fp / (fp + tn) if (fp + tn) > 0 else None
        fnr = fn / (fn + tp) if (fn + tp) > 0 else None
        live_rate = (tp + fp) / v["n"] if v["n"] > 0 else None
        truth_rate = (tp + fn) / v["n"] if v["n"] > 0 else None
        key_str = "|".join(str(x) for x in k)
        out[key_str] = {
            **v,
            "live_pass_rate": round(live_rate, 4) if live_rate is not None else None,
            "truth_pass_rate": round(truth_rate, 4) if truth_rate is not None else None,
            "fpr": round(fpr, 4) if fpr is not None else None,
            "fnr": round(fnr, 4) if fnr is not None else None,
        }
    return out


def compute_summary(
    emp_rows: list[dict[str, str]],
    sm_rows: list[dict[str, str]],
    *,
    sensitivity_data: dict[str, Any] | None = None,
    empirical_ref_filter: str | None = None,
) -> dict[str, Any]:
    """Compute self-consistency confusion matrices and integral-threshold sensitivity."""
    all_rows = emp_rows + sm_rows
    phys_rows = [r for r in all_rows if parse_bool(r.get("evaluate_physics", ""))]

    id_index: dict[tuple[str, str, float, int], dict[str, str]] = {}
    for r in phys_rows:
        if r["method"] == "identity":
            key = (r["block"], r["ref"], float(r["f"]), int(r["rep"]))
            id_index[key] = r

    cm_by_block_group: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
    )
    cm_by_block_family: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
    )
    cm_vs_gate_by_block_family: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
    )
    cm_by_block_family_f: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "n": 0}
    )

    for r in phys_rows:
        if r["method"] == "identity":
            continue
        f_val = float(r["f"])
        idr = id_index.get((r["block"], r["ref"], f_val, int(r["rep"])))
        if idr is None:
            continue

        cand_ok = parse_bool(r["cand_fit_ok"])
        id_ok = parse_bool(idr["cand_fit_ok"])
        cand_ef = parse_float(r["cand_ef_eV"])
        id_ef = parse_float(idr["cand_ef_eV"])
        cand_sig = parse_float(r["cand_sigma_EF_meV"])
        id_sig = parse_float(idr["cand_sigma_EF_meV"])
        cand_w = parse_float(r["cand_w1090_meV"])
        id_w = parse_float(idr["cand_w1090_meV"])
        cand_ir = parse_float(r["edc_window_ratio"])
        id_ir = parse_float(idr["edc_window_ratio"])

        if (
            cand_ok
            and id_ok
            and math.isfinite(cand_ef)
            and math.isfinite(id_ef)
            and math.isfinite(cand_sig)
            and math.isfinite(id_sig)
            and math.isfinite(cand_w)
            and math.isfinite(id_w)
            and id_w > 0
            and math.isfinite(cand_ir)
            and math.isfinite(id_ir)
            and id_ir > 0
        ):
            tol_ef = max(0.10, 2.0 * math.sqrt(max(cand_sig, 0.05) ** 2 + max(id_sig, 0.05) ** 2))
            pass_shift_self = abs(cand_ef - id_ef) * 1000.0 <= tol_ef
            pass_width_self = abs(cand_w - id_w) / id_w <= 0.10
            pass_int_self = abs(cand_ir / id_ir - 1.0) <= 0.05
            live_pass = pass_shift_self and pass_width_self and pass_int_self
        else:
            live_pass = False

        offline_gate = parse_bool(r["pass_joint_with_mdc"])
        nrmse_std = parse_float(r["nrmse_std"])
        ssim_gauss = parse_float(r["ssim_gauss"])
        offline_dual = offline_gate and (nrmse_std <= 0.10) and (ssim_gauss >= 0.90)

        grp = method_group(r)
        fam = "gaussian" if r["method"].startswith("gaussian_") else "cnn"
        blk = r["block"]

        for bucket, truth in (
            (cm_by_block_group[(blk, grp)], offline_dual),
            (cm_by_block_family[(blk, fam)], offline_dual),
            (cm_vs_gate_by_block_family[(blk, fam)], offline_gate),
            (cm_by_block_family_f[(blk, fam, f_val)], offline_dual),
        ):
            bucket["n"] += 1
            if live_pass and truth:
                bucket["tp"] += 1
            elif live_pass and not truth:
                bucket["fp"] += 1
            elif not live_pass and not truth:
                bucket["tn"] += 1
            else:
                bucket["fn"] += 1

    m2_rows = [
        r
        for r in phys_rows
        if (
            r["block"] == "A_empirical"
            and (empirical_ref_filter is None or r["ref"] == empirical_ref_filter)
        )
        or (r["block"] == "B_smooth_truth")
    ]
    m2_summary: dict[str, Any] = {}
    for tol in (0.05, 0.07, 0.10):
        tol_key = f"pm_{round(tol * 100)}pct"
        cell_gate: dict[tuple[str, str, float], list[float]] = defaultdict(list)
        cell_dual: dict[tuple[str, str, float], list[float]] = defaultdict(list)
        for r in m2_rows:
            ref = r["ref"]
            grp = method_group(r)
            f_val = float(r["f"])
            ir = parse_float(r["edc_window_ratio"])
            pass_int_tol = math.isfinite(ir) and (abs(ir - 1.0) <= tol)
            gate_wo_int = (
                parse_bool(r["pass_shift"])
                and parse_bool(r["pass_step"])
                and parse_bool(r["pass_width"])
                and parse_bool(r["mdc_pass_all_evaluable"])
            )
            gate_tol = gate_wo_int and pass_int_tol
            dual_tol = (
                gate_tol
                and (parse_float(r["nrmse_std"]) <= 0.10)
                and (parse_float(r["ssim_gauss"]) >= 0.90)
            )
            cell_gate[(ref, grp, f_val)].append(1.0 if gate_tol else 0.0)
            cell_dual[(ref, grp, f_val)].append(1.0 if dual_tol else 0.0)

        refs = sorted({k[0] for k in cell_gate})
        grps = sorted({k[1] for k in cell_gate})
        tol_res: dict[str, Any] = {}
        for ref in refs:
            tol_res[ref] = {}
            for grp in grps:
                g_rates = {
                    f: sum(cell_gate[(ref, grp, f)]) / len(cell_gate[(ref, grp, f)])
                    for f in F_GRID
                    if cell_gate[(ref, grp, f)]
                }
                d_rates = {
                    f: sum(cell_dual[(ref, grp, f)]) / len(cell_dual[(ref, grp, f)])
                    for f in F_GRID
                    if cell_dual[(ref, grp, f)]
                }
                tol_res[ref][grp] = {
                    "sust80_gate": sust80_frontier(g_rates),
                    "sust80_dual": sust80_frontier(d_rates),
                    "gate_rates_by_f": {str(k): round(v, 4) for k, v in g_rates.items()},
                    "dual_rates_by_f": {str(k): round(v, 4) for k, v in d_rates.items()},
                }
        m2_summary[tol_key] = tol_res

    result: dict[str, Any] = {
        "m1_confusion_vs_dual": {
            "by_block_family": finalize_cm(cm_by_block_family),
            "by_block_group": finalize_cm(cm_by_block_group),
            "by_block_family_f": finalize_cm(cm_by_block_family_f),
        },
        "m1_confusion_vs_offline_gate": {
            "by_block_family": finalize_cm(cm_vs_gate_by_block_family),
        },
        "m2_integral_threshold_sensitivity": m2_summary,
    }

    if sensitivity_data is not None and "exp1_noise_and_rescaling" in sensitivity_data:
        exp1 = sensitivity_data["exp1_noise_and_rescaling"]
        sens_table: dict[str, Any] = {}
        for noise_cond, methods_dict in exp1.items():
            sens_table[noise_cond] = {}
            for mname, mdata in methods_dict.items():
                irs = [x["mean_ir"] for x in mdata["by_f"]]
                rescaled = mdata.get("rescaled_check", [])
                scales = [x["scale_applied"] for x in rescaled]
                sens_table[noise_cond][mname] = {
                    "sust80_gate": mdata["sust80_gate"],
                    "sust80_dual": mdata["sust80_dual"],
                    "mean_ir_min": min(irs),
                    "mean_ir_max": max(irs),
                    "scale_applied_min": min(scales) if scales else None,
                    "scale_applied_max": max(scales) if scales else None,
                    "rescaled_check": rescaled,
                }
        result["m2_step3_sensitivity_summary"] = sens_table
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep-dir",
        required=True,
        type=Path,
        help="Directory containing empirical_sweep_b4.csv and smooth_truth_sweep_b4.csv.",
    )
    parser.add_argument(
        "--sensitivity-json",
        type=Path,
        default=None,
        help="Optional step3_sensitivity.json path to summarize.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Destination directory for self_consistency_summary.json.",
    )
    parser.add_argument(
        "--empirical-ref",
        default=None,
        help="Optional empirical reference identifier filter for threshold sensitivity.",
    )
    args = parser.parse_args(argv)

    sweep_dir = args.sweep_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    emp_rows = load_rows(sweep_dir / "empirical_sweep_b4.csv")
    sm_path = sweep_dir / "smooth_truth_sweep_b4.csv"
    sm_rows = load_rows(sm_path) if sm_path.is_file() else []
    sens_data = (
        json.loads(args.sensitivity_json.read_text(encoding="utf-8"))
        if args.sensitivity_json and args.sensitivity_json.is_file()
        else None
    )

    summary = compute_summary(
        emp_rows,
        sm_rows,
        sensitivity_data=sens_data,
        empirical_ref_filter=args.empirical_ref,
    )
    out_path = out_dir / "self_consistency_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
