"""One-click pure-synthetic end-to-end minimal reproduction for ARPES denoising & verification.

Generates synthetic 2D ARPES cuts purely from an analytical Fermi-Dirac x
Lorentzian spectrum (zero experimental data or real-reference derivation), builds
a leakage-safe manifest and split, runs a tiny CPU smoke training to produce a
checkpoint, executes canonical-HDF5 pipeline inference, and evaluates identity,
fixed Gaussian baselines, and the trained CNN with the Stage B physical-fidelity
and image-quality harness.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for path in (SRC_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import plot_physics_showcase
import run_pipeline

from dccnn_arpes.data.discovery import write_manifest_csv
from dccnn_arpes.data.noise import NoiseParameters, synthesize_noisy
from dccnn_arpes.data.pairing import write_pairs_csv
from dccnn_arpes.data.schema import ManifestRecord
from dccnn_arpes.evaluation import stage_b
from dccnn_arpes.io.xarray_h5 import write_cut
from dccnn_arpes.training.config import (
    DataConfig,
    LossConfig,
    ModelConfig,
    NoiseConfig,
    PathConfig,
    SamplingConfig,
    TrainConfig,
    TrainingConfig,
)
from dccnn_arpes.training.trainer import run_training


def build_synthetic_cut(
    *,
    record_id: str,
    peak_deg: float,
    temperature_K: float = 26.0,
    ef_eV: float = 0.0,
    scale: float = 1.0,
) -> xr.DataArray:
    """Create a pure analytical dispersive 2D ARPES DataArray with canonical (eV, alpha) dims."""
    ev, al, oracle = plot_physics_showcase.build_dispersive_arpes_oracle(
        temperature_K=temperature_K,
        ef_eV=ef_eV,
        peak_intensity=450.0 * scale,
        seed_angle=peak_deg,
    )
    return xr.DataArray(
        oracle.astype(np.float32),
        dims=("eV", "alpha"),
        coords={"eV": ev.astype(np.float32), "alpha": al.astype(np.float32)},
        name=record_id,
        attrs={
            "sample_id": f"synthetic_{record_id}",
            "temperature_K": float(temperature_K),
            "photon_energy_eV": 21.2,
            "polarization": "LH",
            "acquisition_time_s": 10.0,
            "sweep_count": 1,
            "source_format": "synthetic_dispersive_v1",
        },
    )


def run_minimal_reproduction(
    output_dir: Path,
    *,
    epochs: int = 20,
    samples_per_epoch: int = 64,
    replicates: int = 3,
    fractions: tuple[float, ...] = (0.10, 0.3333, 0.75),
    seed: int = 20261210,
) -> dict[str, Any]:
    """Run the complete pure-synthetic reproduction workflow under ``output_dir``."""
    output_dir = output_dir.expanduser().resolve()
    fixture_dir = output_dir / "fixture"
    h5_dir = fixture_dir / "canonical_h5"
    splits_dir = fixture_dir / "splits"
    train_out_dir = output_dir / "training"
    pipeline_out_dir = output_dir / "pipeline"
    eval_out_dir = output_dir / "stage_b_eval"
    for d in (h5_dir, splits_dir, train_out_dir, pipeline_out_dir, eval_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Pure synthetic fixture (separate synthetic sample_ids across train/val/test)
    specs = [
        ("syn_train_01", "train", -0.8, 0.000, 0.9),
        ("syn_train_02", "train", 0.6, -0.004, 1.1),
        ("syn_train_03", "train", -1.4, 0.005, 0.8),
        ("syn_train_04", "train", 1.2, -0.002, 1.2),
        ("syn_val_01", "val", -0.3, 0.002, 1.0),
        ("syn_test_01", "test", 0.0, 0.000, 1.0),
    ]
    records: list[ManifestRecord] = []
    by_split: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}
    test_cut_da: xr.DataArray | None = None

    for record_id, split, peak_deg, ef_eV, scale in specs:
        da = build_synthetic_cut(
            record_id=record_id,
            peak_deg=peak_deg,
            ef_eV=ef_eV,
            scale=scale,
        )
        h5_path = h5_dir / f"{record_id}.h5"
        write_cut(da, h5_path)
        rec = ManifestRecord(
            record_id=record_id,
            source_path=f"/virtual/synthetic/{record_id}.h5",
            converted_path=str(h5_path),
            sample_id=f"sample_{record_id}",
            acquisition_group=f"group_{split}",
            scan_type="cut",
            temperature_K=26.0,
            photon_energy_eV=21.2,
            polarization="LH",
            acquisition_time_s=10.0,
            sweep_count=1,
            review_status="reviewed",
            split=split,
        )
        records.append(rec)
        by_split[split].append(rec)
        if split == "test":
            test_cut_da = da

    manifest_path = fixture_dir / "records.csv"
    pairs_path = fixture_dir / "pairs.csv"
    provenance_path = fixture_dir / "data_provenance.smoke.json"
    write_manifest_csv(records, manifest_path)
    write_pairs_csv([], pairs_path)
    for split_name, split_records in by_split.items():
        write_manifest_csv(split_records, splits_dir / f"{split_name}.csv")
    provenance_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "classification": "controlled_smoke_fixture",
                "scientific_use": False,
                "record_ids": [r.record_id for r in records],
                "input_sha256": {
                    r.record_id: hashlib.sha256(Path(r.converted_path).read_bytes()).hexdigest()
                    for r in records
                },
                "generator": "scripts/reproduce_minimal.py",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. CPU mini-training of ResidualDenoiser2D (produces a converged demo checkpoint)
    train_cfg = TrainConfig(
        paths=PathConfig(
            manifest=manifest_path,
            pairs=pairs_path,
            splits=splits_dir,
            output=train_out_dir,
            provenance_path=provenance_path,
            smoke_provenance_path=provenance_path,
        ),
        seed=seed,
        model=ModelConfig(name="residual_denoiser_2d", channels=24, blocks=3),
        data=DataConfig(
            crop_size=(168, 168),
            samples_per_epoch=samples_per_epoch,
            sampling=SamplingConfig(A=0.0, B=0.0, C=1.0),
            identity_probability=0.15,
            noise=NoiseConfig(
                poisson_peak_counts=(40.0, 1500.0),
                background_fraction=(0.0, 0.0),
                stripe_probability=0.35,
                stripe_fraction=(0.0, 0.03),
            ),
        ),
        training=TrainingConfig(
            batch_size=8,
            workers=0,
            device="cpu",
            amp=False,
            epochs=epochs,
            learning_rate=8.0e-4,
            weight_decay=1.0e-4,
        ),
        loss=LossConfig(charbonnier=0.80, ms_ssim=0.15, gradient=0.05),
        smoke_test=True,
        scientific_use=False,
    )
    train_result = run_training(train_cfg)
    checkpoint_path = train_result.best_checkpoint

    # 3. Direct canonical-HDF5 pipeline inference on a noisy synthetic cut (no external converter)
    assert test_cut_da is not None
    noisy_rng = np.random.default_rng(seed + 1)
    noisy_values = synthesize_noisy(
        np.asarray(test_cut_da.values, dtype=np.float64),
        NoiseParameters(
            poisson_peak_counts=120.0,
            background_fraction=0.0,
            stripe_probability=1.0,
            stripe_fraction=0.025,
        ),
        noisy_rng,
    ).astype(np.float32)
    noisy_test_da = test_cut_da.copy(data=noisy_values)
    noisy_test_da.name = "syn_test_noisy"
    noisy_h5_path = h5_dir / "syn_test_noisy.h5"
    write_cut(noisy_test_da, noisy_h5_path)

    pipeline_record = run_pipeline.process_file(
        noisy_h5_path,
        pipeline_out_dir,
        checkpoint_path,
        converter_root=None,
        convert_file=None,
    )
    if pipeline_record.get("status") != "ok":
        raise RuntimeError(f"minimal pipeline inference failed: {pipeline_record.get('error')}")
    run_pipeline.write_index(pipeline_out_dir, [pipeline_record])
    run_pipeline.write_summary(pipeline_out_dir, [pipeline_record])

    # 4. Stage B physical & image dual-layer evaluation on the synthetic test oracle
    mu = np.asarray(test_cut_da.values, dtype=float)
    ev = np.asarray(test_cut_da.coords["eV"].values, dtype=float)
    al = np.asarray(test_cut_da.coords["alpha"].values, dtype=float)
    rng = np.random.default_rng(seed)
    x_ref = rng.poisson(mu).astype(float)

    method_names = ("identity", "gaussian_0.5px", "gaussian_1.0px", "residual_cnn")
    rows: list[dict[str, Any]] = []
    agg: dict[str, dict[float, list[dict[str, Any]]]] = {
        name: {f: [] for f in fractions} for name in method_names
    }

    mask = (al >= stage_b.ALPHA_WINDOW[0]) & (al <= stage_b.ALPHA_WINDOW[1])
    window = np.broadcast_to(mask, x_ref.shape)
    edc_ref = np.mean(x_ref[:, mask], axis=1)
    ref_edge = stage_b.fit_edge(ev, edc_ref)
    ef = ref_edge["ef_eV"] if ref_edge["fit_ok"] else float(ev[np.argmin(np.gradient(edc_ref, ev))])
    above = np.broadcast_to(ev[:, None] > ef, x_ref.shape)
    floor = stage_b.noise_variance_reference(x_ref, above)
    ref_mdc = stage_b.mdc_three(ev, al, x_ref, ef)

    for fi, f in enumerate(fractions):
        for s in range(replicates):
            drawn = stage_b.draw(x_ref, f, fi, s, ref_index=0)
            cands = stage_b.candidates(drawn, f, {"residual_cnn": checkpoint_path}, device="cpu")
            for method_name in method_names:
                can = cands[method_name]
                cand_edge = stage_b.fit_edge(ev, np.mean(can[:, mask], axis=1))
                cand_mdc = stage_b.mdc_three(ev, al, can, ef, reference=x_ref)
                d = stage_b.judge(
                    ref_edge, cand_edge, ref_mdc, cand_mdc, ev, al, x_ref, can, window
                )
                m = stage_b.metrics(can, x_ref, floor["above_ef"], mu)
                dual_pass = bool(
                    d["pass_joint_with_mdc"]
                    and m["nrmse_std"] <= 0.10
                    and m["ssim_gauss"] >= 0.90
                )
                row = {
                    "fraction": f,
                    "rep": s,
                    "method": method_name,
                    "nrmse_std": m["nrmse_std"],
                    "nrmse_oracle": m["nrmse_oracle"],
                    "ssim_gauss": m["ssim_gauss"],
                    "integral_ratio": m["integral_ratio"],
                    "edc_window_ratio": d["edc_window_ratio"],
                    "dEF_meV": d["dEF_meV"],
                    "pass_joint_with_mdc": d["pass_joint_with_mdc"],
                    "pass_dual_layer": dual_pass,
                }
                rows.append(row)
                agg[method_name][f].append(row)

    csv_path = eval_out_dir / "repro_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    method_frontiers: dict[str, Any] = {}
    for method_name, by_f in agg.items():
        gate_curve = []
        dual_curve = []
        for f in fractions:
            items = by_f[f]
            n = len(items)
            g_ok = sum(1 for r in items if r["pass_joint_with_mdc"])
            d_ok = sum(1 for r in items if r["pass_dual_layer"])
            gate_curve.append({"f": f, **stage_b.wilson(g_ok, n)})
            dual_curve.append({"f": f, **stage_b.wilson(d_ok, n)})
        method_frontiers[method_name] = {
            "physics_gate": stage_b.frontiers(gate_curve),
            "dual_layer": stage_b.frontiers(dual_curve),
            "by_fraction_gate": gate_curve,
            "by_fraction_dual": dual_curve,
        }

    showcase = plot_physics_showcase.generate_showcase_from_checkpoint(
        checkpoint_path=checkpoint_path,
        eval_csv_path=csv_path,
        output_dir=output_dir / "figures",
        seed=seed,
    )

    summary = {
        "status": "ok",
        "fixture_type": "pure_analytic_dispersive_arpes_synthetic",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "pipeline_status": pipeline_record["status"],
        "pipeline_compare_png": pipeline_record["preview_png"],
        "stage_b_csv": str(csv_path),
        "showcase_figures": {
            k: v
            for k, v in showcase.items()
            if k.startswith("fig")
        },
        "method_frontiers": method_frontiers,
    }
    summary_path = output_dir / "repro_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "minimal_repro",
        help="Destination directory for synthetic fixture, smoke model, and Stage B report.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Demo training epochs.")
    parser.add_argument("--samples-per-epoch", type=int, default=64, help="Training crops per epoch.")
    parser.add_argument("--replicates", type=int, default=3, help="Poisson replicates per fraction.")
    parser.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[0.10, 0.3333, 0.75],
        help="Exposure count fractions to sweep.",
    )
    args = parser.parse_args(argv)

    summary = run_minimal_reproduction(
        args.output,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        replicates=args.replicates,
        fractions=tuple(args.fractions),
    )
    print(f"Minimal synthetic reproduction succeeded: {args.output / 'repro_summary.json'}")
    print(f"Pipeline QC figure: {summary['pipeline_compare_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
