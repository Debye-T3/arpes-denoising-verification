"""End-to-end ARPES pipeline prototype.

Flow: raw DA30 file -> canonical HDF5 (external converter) -> residual CNN
denoising -> QC metrics + PNG + report. No writes to source data.

Usage (from the repository root, with the locked uv environment):

    uv run python scripts/run_pipeline.py \
        --input "./data/sample_cut.h5" \
        --output ./outputs/pipeline_smoke \
        --checkpoint ./outputs/experiments/<run>/best.pt

For PXT input, supply its complete same-stem DA30 TXT export before launching.
This path does not decode binary PXT. Add --watch to poll for new paths;
failed paths are not automatically retried in the same invocation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dccnn_arpes.inference import denoise_file
from dccnn_arpes.io import load_cut
from dccnn_arpes.io.xarray_h5 import stable_hdf5_datasets

DEFAULT_CONVERTER_ROOT: Path | None = (
    Path(os.environ["ARPES_CONVERTER_ROOT"])
    if os.environ.get("ARPES_CONVERTER_ROOT", "").strip()
    else None
)
SUPPORTED_SUFFIXES = {".pxt", ".txt", ".zip", ".pxp", ".h5", ".hdf5"}
DA30_TEXT_PROTOCOL = "da30_labelled_txt_v1"


MAP_DIMS = ("beta", "alpha", "eV")
MAP_SLICE_FRACTIONS = (0.25, 0.75)


def zip_region_names(path: Path) -> list[str]:
    """List DA30 ZIP regions from member names only; no intensity block is decoded."""
    names: list[str] = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            base = Path(member).name
            if base.startswith("Spectrum_") and base.endswith(".bin"):
                region = base[len("Spectrum_") : -len(".bin")]
                if region and region not in names:
                    names.append(region)
    return names


def require_zip_region(path: Path, requested: str | None) -> str:
    """Return the region to convert; raise when the request cannot be matched."""
    available = zip_region_names(path)
    if not available:
        raise ValueError(f"{path.name}: no Spectrum_<region>.bin member found")
    if requested:
        for name in available:
            if name.strip().lower() == requested.strip().lower():
                return name
        raise ValueError(
            f"{path.name}: region {requested!r} was not found. "
            f"Available regions: {', '.join(available)}"
        )
    return available[0] if len(available) == 1 else ""


def probe_canonical(path: Path) -> dict[str, Any] | None:
    """Read dims, sizes and axis ends from HDF5 metadata; the data block is not loaded."""
    try:
        with xr.open_dataarray(path, engine="h5netcdf") as probe:
            return {
                "dims": list(probe.dims),
                "shape": [int(size) for size in probe.shape],
                "axis_ends": {
                    dim: [float(probe[dim].values[0]), float(probe[dim].values[-1])]
                    for dim in probe.dims
                    if dim in probe.coords
                },
                "name": None if probe.name is None else str(probe.name),
                "selected_region": probe.attrs.get("selected_region"),
            }
    except Exception:  # noqa: BLE001 - an unreadable file falls back to the legacy 2D loader
        return None


def classify_canonical(probe: dict[str, Any] | None) -> str:
    """Classify a canonical HDF5 as a 3D map, a 2D cut, or unknown."""
    if not probe:
        return "unclassified"
    dims = set(probe["dims"])
    if dims == set(MAP_DIMS):
        return "map_3d"
    if dims == {"eV", "alpha"}:
        return "cut_2d"
    return "unclassified"


def map_qc(ordered) -> dict[str, Any]:
    """Summarize a canonical 3D map ordered as (beta, alpha, eV)."""
    values = np.asarray(ordered.values)
    depth = int(values.shape[0])
    axes: dict[str, Any] = {}
    for dim in MAP_DIMS:
        coord = np.asarray(ordered.coords[dim].values, dtype=np.float64)
        steps = np.diff(coord)
        axes[dim] = {
            "n": int(coord.size),
            "min": float(coord.min()),
            "max": float(coord.max()),
            "step": float(np.median(steps)) if steps.size else None,
            "step_min": float(steps.min()) if steps.size else None,
            "step_max": float(steps.max()) if steps.size else None,
            "monotonic": bool(np.all(steps > 0) or np.all(steps < 0)) if steps.size else False,
        }
    slices: list[dict[str, Any]] = []
    for fraction in MAP_SLICE_FRACTIONS:
        index = round(fraction * (depth - 1)) if depth > 1 else 0
        plane = values[index]
        peak = np.unravel_index(int(np.argmax(plane)), plane.shape)
        slices.append(
            {
                "beta_index": index,
                "beta": float(ordered.coords["beta"].values[index]),
                "max": float(plane.max()),
                "min": float(plane.min()),
                "mean": float(np.mean(plane, dtype=np.float64)),
                "sum": float(np.sum(plane, dtype=np.float64)),
                "alpha_at_peak": float(ordered.coords["alpha"].values[peak[0]]),
                "eV_at_peak": float(ordered.coords["eV"].values[peak[1]]),
            }
        )
    return {
        "shape": [int(size) for size in values.shape],
        "dims": list(MAP_DIMS),
        "axes": axes,
        "intensity": {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(np.mean(values, dtype=np.float64)),
            "std": float(np.std(values, dtype=np.float64)),
            "sum": float(np.sum(values, dtype=np.float64)),
            "negative_count": int(np.count_nonzero(values < 0)),
            "p1": float(np.percentile(values, 1.0)),
            "p50": float(np.percentile(values, 50.0)),
            "p99": float(np.percentile(values, 99.0)),
        },
        "nan_count": int(np.count_nonzero(np.isnan(values))),
        "inf_count": int(np.count_nonzero(np.isinf(values))),
        "beta_slices": slices,
    }


def write_map_figure(ordered, destination: Path, title: str) -> None:
    """Plot two beta slices and the eV-integrated map as the 3D QC image."""
    ordered = ordered.transpose("beta", "alpha", "eV")
    values = np.asarray(ordered.values)
    depth = int(values.shape[0])
    beta = np.asarray(ordered.coords["beta"].values, dtype=float)
    alpha = np.asarray(ordered.coords["alpha"].values, dtype=float)
    eV = np.asarray(ordered.coords["eV"].values, dtype=float)
    indices = [
        round(fraction * (depth - 1)) if depth > 1 else 0
        for fraction in MAP_SLICE_FRACTIONS
    ]
    stacked = np.concatenate([values[index].ravel() for index in indices]).astype(np.float32)
    vmin, vmax = np.percentile(stacked, [1.0, 99.0])
    extent = [float(alpha.min()), float(alpha.max()), float(eV.min()), float(eV.max())]
    figure, panels = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    for panel, index in zip(panels[:2], indices):
        image = panel.imshow(
            values[index].T, origin="lower", aspect="auto", extent=extent,
            cmap="inferno", vmin=vmin, vmax=vmax,
        )
        panel.set_title(f"beta[{index}] = {beta[index]:.3f} deg")
        panel.set_xlabel("alpha (deg)")
        panel.set_ylabel("eV")
        figure.colorbar(image, ax=panel, shrink=0.85)
    integrated = values.sum(axis=2)
    image = panels[2].imshow(
        integrated, origin="lower", aspect="auto",
        extent=[float(alpha.min()), float(alpha.max()), float(beta.min()), float(beta.max())],
        cmap="viridis",
    )
    panels[2].set_title("sum over eV")
    panels[2].set_xlabel("alpha (deg)")
    panels[2].set_ylabel("beta (deg)")
    figure.colorbar(image, ax=panels[2], shrink=0.85)
    figure.suptitle(title)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def record_map_artifact(
    h5_path: Path,
    probe: dict[str, Any] | None,
    record: dict[str, Any],
    report_dir: Path,
    title: str,
    manager_exe: Path | None,
    warnings: list[str],
) -> None:
    """Record a canonical 3D map: QC, figure, index data and a Manager request only."""
    ordered = xr.load_dataarray(h5_path, engine="h5netcdf").transpose(*MAP_DIMS)
    expected_region = (record.get("zip") or {}).get("selected_region")
    stored_region = (probe or {}).get("selected_region")
    if expected_region and stored_region is not None:
        if str(stored_region).strip().lower() != expected_region.strip().lower():
            raise ValueError(
                f"region mismatch: ZIP region {expected_region!r}, "
                f"HDF5 records {stored_region!r}"
            )
    elif expected_region and stored_region is None:
        warnings.append("HDF5 does not record selected_region; region was verified from the ZIP")

    record["dims"] = list(ordered.dims)
    record["coords"] = {
        dim: [float(ordered.coords[dim].values.min()), float(ordered.coords[dim].values.max())]
        for dim in MAP_DIMS
    }
    record["qc"] = map_qc(ordered)
    preview_png = report_dir / "map_qc.png"
    write_map_figure(ordered, preview_png, title)
    record["preview_png"] = str(preview_png)
    record["denoised_h5"] = None
    record["denoise_seconds"] = None
    record["denoise"] = "skipped_3d_map"
    record["imagetool_preview"] = (
        launch_imagetool_preview(manager_exe, h5_path)
        if manager_exe is not None
        else {"status": "not_requested", "h5": str(h5_path)}
    )
    qc = record["qc"]
    if qc["nan_count"] or qc["inf_count"]:
        warnings.append("3D map contains NaN/Inf")
    for dim, axis in qc["axes"].items():
        if not axis["monotonic"]:
            warnings.append(f"axis {dim} is not strictly monotonic")
    if record.get("checkpoint"):
        warnings.append("3D map: checkpoint supplied but the 2D CNN is not applied to maps")


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_converter(converter_root: Path | None):
    if converter_root is None:
        return None
    if not (converter_root / "converter" / "engine.py").exists():
        raise FileNotFoundError(f"converter engine not found under {converter_root}")
    if str(converter_root) not in sys.path:
        sys.path.insert(0, str(converter_root))
    from converter import engine  # type: ignore[import-not-found]

    def deterministic_write(data, destination):
        """Write canonical data with a fixed metadata order and no HDF5 object times."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        stable = data.copy(deep=False)
        stable.attrs = dict(sorted(stable.attrs.items()))
        if isinstance(stable, xr.DataArray):
            for coordinate in stable.coords.values():
                coordinate.attrs = dict(sorted(coordinate.attrs.items()))
        with stable_hdf5_datasets():
            stable.to_netcdf(destination, engine="h5netcdf")

    engine.write_xarray_h5 = deterministic_write
    return engine.convert_file


def discover_inputs(paths: Iterable[Path], recursive: bool) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = raw.expanduser()
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            pattern = "**/*" if recursive else "*"
            found.extend(
                candidate
                for candidate in sorted(path.glob(pattern))
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES
            )
        else:
            raise FileNotFoundError(f"input not found: {path}")
    # Prefer .pxt when a same-stem .txt sidecar exists (the converter reads the
    # sidecar itself), so a directory scan does not process the same cut twice.
    pxt_stems = {(item.parent, item.stem) for item in found if item.suffix.lower() == ".pxt"}
    result: list[Path] = []
    seen: set[Path] = set()
    for item in found:
        if item.suffix.lower() == ".txt" and (item.parent, item.stem) in pxt_stems:
            continue
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def qc_metrics(raw: np.ndarray, denoised: np.ndarray) -> dict[str, Any]:
    if raw.shape != denoised.shape:
        raise ValueError(f"shape mismatch: raw {raw.shape} vs denoised {denoised.shape}")
    residual = raw - denoised
    rmse = float(np.sqrt(np.mean(np.square(residual, dtype=np.float64))))
    raw_std = float(np.nanstd(raw))
    raw_range = float(np.nanmax(raw) - np.nanmin(raw))
    row_noise = np.median(np.abs(np.diff(raw, axis=1)), axis=1) / np.sqrt(2.0)
    row_signal = np.median(np.abs(raw), axis=1)
    snr_rows = row_signal / np.where(row_noise > 0, row_noise, np.nan)
    return {
        "shape": list(raw.shape),
        "raw_min": float(np.nanmin(raw)),
        "raw_max": float(np.nanmax(raw)),
        "raw_mean": float(np.nanmean(raw)),
        "raw_std": raw_std,
        "denoised_min": float(np.nanmin(denoised)),
        "denoised_max": float(np.nanmax(denoised)),
        "denoised_mean": float(np.nanmean(denoised)),
        "residual_rms": rmse,
        "nrmse_by_std": rmse / raw_std if raw_std else None,
        "nrmse_by_range": rmse / raw_range if raw_range else None,
        "integral_ratio": float(np.nansum(denoised) / np.nansum(raw)) if np.nansum(raw) else None,
        "nan_count_raw": int(np.isnan(raw).sum()),
        "nan_count_denoised": int(np.isnan(denoised).sum()),
        "rough_snr_median": float(np.nanmedian(snr_rows)),
    }


def write_figure(raw_cut, denoised_cut, destination: Path, title: str) -> None:
    raw = raw_cut.values
    denoised = denoised_cut.values
    residual = raw - denoised
    combined = np.concatenate([raw.ravel(), denoised.ravel()])
    vmin, vmax = np.nanpercentile(combined, [1.0, 99.0])

    if {"eV", "alpha"}.issubset(raw_cut.dims):
        eV = np.asarray(raw_cut.coords["eV"].values, dtype=float)
        alpha = np.asarray(raw_cut.coords["alpha"].values, dtype=float)
        extent = [float(alpha.min()), float(alpha.max()), float(eV.min()), float(eV.max())]
        xlabel, ylabel = "alpha (deg)", "eV"
    else:
        extent = None
        xlabel, ylabel = "column", "row"

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for axis, data, name in (
        (axes[0], raw, "raw"),
        (axes[1], denoised, "denoised"),
        (axes[2], residual, "residual (raw - denoised)"),
    ):
        image = axis.imshow(
            data,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="inferno",
            vmin=vmin if name != "residual (raw - denoised)" else None,
            vmax=vmax if name != "residual (raw - denoised)" else None,
        )
        axis.set_title(name)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        fig.colorbar(image, ax=axis, shrink=0.85)
    fig.suptitle(title)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def launch_imagetool_preview(manager_exe: Path, h5_path: Path) -> dict[str, Any]:
    """Request a Manager preview; launch is not proof that its loader accepted H5."""
    if not h5_path.is_file():
        return {"status": "launch_failed", "error": f"preview H5 not found: {h5_path}"}
    try:
        process = subprocess.Popen(
            [str(manager_exe), str(h5_path)], cwd=str(manager_exe.parent), close_fds=True
        )
    except OSError as error:
        return {"status": "launch_failed", "error": f"{type(error).__name__}: {error}"}
    return {
        "status": "launched_unconfirmed",
        "manager_exe": str(manager_exe),
        "h5": str(h5_path),
        "pid": process.pid,
        "note": "H5 loader acceptance and displayed window require operator confirmation.",
    }


def _allocate_artifact_stem(base_stem: str, run_dir: Path) -> str:
    """Return an unused stem across canonical H5, denoised H5, and reports/."""
    for idx in range(10000):
        cand = base_stem if idx == 0 else f"{base_stem}_{idx}"
        if (
            not (run_dir / "raw_h5" / f"{cand}.h5").exists()
            and not (run_dir / "denoised" / f"{cand}_denoised.h5").exists()
            and not (run_dir / "reports" / cand / "report.json").exists()
        ):
            return cand
    raise RuntimeError(f"exhausted artifact stems for {base_stem}")


def process_file(
    source: Path,
    run_dir: Path,
    checkpoint: Path,
    converter_root: Path,
    convert_file,
    manager_exe: Path | None = None,
    *, watch_pxt: bool = False, zip_region: str | None = None,
    conflict_alert: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    artifact_stem: str | None = None
    report_dir: Path | None = None
    record: dict[str, Any] = {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint is not None else None,
        "started_utc": utc_now(),
        "status": "running",
    }
    if conflict_alert is not None:
        record["conflict_alert"] = conflict_alert
    ingest: dict[str, Any] = {"status": "outside_labelled_txt_scope"}
    record["ingest"] = ingest
    try:
        stage = time.perf_counter()
        suffix = source.suffix.lower()
        expected_receipt = None
        chosen_region: str | None = None
        if suffix == ".zip":
            available = zip_region_names(source)
            chosen_region = require_zip_region(source, zip_region)
            record["zip"] = {
                "source_sha256": record["source_sha256"],
                "regions": available,
                "selected_region": chosen_region or None,
                "mode": "offline_replay_not_live_acquisition",
            }
            record["ingest"] = {
                "status": "zip_region_validated",
                "selected_region": chosen_region or None,
                "regions": available,
            }
            if not chosen_region:
                raise ValueError(
                    f"{source.name}: several regions present; pass --zip-region with one of "
                    f"{', '.join(available)}"
                )
        if suffix in {".h5", ".hdf5"}:
            record["ingest"] = {"status": "canonical_h5_direct"}
        elif watch_pxt:
            if suffix != '.pxt':
                raise ValueError('watch_pxt requires a PXT source')
            # Without igor2 the converter can fall back to a heuristic reader.
            # Do not accept that fallback for scientific data in this branch.
            import igor2.packed  # noqa: F401
            expected_receipt = {'source_reader': 'da30_pxt', 'frame_type': 'igor_wave',
                                'intensity_source_path': str(source),
                                'intensity_source_sha256': record['source_sha256']}
            ingest.update(status='pending_binary_pxt')
        elif suffix in {".txt", ".pxt"}:
            text = source if suffix == ".txt" else source.with_suffix(".txt")
            text_path = str(text.resolve())
            ingest.update(status="pending_labelled_txt", expected_intensity_source_path=text_path)
            if not text.is_file():
                raise ValueError(
                    f"{source.name}: conversion requires a same-stem DA30 TXT export; "
                    "binary PXT not used"
                )
            digest = record["source_sha256"] if suffix == ".txt" else sha256_file(text)
            ingest["expected_intensity_source_sha256"] = digest
            expected_receipt = {
                "source_reader": "da30_txt" if suffix == ".txt" else "txt_sidecar",
                "source_reader_protocol": DA30_TEXT_PROTOCOL,
                "intensity_source_path": text_path,
                "intensity_source_sha256": digest,
            }
        allocated_stem = _allocate_artifact_stem(source.stem, run_dir)
        target_raw_dir = (run_dir / "raw_h5").resolve()
        staged_raw_dir: Path | None = None
        if suffix in {".h5", ".hdf5"}:
            target_raw_dir.mkdir(parents=True, exist_ok=True)
            dest = target_raw_dir / f"{allocated_stem}.h5"
            shutil.copy2(source, dest)
            converted = {"success": True, "output_path": str(dest), "message": "canonical_h5_direct"}
        elif convert_file is None:
            raise FileNotFoundError(
                "External DA30 converter is not configured; pass --converter-root "
                "or set ARPES_CONVERTER_ROOT (or provide canonical .h5 inputs)."
            )
        elif watch_pxt:
            # Isolate the exact bytes so an early or racing TXT cannot win inside convert,
            # and stage raw output so same-name conflicts never overwrite an earlier H5.
            with tempfile.TemporaryDirectory(prefix='da30_watch_') as tmp:
                tmp_path = Path(tmp)
                isolated = tmp_path / source.name
                staged_raw_dir = (tmp_path / "raw_stage").resolve()
                staged_raw_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, isolated)
                if sha256_file(isolated) != record['source_sha256']:
                    raise ValueError('PXT changed during snapshot')
                converted = convert_file(isolated, staged_raw_dir, {
                    'sample_name': source.parent.name, 'source_path': str(source),
                    'intensity_source_path': str(source), 'intensity_source_sha256': record['source_sha256'],
                }, preview_enabled=False)
                if converted.get("success") and converted.get("output_path"):
                    produced = Path(converted["output_path"])
                    if produced.is_file() and produced.parent.resolve() == staged_raw_dir:
                        target_raw_dir.mkdir(parents=True, exist_ok=True)
                        dest = target_raw_dir / f"{allocated_stem}{produced.suffix}"
                        shutil.move(str(produced), str(dest))
                        converted = {**converted, "output_path": str(dest)}
        else:
            converted = convert_file(
                source, run_dir / 'raw_h5', {'sample_name': source.parent.name},
                preview_enabled=False, pxt_require_txt=True,
                **({'zip_region': chosen_region} if chosen_region else {}),
            )
        record["conversion"] = converted
        if not converted.get("success") or not converted.get("output_path"):
            raise RuntimeError(f"conversion failed: {converted.get('message')}")
        h5_path = Path(converted["output_path"])
        if h5_path.parent.resolve() == target_raw_dir:
            artifact_stem = h5_path.stem
        else:
            artifact_stem = allocated_stem
        report_dir = run_dir / "reports" / artifact_stem
        if (report_dir / "report.json").exists():
            raise FileExistsError(f"report already exists for artifact stem {artifact_stem}: {report_dir / 'report.json'}")
        report_dir.mkdir(parents=True, exist_ok=True)
        probe = probe_canonical(h5_path)
        artifact_kind = classify_canonical(probe)
        record["canonical_probe"] = probe
        record["artifact_kind"] = "map_3d" if artifact_kind == "map_3d" else "cut_2d"
        record["artifact_stem"] = artifact_stem
        record["report_json"] = str(report_dir / "report.json")
        warnings: list[str] = []
        if conflict_alert is not None:
            warnings.append(
                f"same-name content conflict isolated to {artifact_stem}: {conflict_alert.get('conflict_file')}"
            )

        if artifact_kind == "map_3d":
            record["convert_seconds"] = time.perf_counter() - stage
            record["canonical_h5"] = str(h5_path)
            record_map_artifact(
                h5_path, probe, record, report_dir, source.name, manager_exe, warnings
            )
        else:
            if checkpoint is None:
                raise ValueError(
                    "a 2D cut requires --checkpoint for CNN denoising; none was supplied"
                )
            raw_cut = load_cut(h5_path)
            if expected_receipt is not None:
                mismatches = [
                    key for key, value in expected_receipt.items() if raw_cut.attrs.get(key) != value
                ]
                if mismatches:
                    kind = 'PXT' if watch_pxt else 'TXT'
                    raise ValueError(f"DA30 {kind} provenance mismatch: {', '.join(mismatches)}")
                record["ingest"] = {
                    "status": "accepted_binary_pxt" if watch_pxt else "accepted_labelled_txt",
                    **expected_receipt,
                }

            record["convert_seconds"] = time.perf_counter() - stage
            record["canonical_h5"] = str(h5_path)
            stage = time.perf_counter()
            denoised_path = denoise_file(h5_path, checkpoint, run_dir / "denoised")
            record["denoise_seconds"] = time.perf_counter() - stage
            record["denoising_finished_utc"] = utc_now()
            record["denoised_h5"] = str(denoised_path)

            denoised_cut = load_cut(denoised_path)
            record["dims"] = list(raw_cut.dims)
            record["coords"] = {
                name: [
                    float(raw_cut.coords[name].values.min()),
                    float(raw_cut.coords[name].values.max()),
                ]
                for name in raw_cut.coords
            }
            record["qc"] = qc_metrics(np.asarray(raw_cut.values), np.asarray(denoised_cut.values))
            compare_png = report_dir / "compare.png"
            write_figure(raw_cut, denoised_cut, compare_png, source.name)
            record["preview_png"] = str(compare_png)
            record["imagetool_preview"] = (
                launch_imagetool_preview(manager_exe, denoised_path)
                if manager_exe is not None
                else {"status": "not_requested", "h5": str(denoised_path)}
            )
            if record["qc"]["nan_count_raw"] or record["qc"]["nan_count_denoised"]:
                warnings.append("input or output contains NaN")
            if (
                record["qc"]["integral_ratio"] is not None
                and not 0.85 <= record["qc"]["integral_ratio"] <= 1.15
            ):
                warnings.append(
                    f"integral ratio outside 0.85-1.15: {record['qc']['integral_ratio']:.3f}"
                )

        if record["imagetool_preview"]["status"] == "launch_failed":
            warnings.append("ImageTool Manager launch failed; see imagetool_preview.error")
        record["total_seconds"] = time.perf_counter() - started
        record["status"] = "ok"
        record["finished_utc"] = utc_now()
        record["warnings"] = warnings
    except Exception as error:  # noqa: BLE001 - report every failure, keep batch running
        if record["ingest"]["status"] == "pending_labelled_txt":
            record["ingest"]["status"] = "rejected_labelled_txt"
        if report_dir is None:
            artifact_stem = _allocate_artifact_stem(source.stem, run_dir)
            report_dir = run_dir / "reports" / artifact_stem
            report_dir.mkdir(parents=True, exist_ok=True)
        record["artifact_stem"] = artifact_stem
        record["report_json"] = str(report_dir / "report.json")
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
        record["total_seconds"] = time.perf_counter() - started
        record["finished_utc"] = utc_now()
        (run_dir / "failures").mkdir(parents=True, exist_ok=True)
        (run_dir / "failures" / f"{artifact_stem}.txt").write_text(record["traceback"], encoding="utf-8")

    (report_dir / "report.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown(record, report_dir / "report.md")
    return record


def write_markdown(record: dict[str, Any], destination: Path) -> None:
    lines = [
        f"# {Path(record['source']).name}",
        "",
        f"- status: **{record['status']}**",
        f"- artifact: {record.get('artifact_kind', 'cut_2d')}",
        f"- source: {record['source']}",
        f"- source sha256: {record['source_sha256']}",
        f"- checkpoint: {record.get('checkpoint')}",
        f"- checkpoint sha256: {record.get('checkpoint_sha256')}",
        f"- started: {record['started_utc']}",
        f"- finished: {record.get('finished_utc')}",
        "",
    ]
    zip_info = record.get("zip") or {}
    if zip_info:
        lines += [
            f"- ZIP regions: {', '.join(zip_info.get('regions') or [])}",
            f"- selected region: {zip_info.get('selected_region')}",
            f"- replay mode: {zip_info.get('mode')}",
            "",
        ]
    ingest = record.get("ingest", {})
    if ingest:
        lines.append(f"- input verification: `{ingest['status']}`")
        for key in (
            "source_reader", "source_reader_protocol", "intensity_source_path",
            "intensity_source_sha256", "expected_intensity_source_path",
            "expected_intensity_source_sha256",
        ):
            if key in ingest:
                lines.append(f"- {key}: `{ingest[key]}`")
        lines.append("")
    if record["status"] == "ok":
        def fmt_number(value: Any, spec: str = ".3f") -> str:
            return format(value, spec) if isinstance(value, (int, float)) else "n/a"

        lines += [
            "## Timings",
            "",
            f"- convert: {fmt_number(record.get('convert_seconds'))} s",
            f"- denoise: {fmt_number(record.get('denoise_seconds'))}",
            f"- total: {fmt_number(record.get('total_seconds'))} s",
            "",
        ]
        if record.get("artifact_kind") == "map_3d":
            qc = record.get("qc", {})
            lines += [
                "## 3D map QC",
                "",
                "| axis | n | min | max | step (median) | monotonic |",
                "|---|---|---|---|---|---|",
            ]
            for dim, axis in qc.get("axes", {}).items():
                lines.append(
                    f"| {dim} | {axis['n']} | {axis['min']:.6f} | {axis['max']:.6f} | "
                    f"{axis['step'] if axis['step'] is None else format(axis['step'], '.6f')} | "
                    f"{axis['monotonic']} |"
                )
            intensity = qc.get("intensity", {})
            lines += ["", "| intensity | value |", "|---|---|"]
            for key in ("min", "max", "mean", "std", "sum", "negative_count"):
                lines.append(f"| {key} | {intensity.get(key)} |")
            lines.append(f"| nan_count | {qc.get('nan_count')} |")
            lines.append(f"| inf_count | {qc.get('inf_count')} |")
            lines += [
                "",
                "| beta slice | beta (deg) | max | min | mean | sum | peak alpha | peak eV |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for item in qc.get("beta_slices", []):
                lines.append(
                    f"| {item['beta_index']} | {item['beta']:.4f} | {item['max']} | {item['min']} | "
                    f"{item['mean']:.6f} | {item['sum']:.3f} | "
                    f"{item['alpha_at_peak']:.4f} | {item['eV_at_peak']:.6f} |"
                )
            lines += ["", f"![3D map QC]({Path(record['preview_png']).name})", ""]
            lines += [
                "- denoising: skipped (3D map; the 2D CNN is not applied)",
                (f"- ImageTool Manager: {record['imagetool_preview'].get('status')}; "
                "launch only, view must be confirmed by operator."),
                f"- canonical H5 for manual preview: {record.get('canonical_h5')}",
                "",
            ]
        else:
            lines += ["## QC", "", "| metric | value |", "|---|---|"]
            for key, value in record.get("qc", {}).items():
                lines.append(f"| {key} | {value} |")
            lines += ["", "![comparison](compare.png)", ""]
            preview = record.get("imagetool_preview", {})
            lines += [
                (f"- ImageTool Manager: {preview.get('status', 'not_requested')}; "
                "launch only, H5 loader/view must be confirmed by operator."),
                f"- denoised H5 for manual preview: {record.get('denoised_h5')}",
                "",
            ]
        if record.get("warnings"):
            lines += ["## Warnings", ""] + [f"- {item}" for item in record["warnings"]] + [""]
    else:
        lines += ["## Error", "", "```", record.get("traceback", record.get("error", "")), "```", ""]
    destination.write_text("\n".join(lines), encoding="utf-8")


def write_summary(run_dir: Path, records: list[dict[str, Any]]) -> None:
    import statistics

    ok = [record for record in records if record["status"] == "ok"]
    failed = [record for record in records if record["status"] != "ok"]

    def mean(field: str, subset: list[dict[str, Any]]) -> float | None:
        values = [record[field] for record in subset if isinstance(record.get(field), (int, float))]
        return float(statistics.mean(values)) if values else None

    def median(field: str, subset: list[dict[str, Any]]) -> float | None:
        values = [record[field] for record in subset if isinstance(record.get(field), (int, float))]
        return float(statistics.median(values)) if values else None

    per_material: dict[str, Any] = {}
    for record in records:
        material = Path(record["source"]).parent.name
        bucket = per_material.setdefault(
            material, {"n": 0, "n_ok": 0, "nrmse_by_std": [], "total_seconds": []}
        )
        bucket["n"] += 1
        if record["status"] == "ok":
            bucket["n_ok"] += 1
            value = record["qc"].get("nrmse_by_std")
            if value is not None:
                bucket["nrmse_by_std"].append(value)
            bucket["total_seconds"].append(record["total_seconds"])
    for bucket in per_material.values():
        nrmse = [value for value in bucket.pop("nrmse_by_std") if value is not None]
        times = bucket.pop("total_seconds")
        bucket["mean_nrmse_by_std"] = float(statistics.mean(nrmse)) if nrmse else None
        bucket["mean_total_seconds"] = float(statistics.mean(times)) if times else None

    summary = {
        "n_total": len(records),
        "n_ok": len(ok),
        "n_failed": len(failed),
        "failure_rate": len(failed) / len(records) if records else None,
        "n_map_3d": sum(1 for record in ok if record.get("artifact_kind") == "map_3d"),
        "n_cut_2d": sum(1 for record in ok if record.get("artifact_kind") != "map_3d"),
        "mean_total_seconds": mean("total_seconds", ok),
        "median_total_seconds": median("total_seconds", ok),
        "mean_convert_seconds": mean("convert_seconds", ok),
        "mean_denoise_seconds": mean("denoise_seconds", ok),
        "n_warnings": sum(1 for record in ok if record.get("warnings")),
        "n_preview_launched_unconfirmed": sum(
            record.get("imagetool_preview", {}).get("status") == "launched_unconfirmed" for record in ok
        ),
        "n_preview_launch_failed": sum(
            record.get("imagetool_preview", {}).get("status") == "launch_failed" for record in ok
        ),
        "per_material": per_material,
        "failed_sources": [record["source"] for record in failed],
    }
    nrmse = [record["qc"]["nrmse_by_std"] for record in ok if record["qc"].get("nrmse_by_std")]
    ratios = [record["qc"]["integral_ratio"] for record in ok if record["qc"].get("integral_ratio")]
    summary["mean_nrmse_by_std"] = float(statistics.mean(nrmse)) if nrmse else None
    summary["mean_integral_ratio"] = float(statistics.mean(ratios)) if ratios else None
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    def fmt(value: float | None, spec: str = ".2f") -> str:
        return format(value, spec) if isinstance(value, (int, float)) else "n/a"

    lines = [
        "# End-to-end run summary",
        "",
        f"- files: {summary['n_total']} (ok {summary['n_ok']}, failed {summary['n_failed']})",
        f"- mean total: {fmt(summary['mean_total_seconds'])} s, median: {fmt(summary['median_total_seconds'])} s",
        f"- mean convert: {fmt(summary['mean_convert_seconds'])} s, mean denoise: {fmt(summary['mean_denoise_seconds'])} s",
        f"- mean NRMSE/std: {fmt(summary['mean_nrmse_by_std'], '.4f')}",
        f"- mean integral ratio: {fmt(summary['mean_integral_ratio'], '.4f')}",
        f"- files with warnings: {summary['n_warnings']}",
        (f"- ImageTool Manager launch requests: {summary['n_preview_launched_unconfirmed']} "
        f"(unconfirmed), failures: {summary['n_preview_launch_failed']}"),
        "",
        "## Per material",
        "",
        "| material | n | ok | mean NRMSE/std | mean total (s) |",
        "|---|---|---|---|---|",
    ]
    for material, bucket in sorted(per_material.items()):
        lines.append(
            f"| {material} | {bucket['n']} | {bucket['n_ok']} | "
            f"{bucket['mean_nrmse_by_std'] if bucket['mean_nrmse_by_std'] is not None else float('nan'):.4f} | "
            f"{bucket['mean_total_seconds'] if bucket['mean_total_seconds'] is not None else float('nan'):.2f} |"
        )
    if failed:
        lines += ["", "## Failures", ""] + [f"- `{item}`" for item in summary["failed_sources"]]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_index(run_dir: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "source",
        "status",
        "artifact_kind",
        "zip_region",
        "canonical_h5",
        "denoised_h5",
        "preview_png",
        "imagetool_preview_status",
        "convert_seconds",
        "denoise_seconds",
        "total_seconds",
        "nrmse_by_std",
        "integral_ratio",
        "error",
    ]
    with (run_dir / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            qc = record.get("qc", {})
            writer.writerow(
                {
                    "source": record.get("source"),
                    "status": record.get("status"),
                    "artifact_kind": record.get("artifact_kind"),
                    "zip_region": (record.get("zip") or {}).get("selected_region"),
                    "canonical_h5": record.get("canonical_h5"),
                    "denoised_h5": record.get("denoised_h5"),
                    "preview_png": record.get("preview_png"),
                    "imagetool_preview_status": record.get("imagetool_preview", {}).get("status"),
                    "convert_seconds": record.get("convert_seconds"),
                    "denoise_seconds": record.get("denoise_seconds"),
                    "total_seconds": record.get("total_seconds"),
                    "nrmse_by_std": qc.get("nrmse_by_std"),
                    "integral_ratio": qc.get("integral_ratio"),
                    "error": record.get("error"),
                }
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end raw ARPES -> denoised report pipeline.")
    parser.add_argument("--input", nargs="+", required=True, help="Files or directories to process.")
    parser.add_argument("--output", required=True, help="Run directory for all artifacts.")
    parser.add_argument(
        "--checkpoint",
        help="Residual denoiser checkpoint (.pt); required for 2D cuts, unused for 3D maps.",
    )
    parser.add_argument(
        "--zip-region",
        help="DA30 ZIP region name; required when one ZIP holds several regions.",
    )
    parser.add_argument(
        "--manager-exe", type=Path,
        help="Opt-in ImageTool Manager executable; launch the denoised H5 per successful file. "
             "The loader dialog/display are not auto-confirmed; omit for batch-only runs.",
    )
    parser.add_argument(
        "--converter-root",
        default=str(DEFAULT_CONVERTER_ROOT) if DEFAULT_CONVERTER_ROOT is not None else None,
        help="Optional path to an external converter project (contains converter/engine.py).",
    )
    parser.add_argument("--limit", type=int, default=0, help="Process at most N new files this run.")
    parser.add_argument("--watch", action="store_true", help="Keep polling the input for new files.")
    parser.add_argument("--interval", type=float, default=10.0, help="Watcher poll interval in seconds.")
    parser.add_argument("--recursive", action="store_true", default=True)
    args = parser.parse_args(argv)

    run_dir = Path(args.output).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    if checkpoint is not None and not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    manager_exe = args.manager_exe.expanduser().resolve() if args.manager_exe else None
    if manager_exe is not None and (not manager_exe.is_file() or manager_exe.suffix.lower() != ".exe"):
        raise ValueError(f"--manager-exe must name an existing .exe: {manager_exe}")
    converter_root = (
        Path(args.converter_root).expanduser().resolve() if args.converter_root else None
    )
    convert_file = import_converter(converter_root)

    config = {
        "created_utc": utc_now(),
        "argv": sys.argv[1:],
        "cwd": str(Path.cwd()),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "checkpoint_sha256": sha256_file(checkpoint) if checkpoint is not None else None,
        "zip_region": args.zip_region,
        "converter_root": str(converter_root),
        "da30_text_protocol": DA30_TEXT_PROTOCOL,
        **({'watch_cut_protocol': 'pxt_only_igor_wave_v1'} if args.watch else {}),
        "manager_exe": str(manager_exe) if manager_exe else None,
        "manager_launch_only": True,
        "python": sys.version,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    try:
        import torch

        config["torch"] = torch.__version__
        config["torch_cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            config["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 - provenance best effort
        config["torch"] = None
    (run_dir / "run.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    records: list[dict[str, Any]] = []
    processed: set[str] = set()
    processed_watch: set[tuple[str, int, int]] = set()
    ledger_path = run_dir / "watch_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if args.watch and ledger_path.exists() else {"schema": 1, "entries": []}
    if not isinstance(ledger, dict) or not isinstance(ledger.get("entries"), list):
        raise ValueError("invalid watch ledger")
    if args.watch and ledger["entries"]:
        for entry in ledger["entries"]:
            rep_p = Path(entry["report"]) if entry.get("report") else None
            if rep_p is not None and rep_p.is_file():
                records.append(json.loads(rep_p.read_text(encoding="utf-8")))
            else:
                records.append(
                    {
                        "source": entry.get("source"),
                        "status": entry.get("status", "ok"),
                        "artifact_kind": "cut_2d",
                        "canonical_h5": entry.get("canonical_h5"),
                        "denoised_h5": entry.get("denoised_h5"),
                    }
                )
        write_index(run_dir, records)

    def save_ledger() -> None:
        pending = ledger_path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
        pending.replace(ledger_path)

    def conflict(source: Path, old: dict[str, Any], digest: str) -> dict[str, Any]:
        folder = run_dir / "conflicts"
        folder.mkdir(exist_ok=True)
        seq = sum(1 for item in folder.glob(f"{source.stem}_conflict_*.json")) + 1
        report = {
            "timestamp_utc": utc_now(),
            "stem": source.stem,
            "original_path": old.get("source"),
            "original_sha256": old.get("sha256"),
            "original_artifact_stem": old.get("artifact_stem"),
            "original_canonical_h5": old.get("canonical_h5"),
            "original_report": old.get("report"),
            "incoming_path": str(source),
            "incoming_sha256": digest,
            "action": "isolated_to_suffixed_artifact_preserving_original",
        }
        name = f"{source.stem}_conflict_{seq}_{digest[:12]}.json"
        conflict_path = folder / name
        conflict_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[WARNING][CONFLICT] {source.name} sha256={digest[:12]} differs from prior "
            f"{old.get('artifact_stem')} ({str(old.get('sha256', ''))[:12]}); logged {conflict_path}",
            flush=True,
        )
        return {**report, "conflict_file": str(conflict_path)}

    pxt_signatures: dict[Path, tuple[int, int]] = {}

    def watch_ready(path: Path) -> bool:
        if path.suffix.lower() == '.txt':
            return False  # A cut is keyed by its PXT, even when TXT arrives first.
        if path.suffix.lower() != '.pxt':
            return True
        try:
            st = path.stat()
        except FileNotFoundError:
            return False
        signature = (st.st_size, st.st_mtime_ns)
        previous = pxt_signatures.get(path)
        pxt_signatures[path] = signature
        return st.st_size > 0 and previous == signature

    def scan_once() -> int:
        inputs = discover_inputs([Path(item) for item in args.input], args.recursive)
        if args.watch:
            fresh: list[Path] = []
            for item in inputs:
                try:
                    st = item.stat()
                except FileNotFoundError:
                    continue
                if (str(item.resolve()), st.st_size, st.st_mtime_ns) in processed_watch:
                    continue
                if watch_ready(item):
                    fresh.append(item)
        else:
            fresh = [item for item in inputs if str(item.resolve()) not in processed]
        if args.limit:
            fresh = fresh[: max(0, args.limit - len(records))]
        for source in fresh:
            source = source.resolve()
            conflict_alert: dict[str, Any] | None = None
            watch_sig: tuple[str, int, int] | None = None
            if args.watch:
                st = source.stat()
                watch_sig = (str(source), st.st_size, st.st_mtime_ns)
                digest = sha256_file(source)
                matching = [
                    entry for entry in ledger["entries"]
                    if Path(entry.get("source", "")).name == source.name
                    and entry.get("sha256") == digest
                    and entry.get("status") == "ok"
                ]
                if matching:
                    processed_watch.add(watch_sig)
                    continue
                prior = next(
                    (
                        entry for entry in ledger["entries"]
                        if entry.get("stem") == source.stem and entry.get("status") == "ok"
                    ),
                    None,
                )
                if prior is not None and prior.get("sha256") != digest:
                    conflict_alert = conflict(source, prior, digest)
            record = process_file(
                source, run_dir, checkpoint, converter_root, convert_file, manager_exe=manager_exe,
                watch_pxt=args.watch and source.suffix.lower() == '.pxt',
                zip_region=args.zip_region,
                conflict_alert=conflict_alert,
            )
            records.append(record)
            processed.add(str(source))
            if watch_sig is not None:
                processed_watch.add(watch_sig)
            if args.watch and record["status"] == "ok":
                stat = source.stat()
                ledger["entries"].append({
                    "source": str(source),
                    "stem": source.stem,
                    "artifact_stem": record.get("artifact_stem"),
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "sha256": record["source_sha256"],
                    "status": "ok",
                    "canonical_h5": record.get("canonical_h5"),
                    "denoised_h5": record.get("denoised_h5"),
                    "report": record.get("report_json"),
                    **({"conflict_file": conflict_alert["conflict_file"]} if conflict_alert else {}),
                })
                save_ledger()
            write_index(run_dir, records)
            print(
                f"[{record['status']}] {source.name} -> {record.get('denoised_h5', record.get('error', ''))}",
                flush=True,
            )
        return len(fresh)

    try:
        scan_once()
        while args.watch:
            time.sleep(args.interval)
            scan_once()
    except KeyboardInterrupt:
        print("interrupted by user", flush=True)
    if records:
        write_summary(run_dir, records)
        print(f"summary: {run_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
