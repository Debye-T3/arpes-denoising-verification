# ARPES Canonical Delivery, Denoising & Physical-Fidelity Verification

Repository: <https://github.com/Debye-T3/arpes-denoising-verification>

Reproducible workstation pipeline, leakage-safe dataset/training tooling, and
dual-layer physical-fidelity + image-quality evaluation harness for 2D ARPES cuts.
The canonical interchange format is an `xarray` / HDF5 `DataArray` with dimensions
`("eV", "alpha")`.

## Provenance and Scope

- **Upstream heritage & license:** This codebase extends the open-source DCCNN
  ARPES codebase while retaining its upstream [MIT License](LICENSE)
  (`Copyright (c) 2025 Hyperhaven`).
- **Methodological credit:** [Kim et al., *Review of Scientific Instruments* **92**, 073901 (2021)](https://doi.org/10.1063/5.0054920)
  served as methodological inspiration. This repository is an independent
  implementation and verification harness, not an official release from that study.
- **Explicit non-redistributable exclusions:**
  - **No raw or derived experimental spectra** (`.pxt`, `.pxp`, `.ibw`, `.h5`)
    are included.
  - **No trained model weights** (`.pt`, `.pth`, `.ckpt`) are included; see
    [checksums/MANIFEST.sha256.template](checksums/MANIFEST.sha256.template)
    for recording verified artifact SHA-256 digests prior to publication.
  - **No third-party raw DA30 converter or GUI viewer binaries** (e.g.,
    external `convert` demo or `ImageTool Manager`) are bundled. Those remain
    strictly optional external interfaces via `--converter-root` /
    `ARPES_CONVERTER_ROOT` and `--manager-exe`.

## Quick Start (Clean Environment & One-Click Synthetic Reproduction)

1. Install the locked Python 3.12 environment with `uv`:

   ```bash
   uv sync --extra dev
   ```

   *(Note: `pyproject.toml` resolves standard PyTorch wheels for cross-platform
   CPU/GPU portability. On CUDA workstations requiring a specific CUDA index,
   configure `--index-url` for your local PyTorch build.)*

2. Run the automated test suite and release sanitization audit:

   ```bash
   uv run ruff check src tests scripts
   uv run pytest -q
   uv run python scripts/audit_release.py --mode public
   ```

3. Run the **pure-synthetic, zero-real-data** end-to-end reproduction demo
   (generates analytical Fermi-Dirac × Lorentzian 2D ARPES cuts, performs CPU
   smoke training, runs canonical HDF5 pipeline inference, and executes Stage B
   physical-edge / MDC / image-fidelity evaluation):

   ```bash
   uv run python scripts/reproduce_minimal.py --output ./outputs/minimal_repro
   ```

   This generates synthetic HDF5 cuts, trains a lightweight CPU model, runs the
   canonical HDF5 inference pipeline, evaluates Stage B physical/image metrics,
   and renders four physics showcase figures (`fig1_arpes_2d_comparison.png`,
   `fig2_edc_fermi_edge.png`, `fig3_mdc_dispersion.png`, and
   `fig4_usability_and_tradeoff.png`) via `scripts/plot_physics_showcase.py`.

## Repository Layout

- `src/dccnn_arpes/` — Core installable package:
  - `io/` — Canonical `("eV", "alpha")` HDF5 I/O and read-only legacy adapter.
  - `data/` — Manifest discovery, physical-setting pairing, leakage-audited
    group splitting, noise synthesis, and reversible intensity transforms.
  - `models/`, `training/`, `inference/` — `ResidualDenoiser2D`, `LegacyCCNN`,
    tiled inference, and provenance-verified training loop.
  - `evaluation/` — Quantitative metrics, baselines, real-pair count-rate
    normalization, acceptance report generator, and `stage_b.py` (Fermi-edge
    10–90% CDF width, reference-locked multi-offset MDC Lorentzian fitting,
    normalized 2D Laplacian noise-floor estimation, Wilson CIs, and usability
    frontiers).
  - `safety.py` — Output boundary guard configurable via `ARPES_READ_ONLY_ROOTS`.
- `configs/` — Pre-registered [Stage B criteria](configs/criteria_stage_b.json),
  portable training YAML templates, and metadata alias definitions.
- `scripts/` — CLI workflows:
  - `reproduce_minimal.py` — Self-contained pure-synthetic end-to-end demo.
  - `run_pipeline.py` — Stage 1+2 workstation pipeline (supports canonical `.h5`
    directly or optional `--converter-root`, `--watch` ledger, conflict
    isolation, and 3D map QC).
  - `recompute_self_consistency_gate.py` — Post-hoc confusion matrix & integral
    threshold sensitivity aggregator over Stage B sweep CSVs.
  - `validate_fidelity.py`, `compare_fidelity.py`,
    `evaluate_curated_pair_edges.py`, `evaluate_real_pairs.py`,
    `benchmark_archived_smoothers.py`, `benchmark_curated_pair_smoothers.py`.
  - `export_anonymous_snapshot.py` & `audit_release.py` — Double-blind review
    exporter and automated leakage scanner.
- `tests/` — Unit, integration, pipeline, Stage B evaluator (`T1`–`T4`), and
  release-audit tests.

## Double-Blind Anonymous Review Snapshot

To generate a clean, audited double-blind review snapshot (stripping facility/beamline
names such as NSRL BL13U and upstream repository URLs):

```bash
uv run python scripts/export_anonymous_snapshot.py --output ../arpes-denoising-anonymous --redact-license-holder
```

Before final public release, omit `--redact-license-holder` so the upstream
MIT attribution in [LICENSE](LICENSE) remains intact, and populate
`checksums/MANIFEST.sha256` with the verified checkpoint hashes.
