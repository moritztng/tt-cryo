# Architecture

`tt-cryo` organizes single-particle cryo-EM by workflow stage rather than by one upstream tool.
All stages exchange standard RELION STAR and MRC2014 files, so you can run the full pipeline or
drop individual Tenstorrent-accelerated stages into an existing RELION-5 workflow.

## Package layout

```text
tt_cryo/
├── cli.py          # Unified `tt-cryo` CLI (uniform --json envelope, --dry-run, exit codes)
├── ax.py           # Agent-experience helpers: schema introspection, QC verdicts, preflight checks
├── io/             # Pure-Python/NumPy RELION STAR (`star.py`) and MRC2014 (`mrc.py`) I/O
├── primitives/     # Device management (`device.py`), 2D FFT (`fft2d.py`), kernel cache (`kdir.py`), Metalium kernels (`kernels/`)
├── preprocess/     # Blackhole/CPU MotionCor3 (`motioncorr.py`), CTFFIND5/4 (`ctf.py`), and particle extraction (`extract.py`)
├── pick/           # Commercial-safe ML picking (Topaz), denoising (Topaz-Denoise), and 2D class ranking (ClassRanker)
├── refine/         # RELION-5 Tenstorrent E-step engine (`relion.py`, `resident.py`, `device_server.py`, ...) and Blush 3D U-Net
├── polish/         # Blackhole/CPU Bayesian Polishing (`bayesian.py`) and CTF Refinement (`ctf_refine.py`)
├── live/           # Microscope-side QuietBox 2 streaming orchestrator, HTTP API (`server.py`), and 5-zone web QC dashboard (`dashboard.py`)
└── pipeline/       # STAR-native end-to-end orchestration with atomic stage receipts (`runner.py`)
```

`tt_relion/` remains as a thin backward-compatibility shim re-exporting from `tt_cryo` so
existing scripts and RELION builds continue to work. `integrations/relion/src_acc_tt/tt_bridge.cpp`
imports `tt_cryo.refine.relion` first and falls back to `tt_relion.relion`.

## Data flow

1. **Preprocess (Blackhole + Host CPU)**: `motioncorr` (Blackhole or CPU MotionCor3 patch alignment + dose weighting), `ctf` (CTFFIND5/4), and `extract` via `tt_cryo.preprocess`, reading and writing standard RELION STAR and MRC2014 files.
2. **Pick and curate (Blackhole `ttnn`)**: `denoise` (Topaz-Denoise), `pick` (Topaz ResNet8), and `rank` (ClassRanker) operate on micrographs and 2D class averages.
3. **Classify and refine (Blackhole `src/acc/tt` + `ttnn`)**: `classify2d`, `init-model`, `classify3d`, and `refine` run through the patched RELION-5 C++ bridge into `tt_cryo.refine`, with optional Blush 3D U-Net map regularization (`blush`).
4. **Post-refinement (Blackhole `ttnn` + CPU reference)**: `ctf-refine` (per-particle defocus, beam tilt, Zernike aberrations, anisotropic magnification) and `polish` (spatial-temporal GP trajectory refinement and dose-weighted re-extraction) run through `tt_cryo.polish`.
5. **Microscope-side live streaming (QuietBox 2, 4x Blackhole)**: `tt-cryo live` watches incoming movie directories, schedules preprocessing, denoising, picking, and streaming Class2D/ClassRanker across chips, serves the local dark-room web QC dashboard and JSON API, and exports curated RELION STAR files.

## License boundaries

Every default component is commercial-safe with no per-seat fees:

| Path / Component | License | Boundary |
|---|---|---|
| `tt_cryo/` and `tt_relion/` (core, CLI, `ax.py`, `io/`, `preprocess/`, `pick/`, `polish/`, `live/`, `pipeline/`, `primitives/*.py`, `refine/`, and original kernels under `{pick,preprocess,polish,refine}/kernels/`) | MIT | Standalone Python package (`LICENSE`) |
| `tt_cryo/primitives/kernels/fft2d/` | Apache-2.0 | Tenstorrent Metalium-derived 2D FFT device kernels (`LICENSE`, `NOTICE` in that directory) |
| `integrations/relion/` | GPL-2.0 | RELION-5 fork overlay patches and `src_acc_tt/` bridge (`integrations/relion/LICENSE`) |
| Blush regularization (`tt_cryo/refine/blush.py`) | MIT (port of `3dem/relion-blush`) | Standalone Python package; weights (CC BY 4.0, Zenodo `10072731` and `17938327`) downloaded on demand with SHA-256 verification |
| Topaz, Topaz-Denoise weights | GPL-3.0 | Pinned to commit `021faba2b70834decf3e1c77bd2092b46e751cc5`; downloaded on demand with SHA-256 verification and loaded with `weights_only=True` |
| ClassRanker weights | CC BY 4.0 | Downloaded on demand with SHA-256 verification (Zenodo `14618982`) |
| MotionCor3 (clean-room port) | BSD-3-Clause (upstream reference) | Standalone MIT implementation in `tt_cryo/preprocess/motioncorr.py` |
| CTFFIND5 / CTFFIND4 | Janelia Research Campus Software License 1.2 (HHMI) | Host-CPU subprocess |

Academic-only tools (such as crYOLO or MotionCor2) are never defaults.

## Future extension points

The package boundary is designed to accommodate optional cryo-EM extensions without restructuring:

- `tt_cryo/heterogeneity/`: continuous conformational heterogeneity (CryoDRGN / DynaMight).
- `tt_cryo/model/`: automated atomic model building (ModelAngelo).
- `tt_cryo/tomo/`: cryo-ET and subtomogram averaging (`relion_tomo`).
