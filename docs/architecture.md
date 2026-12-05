# Architecture

`tt-microscopy` organizes single-particle cryo-EM by workflow stage rather than by one upstream tool.
All stages exchange standard RELION STAR and MRC2014 files, so you can run the full pipeline or
drop individual Blackhole-accelerated stages into an existing RELION-5 workflow.

## Package layout

```text
tt_microscopy/
├── cli.py          # Unified `tt-microscopy` CLI (uniform --json envelope, --dry-run, exit codes)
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

`tt_relion/` remains as a thin backward-compatibility shim re-exporting from `tt_microscopy` so
existing scripts and RELION builds continue to work. `integrations/relion/src_acc_tt/tt_bridge.cpp`
imports `tt_microscopy.refine.relion` first and falls back to `tt_relion.relion`.

## Data flow

1. **Preprocess (Blackhole + Host CPU)**: `motioncorr` (Blackhole or CPU MotionCor3 patch alignment + dose weighting), `ctf` (CTFFIND5/4), and `extract` via `tt_microscopy.preprocess`, reading and writing standard RELION STAR and MRC2014 files.
2. **Pick and curate (Blackhole `ttnn`)**: `denoise` (Topaz-Denoise), `pick` (Topaz ResNet8), and `rank` (ClassRanker) operate on micrographs and 2D class averages.
3. **Classify and refine (Blackhole `src/acc/tt` + `ttnn`)**: `classify2d`, `init-model`, `classify3d`, and `refine` run through the patched RELION-5 C++ bridge into `tt_microscopy.refine`, with optional Blush 3D U-Net map regularization (`blush`).
4. **Post-refinement (Blackhole `ttnn` + CPU reference)**: `ctf-refine` (per-particle defocus, beam tilt, Zernike aberrations, anisotropic magnification) and `polish` (spatial-temporal GP trajectory refinement and dose-weighted re-extraction) run through `tt_microscopy.polish`.
5. **Microscope-side live streaming (QuietBox 2, 4x Blackhole)**: `tt-microscopy live` watches incoming movie directories, schedules preprocessing, denoising, picking, and streaming Class2D/ClassRanker across chips, serves the local dark-room web QC dashboard and JSON API, and exports curated RELION STAR files.

## License boundaries

Every default component is commercial-safe with no per-seat fees:

| Path / Component | License | Boundary |
|---|---|---|
| `tt_microscopy/` (core, CLI, `ax.py`, `io/`, `preprocess/`, `polish/`, `live/`, `pipeline/`, `primitives/*.py`, `refine/*.py`) | MIT | Standalone Python package |
| `tt_microscopy/primitives/kernels/` | Apache-2.0 | Tenstorrent Metalium device kernels |
| `integrations/relion/` | GPL-2.0 | RELION-5 fork overlay patches and `src_acc_tt/` bridge |
| Topaz, Topaz-Denoise, ClassRanker | GPL-3.0 (upstream weights/tools) | Standalone inference / CLI boundary |
| CTFFIND5 / CTFFIND4 | Open source (Janelia) | Host-CPU subprocess |

Academic-only tools (such as crYOLO or MotionCor2) are never defaults.

## Future extension points

The package boundary is designed to accommodate optional cryo-EM extensions without restructuring:

- `tt_microscopy/heterogeneity/`: continuous conformational heterogeneity (CryoDRGN / DynaMight).
- `tt_microscopy/model/`: automated atomic model building (ModelAngelo).
- `tt_microscopy/tomo/`: cryo-ET and subtomogram averaging (`relion_tomo`).
