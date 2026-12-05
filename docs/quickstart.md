# Quickstart

Set up a zero-NVIDIA cryo-EM workstation (QuietBox 2, 4x Blackhole) or 32-chip Blackhole Galaxy with `tt-microscopy`.

## 1. Install `tt-microscopy`

Requires Python 3.10+ and an installed `ttnn` / `tt-metal` environment on your Blackhole host.

```bash
git clone https://github.com/moritztng/tt-microscopy.git
cd tt-microscopy
pip install -e .
```

## 2. Run preflight diagnostics

`tt-microscopy doctor` inspects sysfs, Python packages, MPI/CMake, and RELION/CTFFIND binaries without opening any Tenstorrent card:

```bash
tt-microscopy doctor
tt-microscopy doctor --json
```

Check that:
- `/dev/tenstorrent/*` cards are detected and AICLK is healthy (1350 MHz burst on Blackhole; anything stuck near 800 MHz during load indicates a firmware or power-arbiter issue).
- CPU governor is set to `performance` on your workstation or Galaxy host.
- `ttnn` and `torch` import cleanly.

## 3. Build patched RELION 5 (optional, required for RELION stages)

`tt-microscopy build-relion` clones `3dem/relion` (`ver5.0`), applies the Tenstorrent patch stack, and builds both `relion_refine` and `relion_refine_mpi`:

```bash
# Preview the exact commands first
tt-microscopy build-relion --preset standard --out ./relion-tt --dry-run

# Build for QuietBox 2 (workstation) or 32-chip Galaxy
tt-microscopy build-relion --preset standard --out ./relion-tt
# For 32-chip Blackhole Galaxy:
tt-microscopy build-relion --preset galaxy --out ./relion-tt
```

Export `RELION_REFINE_MPI=./relion-tt/build/bin/relion_refine_mpi` (or pass `--relion-bin` to any RELION subcommand).

## 4. Run individual stages

### Preprocessing (Blackhole MotionCor3 + Host CPU CTF/Extract)

```bash
# MotionCor3 patch motion correction + dose weighting on Blackhole card 0
tt-microscopy motioncorr --i movies.star --o MotionCorr/job001 --backend blackhole --chip 0

# Host-CPU preprocessing wrappers (RELION MotionCorr, CTFFIND5/4, particle extraction)
tt-microscopy preprocess --stage motioncorr --i movies.star --o MotionCorr/job001
tt-microscopy preprocess --stage ctf --i MotionCorr/job001/corrected_micrographs.star --o CtfFind/job002
tt-microscopy preprocess --stage extract --i CtfFind/job002/micrographs_ctf.star --coords Pick/job004 --o Extract/job005
```

### Denoising, picking, and 2D class ranking (Blackhole `ttnn`)

```bash
tt-microscopy denoise --micrographs CtfFind/job002/micrographs_ctf.star --out Denoise/job003 --chip 0
tt-microscopy pick --micrographs Denoise/job003 --out Pick/job004 --chip 0
tt-microscopy rank --optimiser Class2D/job006 --out Select/job007 --chip 0
```

### Classification, initial model, and 3D refinement (Blackhole `src/acc/tt`)

```bash
# 2D classification (VDAM)
tt-microscopy classify2d --preset workstation --vdam --threads 16 -- \
  --i Extract/job005/particles.star --o Class2D/job006/run --K 50 --particle_diameter 200 --iter 200

# Ab-initio 3D initial model
tt-microscopy init-model --preset workstation --vdam --threads 16 -- \
  --i Select/job007/particles.star --o InitialModel/job008/run --denovo_3dref --K 1

# Multi-class 3D classification
tt-microscopy classify3d --preset workstation --threads 16 -- \
  --i Select/job007/particles.star --ref InitialModel/job008/run_it200_class001.mrc \
  --o Class3D/job009/run --K 3 --ini_high 40 --iter 25

# 3D auto-refinement with Blush regularization
tt-microscopy refine --preset workstation --ranks 3 --threads 16 --blush -- \
  --i Class3D/job009/run_data.star --ref Class3D/job009/run_it025_class001.mrc \
  --o Refine3D/job010/run --auto_refine --split_random_halves
```

### Standalone Blush 3D U-Net denoising

```bash
tt-microscopy blush --in-map half1_unfil.mrc --out-map half1_blush.mrc --chip 0 --strides 32 --resample
```

### CTF refinement and Bayesian polishing (Blackhole `ttnn`)

```bash
# Per-particle defocus, beam tilt, higher-order aberrations, and anisotropic magnification
tt-microscopy ctf-refine \
  --i Refine3D/job010/run_data.star \
  --half1 Refine3D/job010/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job010/run_half2_class001_unfil.mrc \
  --mask MaskCreate/job011/mask.mrc \
  --o CtfRefine/job012 \
  --fit-defocus --fit-beamtilt --fit-aberrations --fit-aniso-mag --chip 0

# Spatial-temporal GP motion refinement and dose-weighted re-extraction
tt-microscopy polish \
  --i CtfRefine/job012/particles_ctf_refine.star \
  --movies-dir Movies/ \
  --half1 Refine3D/job010/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job010/run_half2_class001_unfil.mrc \
  --o Polish/job013 --polish --chip 0
```

See [`docs/polish-ctf.md`](polish-ctf.md) for training (`--train`), CPU reference mode (`--backend cpu`), and parity tables.

### Microscope-side live streaming and web QC (QuietBox 2)

```bash
tt-microscopy live \
  --watch /data/krios/session_01 \
  --out /data/live/session_01 \
  --devices 0,1,2,3 \
  --port 8765
```

Open `http://localhost:8765` for the 5-zone dark-room web QC dashboard (exposure inspector with raw/denoised/FFT/picks views, non-destructive curation sliders, streaming Class2D gallery, and Blackhole AICLK telemetry). See [`docs/live-streaming.md`](live-streaming.md) for details.

## 5. Run the unified STAR-native pipeline and agent workflows

Preview, execute, or resume a multi-stage workflow with `tt-microscopy run`, or inspect the machine-readable CLI schema with `tt-microscopy schema --json`:

```bash
# Discover all commands, flags, exit codes, and I/O contracts (host-only, no card opened)
tt-microscopy schema --json

# Dry-run the full zero-NVIDIA SPA pipeline
tt-microscopy run --i movies.star --o spa_run/ --preset workstation --blush --dry-run

# Run or safely resume a subset of stages (skips stages with verified atomic receipts)
tt-microscopy run --i particles.star --o spa_run/ \
  --stages classify2d,rank,init-model,classify3d,refine,ctf-refine,polish \
  --preset workstation --blush --resume --json
```

See [`AGENTS.md`](../AGENTS.md) for the uniform `--json` envelope, deterministic exit codes, and live HTTP API.

## 6. Run the host test suite

```bash
pytest tests/ -q
```

To include live Blackhole device tests on a QuietBox 2 card:

```bash
TT_VISIBLE_DEVICES=0 TT_RUN_DEVICE_TESTS=1 pytest tests/test_blush.py tests/test_fft2d.py -v
TT_VISIBLE_DEVICES=0 TT_MICROSCOPY_DEVICE_TESTS=1 pytest tests/test_pick_denoise_rank.py tests/test_polish_ctf.py -v
```
