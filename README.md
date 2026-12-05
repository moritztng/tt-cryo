```text
████████╗████████╗        ███╗   ███╗██╗ ██████╗██████╗  ██████╗ ███████╗ ██████╗ ██████╗ ██████╗ ██╗   ██╗
╚══██╔══╝╚══██╔══╝        ████╗ ████║██║██╔════╝██╔══██╗██╔═══██╗██╔════╝██╔════╝██╔═══██╗██╔══██╗╚██╗ ██╔╝
   ██║      ██║    █████╗ ██╔████╔██║██║██║     ██████╔╝██║   ██║███████╗██║     ██║   ██║██████╔╝ ╚████╔╝
   ██║      ██║    ╚════╝ ██║╚██╔╝██║██║██║     ██╔══██╗██║   ██║╚════██║██║     ██║   ██║██╔═══╝   ╚██╔╝
   ██║      ██║           ██║ ╚═╝ ██║██║╚██████╗██║  ██║╚██████╔╝███████║╚██████╗╚██████╔╝██║        ██║
   ╚═╝      ╚═╝           ╚═╝     ╚═╝╚═╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝ ╚═════╝ ╚═════╝ ╚═╝        ╚═╝
```

Zero-NVIDIA, commercial-safe cryo-EM single-particle analysis on Tenstorrent Blackhole hardware:
micrograph denoising, particle picking, 2D/3D classification, ab-initio modeling, Blush 3D U-Net
regularization, gold-standard 3D auto-refinement, and microscope-side live streaming through one
STAR-native CLI.

On the standard EMPIAR-10028 80S ribosome 3D auto-refinement (105,247 particles, box 360), one
Tenstorrent Blackhole Galaxy (32 chips, active AICLK 1318 to 1350 MHz) finishes in **1,338 s**
(22m 18s) vs **2,782.7 s** (46m 23s) on a tuned 8x NVIDIA A100 SXM4 server (**2.08x faster**,
**3.31x per dollar**), reaching **3.24 Å** masked resolution (within the GPU seed band; worst
map-to-map FSC shell 0.9975 vs 0.9978 across GPU seeds). On a single Blackhole chip, RELION 5
`Class2D` EM/VDAM and `Class3D` also beat a tuned 1x NVIDIA A100 SXM4 in raw wall time (**1.70x
to 2.55x faster**).

## What it runs

Every default stage is free for commercial drug discovery (no academic-only defaults such as crYOLO
or MotionCor2). Stages exchange standard RELION STAR and MRC2014 files.

| Stage | CLI | Runs on | Upstream / Model | License |
|---|---|---|---|---|
| Motion Correction | `tt-microscopy motioncorr` | Blackhole (`ttnn`) / CPU | MotionCor3-compatible patch alignment + dose weighting | MIT |
| Preprocess | `tt-microscopy preprocess` | Blackhole / Host CPU | MotionCorr (BH/RELION), CTFFIND5/4, Extract | MIT / GPL-2.0 / Janelia |
| Denoise | `tt-microscopy denoise` | Blackhole (`ttnn`) | Topaz-Denoise 2D U-Net (`unet`, `unet-small`) | MIT port / GPL-3.0 weights |
| Pick | `tt-microscopy pick` | Blackhole (`ttnn`) | Topaz ResNet8 (`resnet8_u64`, `resnet8_u32`) | MIT port / GPL-3.0 weights |
| 2D Classification | `tt-microscopy classify2d` | Blackhole (`src/acc/tt`) | RELION 5 `Class2D` (EM / VDAM) | GPL-2.0 overlay |
| 2D Class Curation | `tt-microscopy rank` | Blackhole (`ttnn`) | RELION `ClassRanker v1.0` | MIT port / GPL-3.0 weights |
| Ab-initio 3D | `tt-microscopy init-model` | Blackhole (`src/acc/tt`) | RELION 5 `InitialModel` (VDAM) | GPL-2.0 overlay |
| 3D Classification | `tt-microscopy classify3d` | Blackhole (`src/acc/tt`) | RELION 5 `Class3D` (multi-class / decoy) | GPL-2.0 overlay |
| 3D Auto-Refine | `tt-microscopy refine` | Blackhole (`src/acc/tt`) | RELION 5 `Refine3D` (with optional `--blush`) | GPL-2.0 overlay |
| Map Regularization | `tt-microscopy blush` | Blackhole (`ttnn`) | RELION 5 Blush 3D U-Net (`v1.0`) | MIT |
| Live Streaming & QC | `tt-microscopy live` | QuietBox 2 (4x BH) | On-the-fly streaming loop + local web QC dashboard | MIT |
| End-to-End Pipeline | `tt-microscopy run` | CPU + Blackhole | STAR-native runner (`--stages`, `--resume`) | MIT |

## Verified benchmarks vs NVIDIA A100

Every Blackhole timing samples `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during active
compute (1312 to 1350 MHz, median 1350 MHz). NVIDIA baselines were measured on an A100 SXM4 using
the same datasets, RELION CPU speed patches, and tuned GPU settings (both stock upstream and best
fair fp16/bf16/tf32 batched modes). Per-dollar ratios use DGX A100 ($175k, $21,875/GPU) vs QuietBox
2 ($15k, $3,750/chip) and Galaxy ($110k). Full tables, conservative PCIe pricing, raw JSON, and
reproduction scripts live in [`docs/benchmarks.md`](docs/benchmarks.md).

| Workload | Blackhole | 1x A100 SXM4 (Stock / Best Fair) | vs Best Fair A100 | Parity |
|---|---|---|---|---|
| **EMPIAR-10028 `Refine3D`** (80S ribosome, 105k ptcls, box 360) | **1,338 s** (32x Galaxy) | 2,782.7 s (8x A100) / 8,180 s (1x) | **2.08x** raw, **3.31x/$** | 3.24 Å masked (within GPU seed band) |
| **RELION `Class2D` EM** (`K=50`, box 256, 1,000 ptcls) | **10.66 s** (1x chip) | 19.66 s / 18.84 s | **1.77x** raw, **10.3x/$** | Class agreement 1.0000, corr 1.0000 |
| **RELION `Class2D` VDAM** (`K=50`, box 256, 1,000 ptcls) | **18.47 s** (1x chip) | 47.11 s / 47.11 s | **2.55x** raw, **14.9x/$** | Class agreement 1.0000, corr 1.0000 |
| **RELION `Class3D`** (`K=3`, box 256, 40 Å / 15 Å) | **12.62 s / 18.88 s** (1x chip) | 23.70 s / 34.35 s (fair: 22.87 s / 32.07 s) | **1.81x / 1.70x** raw, **10.6x / 9.9x/$** | Agreement 1.0000, map Pearson 1.0000 |
| **RELION `InitialModel` VDAM** (64 px, 500 ptcls, 20 iters) | **53.30 s** (1x chip) | 44.64 s / 44.64 s | 0.84x raw, **4.89x/$** | Map Pearson 1.0000, FSC 1.0000 |
| **Blush RELION hook** (EMPIAR-11807 88 kDa, `182^3`) | **1.75 s** (1x chip) | 2.33 s / 2.33 s (stock hook) | **1.33x** raw, **7.77x/$** | Recovers **3.007 Å** under 1.5x noise, 0 NaNs |
| **Blush 3D U-Net** (`128^3` / `256^3`) | **0.62 s / 6.48 s** (1x chip) | 1.05 s / 8.74 s (fair fp16 B=16: 0.43 s / 2.50 s) | **1.68x / 1.35x** vs stock; **4.06x / 2.25x/$** vs fair | PCC >= 0.9995, FSC >= 0.9993, 0 NaNs |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **21,814 / 27,564 cls/s** (1x chip) | 52,133 / 67,955 (`B=64`), 139,125 (`B=256`) | 0.32x raw (`B=64`), **2.15x/$** (`B=128` vs `B=64`) / **1.16x/$** (`B=256`) | PCC 0.999624, 100% selection match |
| **Topaz-Denoise `unet`** (`3838x3710` full micrograph) | **0.933 s/mic** (1x chip, `1280+96` tiled) | 1.864 s / 0.373 s (full-frame fp16) | **2.00x** vs stock; **2.33x/$** (DGX) / **1.07x/$** (PCIe) vs fair | PCC 0.999997, PSNR 74.74 dB |
| **Topaz `resnet8_u64` picking** (`3838x3710`, strided / dense) | **65.4 (`B=8`) / 15.6 mic/s** (1x chip) | 70.0 / 22.9 (fair B=8: 312.4 / 132.4) | **1.22x/$** strided (`s=4`), 0.69x/$ dense (`s=8`) vs fair | PCC 0.99999, F1 0.998 / 1.000 |
| **MotionCor3 (`40x4096^2`, `1x1` / `5x5`)** | **15.39 s / 21.99 s** (1x chip; **936 / 655 mov/hr** on 4-chip QB2) | — (L40S CUDA ref: 4.58 s for 54-fr EER) | Sub-pixel RMS **0.0042 / 0.0018 px** vs CPU | PCC 0.999996 / 0.999999 (dose-weighted) |
| **Box-256 2D FFT** (on-device C2C) | **556.9k img/s** (p300c) | 628.9k (fp32) / 1,064.7k (fp16) | 0.52x raw, **3.05x/$** | Rel L2 7.0e-3 vs `numpy.fft` (0.0000 Å FSC shift) |

## Quick start

### 1. Install and check your host

```bash
git clone https://github.com/moritztng/tt-microscopy.git
cd tt-microscopy
pip install -e .
tt-microscopy doctor
```

`tt-microscopy doctor` checks Python, `ttnn`, `/dev/tenstorrent/*` AICLK, CPU frequency driver,
MPI, CMake, and RELION/CTFFIND binaries without opening any card.

### 2. Build patched RELION 5 (for classification and refinement)

```bash
# QuietBox 2 / 1-4 Blackhole cards
tt-microscopy build-relion --preset standard --out ./relion-build

# 32-chip Blackhole Galaxy (matches the 1,338 s EMPIAR-10028 run; add --avx512 on AVX-512 hosts)
tt-microscopy build-relion --preset galaxy --out ./relion-build

# Standalone RELION 5 CPU speed fixes only (no Tenstorrent hardware needed)
tt-microscopy build-relion --preset cpu-fixes --out ./relion-cpu-build
```

### 3. Run individual stages or the full pipeline

```bash
# Denoise and pick micrographs on Blackhole card 0
tt-microscopy denoise --micrographs micrographs.star --out Denoise/job003 --chip 0
tt-microscopy pick --micrographs Denoise/job003 --out Pick/job004 --chip 0

# Classify 2D, rank classes, and refine 3D with Blush regularization
tt-microscopy classify2d --preset workstation --vdam --threads 16 -- \
  --i particles.star --o Class2D/job006/run --K 50 --particle_diameter 200 --iter 200
tt-microscopy rank --optimiser Class2D/job006 --out Select/job007 --chip 0
tt-microscopy refine --preset workstation --ranks 3 --threads 16 --blush -- \
  --i Select/job007/particles.star --ref initial.mrc --o Refine3D/job010/run \
  --auto_refine --split_random_halves

# Or run microscope-side live streaming with web QC on a 4-chip QuietBox 2
tt-microscopy live --watch /data/krios/session_01 --out /data/live/session_01 \
  --pixel-size 0.83 --voltage 300 --devices 0,1,2,3 --port 8765

# Or preview / run the unified STAR-native pipeline
tt-microscopy run --i movies.star --o spa_run/ --preset workstation --blush --dry-run
```

For full workstation and 32-chip Galaxy setup instructions, see [`docs/quickstart.md`](docs/quickstart.md).

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md): setup on QuietBox 2 (4x Blackhole) and Galaxy (32x Blackhole)
- [`docs/live-streaming.md`](docs/live-streaming.md): microscope-side on-the-fly streaming (`tt-microscopy live`) and local web QC dashboard
- [`docs/architecture.md`](docs/architecture.md): package layout, STAR/MRC data flow, license boundaries, and future extension points
- [`docs/relion-engine.md`](docs/relion-engine.md): `Class2D`, `Class3D`, `InitialModel`, and `Refine3D` on Blackhole
- [`docs/blush.md`](docs/blush.md): Blush 3D U-Net regularization and 88 kDa small-particle validation
- [`docs/picking-denoising.md`](docs/picking-denoising.md): Topaz, Topaz-Denoise, and ClassRanker on Blackhole
- [`docs/benchmarks.md`](docs/benchmarks.md): fair comparison protocol, AICLK discipline, and full benchmark tables
- [`docs/resident-estep.md`](docs/resident-estep.md) and [`docs/particle-prep.md`](docs/particle-prep.md): resident E-step and particle preparation internals

## Standalone RELION 5 CPU speed fixes

Three patches in [`integrations/relion/`](integrations/relion/) work on any CPU or GPU host without
Tenstorrent hardware (`tt-microscopy build-relion --preset cpu-fixes`):

- `relion5-coarse-blocking.patch`: fixes a modulo bug in `src/acc/acc_helper_functions_impl.h` (2.99x faster coarse pass, bit-identical output).
- `relion5-nonzeroprob.patch`: caches per-sampling constants in `HealpixSampling::selectOrientationsWithNonZeroPriorProbability` (54x faster for that call).
- `relion5-mpi-block.patch`: caps MPI P2P blocks at 1 GiB so box-360 `--pad 2` jobs (>4 GiB) do not truncate half 2.

## Using with AI agents

Every `tt-microscopy` subcommand supports `--json` and `--dry-run`. See [`AGENTS.md`](AGENTS.md)
for the machine-first CLI contract, or install the Agent Skill from
[`skills/tt-microscopy/SKILL.md`](skills/tt-microscopy/SKILL.md).

## Running the tests

```bash
pip install -e '.[torch,dev]'
pytest tests/                                          # host only, never opens a card
TT_RUN_DEVICE_TESTS=1 pytest tests/test_blush.py       # live Blackhole Blush parity test
TT_MICROSCOPY_DEVICE_TESTS=1 pytest tests/test_pick_denoise_rank.py  # live pick/denoise/rank parity
pytest tests/test_fft2d.py --chip 0                    # live Blackhole 2D FFT test
```

## Migration from `tt-relion`

`moritztng/tt-relion` was renamed to `moritztng/tt-microscopy`. A thin `tt_relion` compatibility
package and `tt-relion` console alias remain available so existing scripts and RELION builds keep
working without immediate changes.

## License

- `tt_microscopy/` (core package, CLI, `io/`, `preprocess/`, `pipeline/`, `pick/`, `refine/*.py`, `primitives/*.py`): **MIT**
- `tt_microscopy/primitives/kernels/`: **Apache-2.0**
- `integrations/relion/`: **GPL-2.0** (RELION 5 patches and `src_acc_tt/` bridge)
- Upstream Topaz, Topaz-Denoise, and ClassRanker weights: **GPL-3.0** (downloaded on demand with SHA-256 verification)
