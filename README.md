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
regularization, and gold-standard 3D auto-refinement through one STAR-native CLI.

On the standard EMPIAR-10028 80S ribosome 3D auto-refinement (105,247 particles, box 360), one
Tenstorrent Blackhole Galaxy (32 chips, active AICLK 1318 to 1350 MHz) finishes in **1,338 s**
(22m 18s) vs **2,782.7 s** (46m 23s) on a tuned 8x NVIDIA A100 SXM4 server (**2.08x faster**,
**3.31x per dollar**), reaching **3.24 Å** masked resolution (within the GPU seed band; worst
map-to-map FSC shell 0.9975 vs 0.9978 across GPU seeds).

## What it runs

Every default stage is free for commercial drug discovery (no academic-only defaults such as crYOLO
or MotionCor2). Stages exchange standard RELION STAR and MRC2014 files.

| Stage | CLI | Runs on | Upstream / Model | License |
|---|---|---|---|---|
| Preprocess | `tt-microscopy preprocess` | Host CPU | RELION MotionCorr, CTFFIND5/4, Extract | GPL-2.0 / Janelia |
| Denoise | `tt-microscopy denoise` | Blackhole (`ttnn`) | Topaz-Denoise 2D U-Net (`unet`, `unet-small`) | MIT port / GPL-3.0 weights |
| Pick | `tt-microscopy pick` | Blackhole (`ttnn`) | Topaz ResNet8 (`resnet8_u64`, `resnet8_u32`) | MIT port / GPL-3.0 weights |
| 2D Classification | `tt-microscopy classify2d` | Blackhole (`src/acc/tt`) | RELION 5 `Class2D` (EM / VDAM) | GPL-2.0 overlay |
| 2D Class Curation | `tt-microscopy rank` | Blackhole (`ttnn`) | RELION `ClassRanker v1.0` | MIT port / GPL-3.0 weights |
| Ab-initio 3D | `tt-microscopy init-model` | Blackhole (`src/acc/tt`) | RELION 5 `InitialModel` (VDAM) | GPL-2.0 overlay |
| 3D Classification | `tt-microscopy classify3d` | Blackhole (`src/acc/tt`) | RELION 5 `Class3D` (multi-class / decoy) | GPL-2.0 overlay |
| 3D Auto-Refine | `tt-microscopy refine` | Blackhole (`src/acc/tt`) | RELION 5 `Refine3D` (with optional `--blush`) | GPL-2.0 overlay |
| Map Regularization | `tt-microscopy blush` | Blackhole (`ttnn`) | RELION 5 Blush 3D U-Net (`v1.0`) | MIT |
| End-to-End Pipeline | `tt-microscopy run` | CPU + Blackhole | STAR-native runner (`--stages`, `--resume`) | MIT |

## Verified benchmarks

Every Blackhole timing samples `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during active
compute (all measured at 1243 to 1350 MHz, median 1350 MHz). Baselines use the same datasets and
CPU speed patches. Full protocols, energy numbers, and caveats live in [`docs/benchmarks.md`](docs/benchmarks.md).

| Workload | Hardware | Measured result | Baseline | Parity |
|---|---|---|---|---|
| **EMPIAR-10028 `Refine3D`** (80S ribosome, 105k ptcls, box 360) | 32x BH Galaxy | **1,338 s** (**2.08x**, **3.31x/$**) | 8x A100 SXM4: 2,782.7 s (1x A100: 8,180 s) | 3.2376 Å masked (GPU seed band 3.2266 to 3.2704 Å) |
| **EMPIAR-11807 Blush 3D U-Net** (88 kDa CAK kinase, `182^3` / `256^3`) | 1x BH chip | **2.88 s** (`182^3`) / **12.67 s** (`256^3`, **37.1 ms/blk**, **2.2x to 2.9x** vs 8-thr CPU) | PyTorch fp32: **3.007 Å** (`256^3`: 27.46 s CPU) | PCC 0.99993, recovers **3.007 Å** under 1.5x noise, 0 NaNs |
| **Topaz `resnet8_u64` picking** (`3838x3710`, strided / dense) | 1x BH p300c | **40.27 / 8.44 mic/s** (**14.9x / 8.3x** vs CPU) | CPU: 2.71 / 1.01 mic/s | PCC 0.99999, F1 0.9980 / 1.0000 |
| **Topaz-Denoise `unet`** (`3838x3710`, tiled `512+128`) | 1x BH p300c | **2.97 s/mic** (**15.0x** vs CPU) | CPU: 44.40 s/mic (est) | PCC 0.999997, PSNR 75.11 dB |
| **RELION `ClassRanker v1.0`** (`B=64`, 36 active classes) | 1x BH p300c | **16,800.3 classes/s** (**4.78x** vs CPU) | CPU: 3,513.0 classes/s | PCC 0.999993, 100% selection match |
| **RELION `Class3D`** (`K=3`, box 256, 200 to 400 ptcls) | 1x BH p300c | **12.04 s / 19.37 s** (**1.52x / 1.81x** vs CPU) | 16-core CPU: 18.27 s / 35.04 s | Class agreement 1.0000, map Pearson >= 0.99989 |
| **RELION `Class2D` EM / VDAM** (`K=50`, box 256, 1,000 ptcls) | 1x BH Galaxy chip | **20.61 s** EM (**1.14x**, 1.41x steady) / **43.17 s** VDAM (**1.47x**) | 16-core CPU: 23.47 s / 63.49 s | Class agreement 1.0000, weighted corr 1.0000 |
| **Box-256 2D FFT** (`bf16`, on-device) | 1x BH p300c / p150 | **556,900 / 616,078 img/s** | 16.2x vs stock `ttnn` matmuls | Rel L2 7.0e-3 vs `numpy.fft` (0.0000 Å FSC shift) |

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

# Or preview / run the unified STAR-native pipeline
tt-microscopy run --i movies.star --o spa_run/ --preset workstation --blush --dry-run
```

For full workstation and 32-chip Galaxy setup instructions, see [`docs/quickstart.md`](docs/quickstart.md).

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md): setup on QuietBox 2 (4x Blackhole) and Galaxy (32x Blackhole)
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
