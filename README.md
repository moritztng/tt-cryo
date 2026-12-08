```text
████████╗████████╗         ██████╗██████╗ ██╗   ██╗ ██████╗
╚══██╔══╝╚══██╔══╝        ██╔════╝██╔══██╗╚██╗ ██╔╝██╔═══██╗
   ██║      ██║    █████╗ ██║     ██████╔╝ ╚████╔╝ ██║   ██║
   ██║      ██║    ╚════╝ ██║     ██╔══██╗  ╚██╔╝  ██║   ██║
   ██║      ██║           ╚██████╗██║  ██║   ██║   ╚██████╔╝
   ╚═╝      ╚═╝            ╚═════╝╚═╝  ╚═╝   ╚═╝    ╚═════╝
```

Fast, commercial-safe cryo-EM single-particle analysis on Tenstorrent hardware. Run motion
correction, denoising, particle picking, 2D/3D classification, ab-initio modeling, Blush 3D
regularization, gold-standard 3D auto-refinement, CTF refinement, Bayesian polishing, and
microscope-side live QC on Tenstorrent workstations (QuietBox 2) and Galaxy systems through one
RELION STAR-native CLI.

Open-source cryo-EM software and public benchmarks developed in collaboration with researchers at
NIH/NCI.

- **Full 80S ribosome 3D refinement in 22m 18s** on one 32-chip Tenstorrent Blackhole Galaxy (EMPIAR-10028, 105k particles, 3.24 Å masked): **2.08x faster** and **3.31x per dollar** than an 8x NVIDIA A100 server.
- **Single-chip Blackhole throughput across every stage** on a $15k QuietBox 2 ($3,750/chip): **4.70x to 27.57x per dollar vs 1x NVIDIA H100 SXM5**, beating H100 raw on MotionCor3 (`1.74x-2.19x` MRC and `1.48x-2.43x` real `.eer`), all 6 RELION `Class2D`/`Class3D`/`InitialModel`/`Refine3D` jobs (`1.10x-1.65x`), all 4 Blush sizes & hook (`1.32x-2.21x`), Topaz-Denoise (`1.42x`), and ClassRanker `B=64`/`B=256` (`1.77x`/`1.37x`), plus **1.38x to 3.89x faster raw vs 1x A100** across every RELION and neural stage.
- **Commercial-safe defaults** with standard RELION STAR, MRC2014, native Falcon 4 `.eer`, and TIFF support (no academic-only tools such as crYOLO or MotionCor2).

## Quick start

```bash
# 1. Install and inspect your host (reads sysfs only, never opens a card)
git clone https://github.com/moritztng/tt-cryo.git && cd tt-cryo
pip install -e . && tt-cryo doctor

# 2. Build patched RELION 5 (use --preset galaxy on a 32-chip Galaxy, or cpu-fixes without TT hardware)
tt-cryo build-relion --preset standard --out ./relion-build

# 3. Preview a full STAR-native pipeline, or start microscope-side live streaming + web QC
tt-cryo run --i movies.star --o spa_run/ --preset workstation --blush --dry-run
tt-cryo live --watch /data/krios/session_01 --out /data/live/session_01 --devices 0,1,2,3 --port 8765
```

<details>
<summary>Stage-by-stage CLI commands (denoise, pick, classify2d, rank, refine with Blush)</summary>

```bash
# Motion correction, denoising, and particle picking on Tenstorrent card 0
tt-cryo motioncorr --i movies.star --o MotionCorr/job001 --backend blackhole --chip 0
tt-cryo denoise --micrographs micrographs.star --out Denoise/job003 --chip 0
tt-cryo pick --micrographs Denoise/job003 --out Pick/job004 --chip 0

# 2D classification, automated class curation, and 3D auto-refinement with Blush
tt-cryo classify2d --preset workstation --vdam --threads 16 -- \
  --i particles.star --o Class2D/job006/run --K 50 --particle_diameter 200 --iter 200
tt-cryo rank --optimiser Class2D/job006 --out Select/job007 --chip 0
tt-cryo refine --preset workstation --ranks 3 --threads 16 --blush -- \
  --i Select/job007/particles.star --ref initial.mrc --o Refine3D/job010/run \
  --auto_refine --split_random_halves
```

</details>

## Pipeline stages

Every stage exchanges standard RELION STAR and MRC2014 files.

| Stage | Command | Accelerator | Implementation / Model | License |
|---|---|---|---|---|
| Motion Correction | `tt-cryo motioncorr` | Tenstorrent / CPU | MotionCor3-compatible patch alignment + dose weighting | MIT |
| Preprocess | `tt-cryo preprocess` | Tenstorrent / CPU | MotionCorr, CTFFIND5/4, Particle Extract | MIT / GPL-2.0 / Janelia |
| Denoise | `tt-cryo denoise` | Tenstorrent (`ttnn`) | Topaz-Denoise 2D U-Net (`unet`, `unet-small`) | MIT port / GPL-3.0 weights |
| Pick | `tt-cryo pick` | Tenstorrent (`ttnn`) | Topaz ResNet8 (`resnet8_u64`, `resnet8_u32`) | MIT port / GPL-3.0 weights |
| 2D Classification | `tt-cryo classify2d` | Tenstorrent (`src/acc/tt`) | RELION 5 `Class2D` (EM / VDAM) | GPL-2.0 overlay |
| 2D Class Curation | `tt-cryo rank` | Tenstorrent (`ttnn`) | RELION `ClassRanker v1.0` | MIT port / GPL-3.0 weights |
| Ab-initio 3D | `tt-cryo init-model` | Tenstorrent (`src/acc/tt`) | RELION 5 `InitialModel` (VDAM) | GPL-2.0 overlay |
| 3D Classification | `tt-cryo classify3d` | Tenstorrent (`src/acc/tt`) | RELION 5 `Class3D` (multi-class / decoy) | GPL-2.0 overlay |
| 3D Auto-Refine | `tt-cryo refine` | Tenstorrent (`src/acc/tt`) | RELION 5 `Refine3D` (optional `--blush`) | GPL-2.0 overlay |
| Map Regularization | `tt-cryo blush` | Tenstorrent (`ttnn`) | RELION 5 Blush 3D U-Net (`v1.0`) | MIT |
| CTF Refinement | `tt-cryo ctf-refine` | Tenstorrent (`ttnn`) / CPU | Per-particle defocus, beam tilt, aberrations, aniso mag | MIT |
| Bayesian Polishing | `tt-cryo polish` | Tenstorrent (`ttnn`) / CPU | Spatial-temporal GP motion refinement + dose weighting | MIT |
| Live Streaming & QC | `tt-cryo live` | QuietBox 2 (4 chips) | On-the-fly streaming loop + local web QC dashboard | MIT |
| Unified Pipeline | `tt-cryo run` | CPU + Tenstorrent | STAR-native runner (`--stages`, `--resume`) | MIT |

## Verified benchmarks vs NVIDIA H100 & A100

All Blackhole runs sample active AICLK during compute (1256 to 1350 MHz, median 1350 MHz). NVIDIA
baselines run the same datasets, RELION CPU patches, and best fair GPU settings (TF32, fp16/bf16,
optimal batching). Per-dollar ratios compare DGX H100 ($375k, $46,875/GPU) and DGX A100 ($175k,
$21,875/GPU) to QuietBox 2 ($15k, $3,750/chip) and Galaxy ($110k). See [`docs/benchmarks.md`](docs/benchmarks.md)
for PCIe pricing (H100 PCIe $25k, A100 PCIe $10k), stock vs fair baselines, raw JSON
(`benchmarks/h100/`, `benchmarks/a100/`), and reproduction scripts.

| Workload | Blackhole | Best Fair H100 SXM5 | Best Fair A100 SXM4 | vs H100 / A100 (DGX/$) | Parity |
|---|---|---|---|---|---|
| **EMPIAR-10028 `Refine3D`** (105k ptcls, box 360) | **1,338 s** (32x Galaxy) | n/a | 2,782.7 s (8x A100) | **2.08x** raw, **3.31x/$** vs 8x A100 | 3.24 Å masked (within GPU seed band) |
| **MotionCor3** (`40x4096^2`, `1x1` / `5x5`) | **1.40 s / 1.81 s** (1x chip) | 3.06 s / 3.16 s (CUDA) | n/a | **2.19x / 1.74x** raw, **27.3x / 21.8x/$** vs H100 | Shift RMS **0.0009 / 0.0009 px**, PCC 0.999998 |
| **RELION `Class2D` EM** (`K=50`, 256 px, 1k ptcls) | **8.49 s** (1x chip) | 9.35 s (1x H100) | 18.84 s (1x A100) | **1.10x** raw (**13.8x/$**) vs H100; **2.22x** raw (**13.0x/$**) vs A100 | Agreement 1.0000, corr 1.0000 |
| **RELION `Class2D` VDAM** (`K=50`, 256 px, 1k ptcls) | **14.70 s** (1x chip) | 21.10 s (1x H100) | 47.11 s (1x A100) | **1.44x** raw (**17.9x/$**) vs H100; **3.20x** raw (**18.7x/$**) vs A100 | Agreement 1.0000, corr 0.999999 |
| **RELION `Class3D`** (`K=3`, 256 px, 40 Å / 15 Å) | **9.70 s / 13.55 s** (1x chip) | 11.57 s / 16.88 s (1x H100) | 22.87 s / 32.07 s (1x A100) | **1.19x / 1.25x** raw (**14.9x / 15.6x/$**) vs H100; **2.36x / 2.37x** raw vs A100 | Agreement 1.0000, Pearson 1.0000 |
| **Blush RELION hook** (EMPIAR-11807 88 kDa, `182^3`) | **1.75 s** (1x chip) | 2.31 s (1x H100 hook) | 2.33 s (1x A100 hook) | **1.32x** raw (**16.5x/$**) vs H100; **1.33x** raw (**7.77x/$**) vs A100 | Recovers **3.007 Å** under 1.5x noise, 0 NaNs |
| **Topaz-Denoise `unet`** (`3838x3710` micrograph) | **0.213 s** (1x chip) | 0.302 s (`fp16` full) | 0.373 s (`fp16` full) | **1.42x** raw (**17.7x/$**) vs H100; **1.75x** raw (**10.2x/$**) vs A100 | PCC 0.999975, PSNR 61.10 dB |
| **Topaz `resnet8_u64` picking** (`s=4` / `s=8`) | **467.2 / 182.9 mic/s** (1x chip) | 718.7 / 325.2 mic/s (`bf16`) | 312.4 / 132.4 mic/s (`B=8`) | **8.13x / 7.03x/$** vs H100; **1.50x / 1.38x** raw (**8.72x / 8.06x/$**) vs A100 | PCC 0.99980 / 0.99974, F1 0.988 / 0.991 |

<details>
<summary>More benchmarks (InitialModel, Blush box-size sweep, ClassRanker, Polish &amp; CTF-Refine, Box-256 2D FFT)</summary>

| Workload | 1x Blackhole | 1x H100 SXM5 Fair | 1x A100 SXM4 Fair (or CPU) | Speedup (Raw / DGX/$) | Parity |
|---|---|---|---|---|---|
| **RELION `InitialModel` VDAM** (64 px, 500 ptcls) | **12.17 s** (1x chip) | 13.79 s | 44.64 s (A100) | **1.13x** raw (**14.2x/$**) vs H100; **3.67x** raw (**21.4x/$**) vs A100 | Map Pearson 1.0000, FSC (>15 A) 1.0000 |
| **RELION `Refine3D` MPI** (64 px, 500 ptcls) | **12.70 s** (1x chip) | 20.94 s | 41.86 s (A100) | **1.65x** raw (**20.6x/$**) vs H100; **3.30x** raw (**19.2x/$**) vs A100 | Full/half Pearson 1.0000, 8.71 A |
| **Blush 3D U-Net** (`128^3` / `192^3` / `256^3` / `360^3`) | **0.11 / 0.44 / 1.08 / 3.37 s** | 0.16 / 0.68 / 2.38 / 4.52 s (`B=16`) | 0.43 / 0.82 / 2.50 / 6.53 s (`fp16 B=16`) | **1.34x-2.21x** raw all 4 (**16.8x-27.6x/$**) vs H100; **1.88x-3.89x** raw (**10.9x-22.7x/$**) vs A100 | PCC >= 0.9992, FSC >= 0.9990, 0 NaNs |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **236,130 / 295,943 cls/s** | 133,686 / 215,359 cls/s | 67,955 / 139,125 cls/s | **1.77x / 1.37x** raw (**22.1x / 17.2x/$**) vs H100; **3.47x / 2.13x** raw (**20.3x / 12.4x/$**) vs A100 | PCC 0.999947, 100% selection match |
| **Bayesian Polishing** (`box 128` / `256`, 40 fr) | **28,854 / 13,729 fr/s** | 761 fr/s (224-core Xeon) | 870 / 274 fr/s (16-core CPU) | **37.9x** vs H100 host CPU; **33.2x / 50.1x** vs 16-core CPU | Shift RMS 0.00037 / 0.00035 px, PCC 0.999999 |
| **CTF Refinement** (`box 256`, defocus / all 4) | **3,933 / 2,704 ptcl/s** | 113 / 64 ptcl/s (224-core Xeon) | 174 / 101 ptcl/s (16-core CPU) | **34.9x / 42.4x** vs H100 host CPU; **22.6x / 26.8x** vs 16-core CPU | Defocus RMS 0.0150 A, 0 NaNs |
| **Box-256 2D FFT** (on-device C2C) | **794.0k img/s** (p300c) | 2,113.4k img/s (`fp16`) | 1,064.7k img/s (`fp16`) | **4.70x/$** vs H100; **4.35x/$** vs A100 | Rel L2 7.0e-3 vs `numpy.fft` (0.0000 Å FSC shift) |

</details>

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md): workstation (QuietBox 2) and 32-chip Galaxy setup
- [`docs/live-streaming.md`](docs/live-streaming.md): microscope-side streaming (`tt-cryo live`) and web QC dashboard
- [`docs/benchmarks.md`](docs/benchmarks.md): full H100 and A100 vs Blackhole tables, PCIe pricing, AICLK protocol, and repro scripts
- [`docs/relion-engine.md`](docs/relion-engine.md): `Class2D`, `Class3D`, `InitialModel`, and `Refine3D` on Tenstorrent
- [`docs/blush.md`](docs/blush.md): Blush 3D U-Net regularization and 88 kDa small-particle validation
- [`docs/polish-ctf.md`](docs/polish-ctf.md): Tenstorrent Bayesian Polishing and CTF Refinement usage, parity, and throughput
- [`docs/picking-denoising.md`](docs/picking-denoising.md): Topaz, Topaz-Denoise, and ClassRanker on Tenstorrent
- [`docs/architecture.md`](docs/architecture.md): package layout, STAR/MRC data flow, and license boundaries
- [`docs/resident-estep.md`](docs/resident-estep.md) and [`docs/particle-prep.md`](docs/particle-prep.md): resident E-step and particle preparation internals

## Using with AI agents

`tt-cryo` is built for both scientists and AI agents. Every command supports `--json` (uniform
envelope on success and error paths), `--dry-run`, deterministic exit codes (`0`, `2`, `3`, `4`, `5`, `6`),
structured `qc_verdict` and `next_actions`, and idempotent receipt-based `run --resume`.

```bash
tt-cryo schema --json        # discover all commands, flags, I/O contracts, and exit codes
tt-cryo doctor --json        # host + Blackhole AICLK preflight without opening a card
```

Read [`AGENTS.md`](AGENTS.md) for the full CLI and live HTTP API contract (`/api/qc-verdict`,
`/api/classes?include_images=0`), or install [`skills/tt-cryo/SKILL.md`](skills/tt-cryo/SKILL.md).

<details>
<summary>Standalone RELION 5 CPU speed patches, tests, and migration from <code>tt-relion</code></summary>

### Standalone RELION 5 CPU speed fixes (no Tenstorrent hardware required)

Build with `tt-cryo build-relion --preset cpu-fixes --out ./relion-cpu-build` to apply three
verified patches from [`integrations/relion/`](integrations/relion/) on any CPU or GPU host:

- `relion5-coarse-blocking.patch`: fixes a modulo bug in `src/acc/acc_helper_functions_impl.h` (2.99x faster coarse pass, bit-identical output).
- `relion5-nonzeroprob.patch`: caches per-sampling constants in `HealpixSampling::selectOrientationsWithNonZeroPriorProbability` (54x faster for that call).
- `relion5-mpi-block.patch`: caps MPI P2P blocks at 1 GiB so box-360 `--pad 2` jobs (>4 GiB) do not truncate half 2.

### Running the tests

```bash
pip install -e '.[torch,dev]'
pytest tests/                                                        # host only, never opens a card
TT_RUN_DEVICE_TESTS=1 pytest tests/test_blush.py                     # live Blackhole Blush parity
TT_CRYO_DEVICE_TESTS=1 pytest tests/test_pick_denoise_rank.py  # live pick/denoise/rank parity
pytest tests/test_fft2d.py --chip 0                                  # live Blackhole 2D FFT parity
```

### Migration from `tt-relion`

`moritztng/tt-relion` was renamed to `moritztng/tt-cryo`. The `tt_relion` compatibility
package and `tt-relion` console alias remain available so existing scripts keep working.

</details>

## License

- `tt_cryo/` (core package, CLI, `io/`, `preprocess/`, `pipeline/`, `pick/`, `polish/`, `refine/*.py`, `primitives/*.py`): **MIT**
- `tt_cryo/primitives/kernels/`: **Apache-2.0**
- `integrations/relion/`: **GPL-2.0** (RELION 5 patches and `src_acc_tt/` bridge)
- Upstream Topaz, Topaz-Denoise, and ClassRanker weights: **GPL-3.0** (downloaded on demand with SHA-256 verification)
