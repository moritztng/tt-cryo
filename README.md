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

- **Server-to-server (1x Blackhole Galaxy, 32 chips, $110k vs 8-GPU NVIDIA servers):** full 80S ribosome 3D refinement (EMPIAR-10028, 105k particles, 3.24 Å masked) in **11m 16s**, vs **12m 27s** on an 8x RTX PRO 6000 Blackwell S server ($150k: **1.11x** raw, **1.51x/$**), **27m 28s to 29m 36s** on 8x H200 SXM ($350k: **2.44x-2.63x** raw, **7.8x-8.4x/$**) and **46m 23s** on 8x A100 SXM4 ($175k: **4.12x** raw, **6.55x/$**). The GPUs run stock RELION 5 with their best settings; the Galaxy runs the full TT-Cryo package, including its RELION host-speed patches ([details](docs/benchmarks.md#refine3d-what-each-side-runs)). On data-parallel stages (MotionCor3, Blush, Topaz-Denoise, Topaz, ClassRanker, 2D FFT), Galaxy delivers **2.2x to 10.0x per dollar** vs 8x RTX PRO 6000 Blackwell S ($150k) and **5.1x to 52.2x per dollar** vs DGX H100 ($375k).
- **Workstation-to-workstation (4-chip Blackhole QuietBox, $10k vs 1x RTX PRO 6000 Blackwell S workstation, ~$17.5k):** the full 105k-particle EMPIAR-10028 3D refinement takes **1h 21m 35s** on the QuietBox vs **1h 50m 14s** on the RTX PRO 6000 workstation running stock RELION 5 (3.26 Å masked on both): **1.35x** raw, **2.36x/$**. TT-Cryo's RELION host patches also speed up GPU RELION: built with them, the same GPU takes 1h 02m 26s (QuietBox `0.77x` raw, `1.34x/$`). Raw numbers in [`results/relion_qb_4chip.json`](results/relion_qb_4chip.json), [`benchmarks/rtxpro6000/results_rtxpro6000_1x_refine3d.json`](benchmarks/rtxpro6000/results_rtxpro6000_1x_refine3d.json) and [`benchmarks/rtxpro6000/results_rtxpro6000_1x_hostpatch.json`](benchmarks/rtxpro6000/results_rtxpro6000_1x_hostpatch.json).
- **Card-to-card & workstation (1x Blackhole P150 ~$1,400 / QuietBox 2 $10k vs 1x NVIDIA GPU):** delivers **3.6x to 16.4x per dollar** vs 1x RTX PRO 6000 Blackwell S ($12.5k anchor, $10k-$16.7k street) across every stage under strict end-to-end timing (beating RTX PRO 6000 raw on Blush RELION hook [`1.83x`], ClassRanker `B=64` & `B=256` [`1.29x` / `1.03x`], Topaz-Denoise [`1.15x`-`1.20x`], `Box-256 fp32` 2D FFT [`1.14x`], and all stock neural pipelines [`1.8x-9.8x`]), and beats `1x H100 SXM5` raw on MotionCor3 (`2.19x-2.56x` MRC and `2.09x-2.77x` real `.eer`), all 6 RELION `Class2D`/`Class3D`/`InitialModel`/`Refine3D` jobs (`1.13x-2.23x`), all 4 Blush sizes & hook (`2.37x-3.83x`), Topaz-Denoise (`2.17x-2.21x`), and ClassRanker `B=64`/`B=256` (`1.83x`/`1.55x`), for **3.75x to 38.3x per dollar vs 1x H100 PCIe ($25k)**.
- **Commercial-safe defaults** with standard RELION STAR, MRC2014, native Falcon 4 `.eer`, and TIFF support (no academic-only tools such as crYOLO or MotionCor2).

## Quick start

```bash
# 1. Install and inspect your host (reads sysfs only, never opens a card)
git clone https://github.com/moritztng/tt-cryo.git && cd tt-cryo
pip install -e . && tt-cryo doctor

# 2. Build patched RELION 5 (use --preset galaxy on a 32-chip Galaxy, or cpu-fixes without TT hardware)
#    The exact build and run behind the Galaxy Refine3D headline: integrations/relion/README.md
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

## Verified benchmarks vs NVIDIA RTX PRO 6000 Blackwell, H200, H100 & A100

All Blackhole runs sample active AICLK during compute (1256 to 1350 MHz, median 1350 MHz). NVIDIA
baselines run the same datasets with the best GPU settings (TF32, fp16/bf16, optimal batching, `-Serial 1`,
on-GPU pre/post, MPS). RELION on NVIDIA is stock RELION 5 plus two small fixes that only make the GPU
faster; TT-Cryo's own RELION host-speed patches run only on the Tenstorrent side. Comparisons match form factor to form factor:
**Server vs Server** compares 1x Blackhole Galaxy (32 chips, $110k) against 8x RTX PRO 6000 Blackwell S
($150k turnkey), 8x H200 SXM ($350k), 1x DGX H100 ($375k), and 1x DGX A100 ($175k); **Card vs Card /
Workstation** compares 1x Blackhole P150 (~$1,400) against 1x RTX PRO 6000 Blackwell S ($12.5k anchor,
$10k-$16.7k street) and 4-chip QuietBox 2 ($10k) against a 1x RTX PRO 6000 workstation ($17.5k) or
H100/A100 PCIe. See [`docs/benchmarks.md`](docs/benchmarks.md) for full tables, stock vs fair
baselines, raw JSON (`benchmarks/rtxpro6000/`, `benchmarks/h100/`, `benchmarks/a100/`), and repro scripts.

### Server vs server (1x Blackhole Galaxy vs 8-GPU NVIDIA servers)

| Workload | 1x Blackhole Galaxy (32 chips, $110k) | 8x RTX PRO 6000 S ($150k, Best Fair) | Galaxy vs 8x RTX PRO 6000 | Galaxy vs 8x H200 / DGX H100 / DGX A100 |
|---|---|---|---|---|
| **EMPIAR-10028 `Refine3D`** (measured full system, 105k ptcls, box 360; GPUs on stock RELION 5) | **11m 16s** (`675.8 s`, 3.24 Å) | **12m 27s** (`747.1 s`, 256T) / **13m 59s** (`838.8 s`, 64T) | **1.11x** raw, **1.51x/$** (**1.24x**, **1.69x/$** at 64T) | **2.44x-2.63x** raw (**7.8x-8.4x/$**) vs 8x H200 ($350k); **4.12x** (**6.55x/$**) vs DGX A100 |
| **RELION `ClassRanker v1.0`** (`B=64`, data-parallel*) | **7.81M cls/s** (244.2k/chip) | 1.52M cls/s (`fp16`) | **5.2x** raw, **7.0x/$** | **7.3x** raw, **24.9x/$** vs DGX H100 ($375k) |
| **MotionCor3 EMPIAR-10424 `.eer` `1x1`** (E2E `-Serial 1`, data-parallel*) | **92.9k mov/hr** (1.24 s/chip) | 30.5k mov/hr (0.945 s) | **3.0x** raw, **4.2x/$** | **11.1x** raw, **37.8x/$** vs DGX H100 CLI |
| **Topaz-Denoise `unet`** (`3838x3710`, E2E on-GPU `fp16`, data-parallel*) | **230.2 mic/s** (0.139 s/chip) | 50.0 mic/s (0.160 s) | **4.6x** raw, **6.3x/$** | **8.7x** raw, **29.6x/$** vs DGX H100 ($375k) |
| **Topaz `resnet8_u64` picking** (`s=4`, data-parallel*) | **18,215 mic/s** (569.2/chip) | 5,450 mic/s (`bf16`) | **3.3x** raw, **4.6x/$** | **3.2x** raw, **10.8x/$** vs DGX H100 ($375k) |
| **Blush 3D U-Net (`256^3`)** (E2E on-GPU `fp16`, data-parallel*) | **3,095 vol/min** (0.62 s/chip) | 1,882 (`on-GPU`) / 668 (`cpu_prep`) | **1.64x** raw, **2.2x/$** (`on-GPU`); **4.6x**, **6.3x/$** (`cpu_prep`) | **15.3x** raw, **52.2x/$** vs DGX H100 (`cpu_prep`) |

*\*Data-parallel server rows scale verified single-chip rates across independent micrographs, volumes, or classes (32 Blackhole chips vs 8 NVIDIA GPUs). Coupled MPI jobs (`Refine3D`) are never linearly extrapolated: the EMPIAR-10028 row above compares full measured 32-chip Galaxy vs 8-GPU server runs.*

### Single-card & workstation (1x Blackhole vs 1x RTX PRO 6000 Blackwell S, H100, A100)

| Workload (Strict E2E Timing) | 1x Blackhole (P150 ~$1.4k / QB2) | Best Fair 1x RTX PRO 6000 S ($12.5k card) | Best Fair 1x H100 SXM5 | Card Perf/$ vs RTX PRO 6000 S (P150) | Raw & PCIe Perf/$ vs H100 ($25k) |
|---|---|---|---|---|---|
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **244.2k / 334.6k cls/s** | 189.5k / 324.6k (`fp16`) | 133.7k / 215.4k | **1.29x / 1.03x** raw (**11.5x / 9.2x/$**) | **1.83x / 1.55x** raw (**18.3x / 15.5x/$**) |
| **MotionCor3 EMPIAR-10424 `.eer`** (`1x1` / `5x5`) | **1.24 s / 1.63 s** | 0.95 s / 1.03 s (`-Serial 1`) | 3.44 s / 3.41 s (CLI) | **0.76x / 0.63x** raw (**6.8x / 5.6x/$**) | **2.77x / 2.09x** raw (**27.7x / 20.9x/$**) |
| **MotionCor3 `40x4096^2` MRC** (`1x1` / `5x5`) | **1.19 s / 1.44 s** | 0.67 s / 0.79 s (int); 1.13 / 1.78 s (CLI) | 3.06 s / 3.16 s (CUDA) | **0.56x / 0.55x** int (**5.0x / 4.9x/$**) | **2.56x / 2.19x** raw (**25.6x / 21.9x/$**) |
| **Topaz-Denoise `unet`** (`3838x3710`) | **0.139 s** | 0.160 s (on-GPU `fp16`) | 0.302 s (`fp16` full) | **1.15x** raw (**10.3x/$**) | **2.17x** raw (**21.7x/$**) |
| **Topaz `resnet8_u64` picking** (`s=4` / `s=8`) | **569.2 / 233.5 mic/s** | 681.3 / 277.9 mic/s | 718.7 / 325.2 mic/s | **0.84x / 0.84x** raw (**7.5x / 7.5x/$**) | **0.79x / 0.72x** raw (**7.9x / 7.2x/$**) |
| **Blush RELION hook** (`182^3`, EMPIAR-11807) | **0.66 s** | 1.22 s (stock hook) | 2.31 s (stock hook) | **1.83x** raw (**16.4x/$**) | **3.48x** raw (**34.8x/$**) |
| **Blush 3D U-Net `256^3`** (E2E) | **0.62 s** | 0.255 s (on-GPU); 0.719 s (`cpu_prep`) | 2.37 s (`B=16`) | **0.41x** on-GPU (**3.7x/$**); **1.16x** `cpu_prep` (**10.4x/$**) | **3.83x** raw (**38.3x/$**) |
| **RELION `Class2D` EM / VDAM** (256 px, 1k ptcls) | **6.52 s / 12.14 s** | n/a | 9.35 s / 21.10 s | n/a | **1.43x / 1.74x** raw (**14.3x / 17.4x/$**) |
| **RELION `Class3D`** (`K=3`, 40 Å / 15 Å) | **9.63 s / 13.55 s** | n/a | 11.57 s / 16.88 s | n/a | **1.20x / 1.25x** raw (**12.0x / 12.5x/$**) |

<details>
<summary>More single-chip benchmarks (InitialModel, Refine3D MPI, Blush box-size sweep, ClassRanker, Polish &amp; CTF-Refine, Box-256 2D FFT)</summary>

| Workload | 1x Blackhole ($2,500/chip) | 1x H100 SXM5 Fair | 1x A100 SXM4 Fair (or CPU) | Speedup (Raw / PCIe $) | Parity |
|---|---|---|---|---|---|
| **RELION `InitialModel` VDAM** (64 px, 500 ptcls) | **12.17 s** | 13.79 s | 44.64 s (A100) | **1.13x** raw (**11.3x/$**) vs H100; **3.67x** raw (**14.7x/$**) vs A100 | Map Pearson 1.0000, FSC (>15 Å) 1.0000 |
| **RELION `Refine3D` MPI** (64 px, 500 ptcls) | **9.38 s** | 20.94 s | 41.86 s (A100) | **2.23x** raw (**22.3x/$**) vs H100; **4.46x** raw (**17.9x/$**) vs A100 | Full/half Pearson 1.0000, 8.71 Å |
| **Blush 3D U-Net** (`128^3` / `192^3` / `256^3` / `360^3`) | **0.060 / 0.25 / 0.62 / 1.90 s** (E2E) | 0.16 / 0.68 / 2.37 / 4.52 s (`B=16`, E2E) | 0.43 / 0.82 / 2.50 / 6.53 s (`fp16 B=16`, E2E) | **2.37x-3.83x** raw (**23.7x-38.3x/$**) vs H100; **3.28x-7.30x** raw (**13.1x-29.2x/$**) vs A100 | PCC >= 0.9994, FSC >= 0.9992, 0 NaNs |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **244,154 / 334,570 cls/s** | 133,686 / 215,359 cls/s | 67,955 / 139,125 cls/s | **1.83x / 1.55x** raw (**18.3x / 15.5x/$**) vs H100; **3.59x / 2.40x** raw (**14.4x / 9.6x/$**) vs A100 | PCC 0.999947, 100% selection match |
| **Bayesian Polishing** (`box 128` / `256`, 40 fr) | **28,854 / 13,729 fr/s** | 761 fr/s (224-core Xeon) | 870 / 274 fr/s (16-core CPU) | **37.9x** vs H100 host CPU; **33.2x / 50.1x** vs 16-core CPU | Shift RMS 0.00037 / 0.00035 px, PCC 0.999999 |
| **CTF Refinement** (`box 256`, defocus / all 4) | **3,933 / 2,704 ptcl/s** | 113 / 64 ptcl/s (224-core Xeon) | 174 / 101 ptcl/s (16-core CPU) | **34.9x / 42.4x** vs H100 host CPU; **22.6x / 26.8x** vs 16-core CPU | Defocus RMS 0.0150 Å, 0 NaNs |
| **Box-256 2D FFT** (on-device C2C) | **794.0k img/s** | 2,113.4k img/s (`fp16`) | 1,064.7k img/s (`fp16`) | **0.38x** raw (**3.75x/$** vs H100 PCIe; **5.12x/$** Galaxy vs DGX H100) | Rel L2 7.0e-3 vs `numpy.fft` (0.0000 Å FSC shift) |

</details>

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md): workstation (QuietBox 2) and 32-chip Galaxy setup
- [`docs/live-streaming.md`](docs/live-streaming.md): microscope-side streaming (`tt-cryo live`) and web QC dashboard
- [`docs/benchmarks.md`](docs/benchmarks.md): full RTX PRO 6000 Blackwell, H200, H100, and A100 vs Blackhole tables, matched pricing, AICLK protocol, and repro scripts
- [`docs/relion-engine.md`](docs/relion-engine.md): `Class2D`, `Class3D`, `InitialModel`, and `Refine3D` on Tenstorrent
- [`docs/blush.md`](docs/blush.md): Blush 3D U-Net regularization and 88 kDa small-particle validation
- [`docs/polish-ctf.md`](docs/polish-ctf.md): Tenstorrent Bayesian Polishing and CTF Refinement usage, parity, and throughput
- [`docs/picking-denoising.md`](docs/picking-denoising.md): Topaz, Topaz-Denoise, and ClassRanker on Tenstorrent
- [`docs/architecture.md`](docs/architecture.md): package layout, STAR/MRC data flow, and license boundaries
- [`docs/resident-estep.md`](docs/resident-estep.md) and [`docs/particle-prep.md`](docs/particle-prep.md): resident E-step and particle preparation internals

## Using with AI agents

`tt-cryo` is built for both scientists and AI agents. Every command supports `--json` (uniform
envelope on success and error paths), `--dry-run` on every command that writes or runs something, deterministic exit codes (`0`, `2`, `3`, `4`, `5`, `6`),
structured `qc_verdict` and `next_actions`, and idempotent receipt-based `run --resume`.

```bash
tt-cryo schema --json        # discover all commands, flags, I/O contracts, and exit codes
tt-cryo doctor --json        # host + Blackhole AICLK preflight without opening a card
tt-cryo info --json          # version, presets, pipeline stages and headline benchmarks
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

- `tt_cryo/` and `tt_relion/` (core package, CLI, `io/`, `preprocess/`, `pipeline/`, `pick/`, `polish/`, `refine/`, `primitives/*.py`, and original device kernels under `pick/kernels/`, `preprocess/kernels/`, `polish/kernels/`, `refine/kernels/`): **MIT** (`LICENSE`)
- `tt_cryo/primitives/kernels/fft2d/`: **Apache-2.0** (Tenstorrent Metalium-derived 2D FFT kernels)
- `integrations/relion/`: **GPL-2.0** (RELION 5 patches and `src_acc_tt/` bridge, isolated under `integrations/relion/LICENSE`)
- Upstream Topaz, Topaz-Denoise, and ClassRanker weights: **GPL-3.0** (downloaded on demand with SHA-256 verification)
