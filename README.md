```text
████████╗████████╗        ███╗   ███╗██╗ ██████╗██████╗  ██████╗ ███████╗ ██████╗ ██████╗ ██████╗ ██╗   ██╗
╚══██╔══╝╚══██╔══╝        ████╗ ████║██║██╔════╝██╔══██╗██╔═══██╗██╔════╝██╔════╝██╔═══██╗██╔══██╗╚██╗ ██╔╝
   ██║      ██║    █████╗ ██╔████╔██║██║██║     ██████╔╝██║   ██║███████╗██║     ██║   ██║██████╔╝ ╚████╔╝
   ██║      ██║    ╚════╝ ██║╚██╔╝██║██║██║     ██╔══██╗██║   ██║╚════██║██║     ██║   ██║██╔═══╝   ╚██╔╝
   ██║      ██║           ██║ ╚═╝ ██║██║╚██████╗██║  ██║╚██████╔╝███████║╚██████╗╚██████╔╝██║        ██║
   ╚═╝      ╚═╝           ╚═╝     ╚═╝╚═╝ ╚═════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝ ╚═════╝ ╚═════╝ ╚═╝        ╚═╝
```

Zero-NVIDIA, commercial-safe cryo-EM single-particle analysis on Tenstorrent Blackhole. Run motion
correction, denoising, particle picking, 2D/3D classification, ab-initio modeling, Blush 3D
regularization, gold-standard 3D auto-refinement, CTF refinement, Bayesian polishing, and
microscope-side live QC through one RELION STAR-native CLI.

- **2.08x faster, 3.31x per dollar vs 8x NVIDIA A100** on full EMPIAR-10028 80S ribosome `Refine3D` (22m 18s on 1x Blackhole Galaxy vs 46m 23s on 8x A100, 3.24 Å masked).
- **1.77x to 2.65x faster raw vs 1x NVIDIA A100** on RELION 5 `Class2D` (EM/VDAM) and `Class3D` on a single Blackhole chip.
- **Commercial-safe defaults** with standard RELION STAR and MRC2014 files (no academic-only tools such as crYOLO or MotionCor2).

## Quick start

```bash
# 1. Install and inspect your host (reads sysfs only, never opens a card)
git clone https://github.com/moritztng/tt-microscopy.git && cd tt-microscopy
pip install -e . && tt-microscopy doctor

# 2. Build patched RELION 5 (use --preset galaxy on a 32-chip Galaxy, or cpu-fixes without TT hardware)
tt-microscopy build-relion --preset standard --out ./relion-build

# 3. Preview a full STAR-native pipeline, or start microscope-side live streaming + web QC
tt-microscopy run --i movies.star --o spa_run/ --preset workstation --blush --dry-run
tt-microscopy live --watch /data/krios/session_01 --out /data/live/session_01 --devices 0,1,2,3 --port 8765
```

<details>
<summary>Stage-by-stage CLI commands (denoise, pick, classify2d, rank, refine with Blush)</summary>

```bash
# Motion correction, denoising, and particle picking on Blackhole card 0
tt-microscopy motioncorr --i movies.star --o MotionCorr/job001 --backend blackhole --chip 0
tt-microscopy denoise --micrographs micrographs.star --out Denoise/job003 --chip 0
tt-microscopy pick --micrographs Denoise/job003 --out Pick/job004 --chip 0

# 2D classification, automated class curation, and 3D auto-refinement with Blush
tt-microscopy classify2d --preset workstation --vdam --threads 16 -- \
  --i particles.star --o Class2D/job006/run --K 50 --particle_diameter 200 --iter 200
tt-microscopy rank --optimiser Class2D/job006 --out Select/job007 --chip 0
tt-microscopy refine --preset workstation --ranks 3 --threads 16 --blush -- \
  --i Select/job007/particles.star --ref initial.mrc --o Refine3D/job010/run \
  --auto_refine --split_random_halves
```

</details>

## Pipeline stages

Every stage exchanges standard RELION STAR and MRC2014 files.

| Stage | Command | Accelerator | Implementation / Model | License |
|---|---|---|---|---|
| Motion Correction | `tt-microscopy motioncorr` | Blackhole / CPU | MotionCor3-compatible patch alignment + dose weighting | MIT |
| Preprocess | `tt-microscopy preprocess` | Blackhole / CPU | MotionCorr, CTFFIND5/4, Particle Extract | MIT / GPL-2.0 / Janelia |
| Denoise | `tt-microscopy denoise` | Blackhole (`ttnn`) | Topaz-Denoise 2D U-Net (`unet`, `unet-small`) | MIT port / GPL-3.0 weights |
| Pick | `tt-microscopy pick` | Blackhole (`ttnn`) | Topaz ResNet8 (`resnet8_u64`, `resnet8_u32`) | MIT port / GPL-3.0 weights |
| 2D Classification | `tt-microscopy classify2d` | Blackhole (`src/acc/tt`) | RELION 5 `Class2D` (EM / VDAM) | GPL-2.0 overlay |
| 2D Class Curation | `tt-microscopy rank` | Blackhole (`ttnn`) | RELION `ClassRanker v1.0` | MIT port / GPL-3.0 weights |
| Ab-initio 3D | `tt-microscopy init-model` | Blackhole (`src/acc/tt`) | RELION 5 `InitialModel` (VDAM) | GPL-2.0 overlay |
| 3D Classification | `tt-microscopy classify3d` | Blackhole (`src/acc/tt`) | RELION 5 `Class3D` (multi-class / decoy) | GPL-2.0 overlay |
| 3D Auto-Refine | `tt-microscopy refine` | Blackhole (`src/acc/tt`) | RELION 5 `Refine3D` (optional `--blush`) | GPL-2.0 overlay |
| Map Regularization | `tt-microscopy blush` | Blackhole (`ttnn`) | RELION 5 Blush 3D U-Net (`v1.0`) | MIT |
| CTF Refinement | `tt-microscopy ctf-refine` | Blackhole (`ttnn`) / CPU | Per-particle defocus, beam tilt, aberrations, aniso mag | MIT |
| Bayesian Polishing | `tt-microscopy polish` | Blackhole (`ttnn`) / CPU | Spatial-temporal GP motion refinement + dose weighting | MIT |
| Live Streaming & QC | `tt-microscopy live` | QuietBox 2 (4x BH) | On-the-fly streaming loop + local web QC dashboard | MIT |
| Unified Pipeline | `tt-microscopy run` | CPU + Blackhole | STAR-native runner (`--stages`, `--resume`) | MIT |

## Verified benchmarks vs NVIDIA A100

All Blackhole runs sample active AICLK during compute (1256 to 1350 MHz, median 1350 MHz). NVIDIA
baselines run the same datasets, RELION CPU patches, and best fair GPU settings (TF32, fp16/bf16,
optimal batching). Per-dollar ratios compare DGX A100 ($175k, $21,875/GPU) to QuietBox 2 ($15k,
$3,750/chip) and Galaxy ($110k). See [`docs/benchmarks.md`](docs/benchmarks.md) for PCIe pricing,
stock vs fair baselines, raw JSON, and reproduction scripts.

| Workload | Blackhole | Best Fair A100 SXM4 | vs Best Fair A100 | Parity |
|---|---|---|---|---|
| **EMPIAR-10028 `Refine3D`** (105k ptcls, box 360) | **1,338 s** (32x Galaxy) | 2,782.7 s (8x A100) | **2.08x** raw, **3.31x/$** | 3.24 Å masked (within GPU seed band) |
| **RELION `Class2D` EM** (`K=50`, 256 px, 1k ptcls) | **10.65 s** (1x chip) | 18.84 s (1x A100) | **1.77x** raw, **10.3x/$** | Agreement 1.0000, corr 1.0000 |
| **RELION `Class2D` VDAM** (`K=50`, 256 px, 1k ptcls) | **17.77 s** (1x chip) | 47.11 s (1x A100) | **2.65x** raw, **15.5x/$** | Agreement 1.0000, corr 1.0000 |
| **RELION `Class3D`** (`K=3`, 256 px, 40 Å / 15 Å) | **10.55 s / 14.27 s** (1x chip) | 22.87 s / 32.07 s (1x A100) | **2.17x / 2.25x** raw, **12.6x / 13.1x/$** | Agreement 1.0000, Pearson 1.0000 |
| **Blush RELION hook** (EMPIAR-11807 88 kDa, `182^3`) | **1.75 s** (1x chip) | 2.33 s (1x A100 hook) | **1.33x** raw, **7.77x/$** | Recovers **3.007 Å** under 1.5x noise, 0 NaNs |
| **Topaz-Denoise `unet`** (`3838x3710` micrograph) | **0.403 s** (1x chip; 0.390 s iso) | 0.373 s (`fp16` full; 1.864 s stock) | **4.63x** vs stock, **5.40x/$** vs fair | PCC 0.999978, PSNR 62.45 dB |
| **Topaz `resnet8_u64` picking** (`s=4` / `s=8`) | **218.8 / 72.6 mic/s** (1x chip) | 312.4 / 132.4 mic/s (`B=8`) | **3.12x / 3.17x** vs stock, **4.09x / 3.20x/$** vs fair | PCC 0.99990 / 0.99992, F1 0.990 / 0.996 |
| **MotionCor3** (`40x4096^2`, `1x1` / `5x5`) | **2.23 s / 2.62 s** (1x chip) | 6,456 / 5,500 mov/hr on 4-chip QB2 | **5.19x / 3.89x** vs CPU | Shift RMS **0.0035 / 0.0015 px**, PCC 0.999997 |

<details>
<summary>More benchmarks (InitialModel, Blush box-size sweep, ClassRanker, Polish &amp; CTF-Refine, Box-256 2D FFT)</summary>

| Workload | 1x Blackhole | Reference (1x A100 Fair or 16-Core CPU) | Speedup | Parity |
|---|---|---|---|---|
| **RELION `InitialModel` VDAM** (64 px, 500 ptcls, 20 iters) | **34.42 s** | 44.64 s (1x A100) | **1.30x** raw, **7.57x/$** | Map Pearson 1.0000, FSC (>15 A) 1.0000 |
| **Blush 3D U-Net** (`128^3` / `256^3` / `360^3`) | **0.22 s / 2.34 s / 7.28 s** | 0.43 / 2.50 / 6.53 s (`fp16 B=16`, stock 1.05 / 8.74 / 25.74 s) | **3.54x to 4.79x** vs stock, **1.07x to 1.96x** raw (`128^3`/`256^3`), **5.23x to 11.44x/$** vs fair | PCC >= 0.9991, FSC >= 0.9986, 0 NaNs |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **51,955 / 80,946 cls/s** | 67,955 (`B=64`) / 139,125 (`B=256`) (1x A100) | **4.46x/$** (`B=64`), **3.39x/$** (`B=256`) | PCC 0.999655, 100% selection match |
| **Bayesian Polishing** (`box 128` / `256`, 40 fr) | **18,115 / 6,110 fr/s** | 870 / 274 fr/s (16-core CPU) | **20.83x / 22.28x** vs 16-core CPU | Shift RMS 0.00045 / 0.00078 px, PCC 0.999999 |
| **CTF Refinement** (`box 256`, defocus / all 4 modes) | **2,064 / 1,330 ptcl/s** | 174 / 101 ptcl/s (16-core CPU) | **11.84x / 13.19x** vs 16-core CPU | Defocus RMS 0.00130 A, 0 NaNs |
| **Box-256 2D FFT** (on-device C2C) | **556.9k img/s** (p300c) | 628.9k (fp32) / 1,064.7k (fp16) (1x A100) | 0.52x raw, **3.05x/$** | Rel L2 7.0e-3 vs `numpy.fft` (0.0000 Å FSC shift) |

</details>

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md): workstation (QuietBox 2) and 32-chip Galaxy setup
- [`docs/live-streaming.md`](docs/live-streaming.md): microscope-side streaming (`tt-microscopy live`) and web QC dashboard
- [`docs/benchmarks.md`](docs/benchmarks.md): full A100 vs Blackhole tables, PCIe pricing, AICLK protocol, and repro scripts
- [`docs/relion-engine.md`](docs/relion-engine.md): `Class2D`, `Class3D`, `InitialModel`, and `Refine3D` on Blackhole
- [`docs/blush.md`](docs/blush.md): Blush 3D U-Net regularization and 88 kDa small-particle validation
- [`docs/polish-ctf.md`](docs/polish-ctf.md): Blackhole Bayesian Polishing and CTF Refinement usage, parity, and throughput
- [`docs/picking-denoising.md`](docs/picking-denoising.md): Topaz, Topaz-Denoise, and ClassRanker on Blackhole
- [`docs/architecture.md`](docs/architecture.md): package layout, STAR/MRC data flow, and license boundaries
- [`docs/resident-estep.md`](docs/resident-estep.md) and [`docs/particle-prep.md`](docs/particle-prep.md): resident E-step and particle preparation internals

## Using with AI agents

`tt-microscopy` is built for both scientists and AI agents. Every command supports `--json` (uniform
envelope on success and error paths), `--dry-run`, deterministic exit codes (`0`, `2`, `3`, `4`, `5`, `6`),
structured `qc_verdict` and `next_actions`, and idempotent receipt-based `run --resume`.

```bash
tt-microscopy schema --json        # discover all commands, flags, I/O contracts, and exit codes
tt-microscopy doctor --json        # host + Blackhole AICLK preflight without opening a card
```

Read [`AGENTS.md`](AGENTS.md) for the full CLI and live HTTP API contract (`/api/qc-verdict`,
`/api/classes?include_images=0`), or install [`skills/tt-microscopy/SKILL.md`](skills/tt-microscopy/SKILL.md).

<details>
<summary>Standalone RELION 5 CPU speed patches, tests, and migration from <code>tt-relion</code></summary>

### Standalone RELION 5 CPU speed fixes (no Tenstorrent hardware required)

Build with `tt-microscopy build-relion --preset cpu-fixes --out ./relion-cpu-build` to apply three
verified patches from [`integrations/relion/`](integrations/relion/) on any CPU or GPU host:

- `relion5-coarse-blocking.patch`: fixes a modulo bug in `src/acc/acc_helper_functions_impl.h` (2.99x faster coarse pass, bit-identical output).
- `relion5-nonzeroprob.patch`: caches per-sampling constants in `HealpixSampling::selectOrientationsWithNonZeroPriorProbability` (54x faster for that call).
- `relion5-mpi-block.patch`: caps MPI P2P blocks at 1 GiB so box-360 `--pad 2` jobs (>4 GiB) do not truncate half 2.

### Running the tests

```bash
pip install -e '.[torch,dev]'
pytest tests/                                                        # host only, never opens a card
TT_RUN_DEVICE_TESTS=1 pytest tests/test_blush.py                     # live Blackhole Blush parity
TT_MICROSCOPY_DEVICE_TESTS=1 pytest tests/test_pick_denoise_rank.py  # live pick/denoise/rank parity
pytest tests/test_fft2d.py --chip 0                                  # live Blackhole 2D FFT parity
```

### Migration from `tt-relion`

`moritztng/tt-relion` was renamed to `moritztng/tt-microscopy`. The `tt_relion` compatibility
package and `tt-relion` console alias remain available so existing scripts keep working.

</details>

## License

- `tt_microscopy/` (core package, CLI, `io/`, `preprocess/`, `pipeline/`, `pick/`, `polish/`, `refine/*.py`, `primitives/*.py`): **MIT**
- `tt_microscopy/primitives/kernels/`: **Apache-2.0**
- `integrations/relion/`: **GPL-2.0** (RELION 5 patches and `src_acc_tt/` bridge)
- Upstream Topaz, Topaz-Denoise, and ClassRanker weights: **GPL-3.0** (downloaded on demand with SHA-256 verification)
