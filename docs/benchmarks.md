# Benchmarks and Measurement Protocol

Every performance number in `tt-microscopy` follows two rules:

1. **Clock discipline**: Blackhole throughput scales linearly with AICLK. Every timed run samples `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during active compute and reports min/median/max MHz. Measurements below 1200 MHz are rejected as clock-throttling artifacts.
2. **Fair baselines**: GPU and CPU baselines run the same dataset, protocol, and CPU speed patches, tuned to their best configuration. Numbers where Tenstorrent is currently slower than CPU or GPU are published as-is alongside the measured bottleneck.

## 1. 3D Auto-Refinement: EMPIAR-10028 (80S Ribosome, 105,247 particles, box 360)

Measured on one 32-chip Tenstorrent Blackhole Galaxy versus a tuned 8x NVIDIA A100 SXM4 server (both running RELION 5.0 with the same CPU speed patches). Full logs and per-iteration timings live in [`results/full5/README.md`](../results/full5/README.md).

| System | Config | Wall time | Speedup | Per dollar | Masked resolution | Active AICLK |
|---|---|---:|---:|---:|---:|---|
| 1x Tenstorrent Blackhole Galaxy (32 chips) | 9 ranks, 4 chips/rank, `--j 288 --pool 12` | **1,338 s** (22m 18s) | **2.08x** vs 8x A100 | **3.31x** vs DGX A100 | **3.2376 A** (FSC worst shell 0.9975) | 1318 to 1350 MHz (med 1350) |
| 8x NVIDIA A100 SXM4 | 17 ranks, `--j 11 --pool 100`, MPS on, CPU patches | 2,782.7 s (46m 23s) | 1.00x | 1.00x | 3.2266 to 3.2704 A (seed band) | — |
| 1x NVIDIA A100 SXM4 | Tuned single-GPU RELION 5.0 | 8,180 s (2h 16m) | 0.34x (6.12x slower than Galaxy) | — | 3.24 A | — |

**Pricing and energy assumptions:** $110,000 Galaxy Blackhole list price versus $175,000 DGX A100 assumed price (NVIDIA does not publish list pricing). 8x A100 drew 507.3 W measured GPU power (0.39 kWh GPU-only); Galaxy Blackhole is rated at 8 to 10 kW system average (3.0 to 3.7 kWh system energy over 1,338 s).

## 2. RELION-5 Classification & InitialModel (Single Blackhole Card vs 16-Core CPU)

Measured on one Blackhole p300c card (`TT_RELION_BATCH_WAIT_MS=2`, warm kernel cache) versus unpatched RELION 5.0 (`--j 16 --cpu`) on the same AMD EPYC host.

| Job | Dataset / Size | 1x Blackhole | 16-core CPU | Ratio | Parity vs CPU | Active AICLK |
|---|---|---:|---:|---:|---|---|
| `Class3D` (`K=3`, 40 A) | 256 px, 200 ptcls, 2 iters | **16.88 s** (`dev=6.76 s`) | 21.74 s | **1.29x** | Agreement 1.0000, map Pearson 1.0000 | 1325 to 1350 MHz |
| `Class3D` (`K=3`, 15 A) | 256 px, 400 ptcls, 3 iters | **36.39 s** (`dev=22.96 s`) | 40.30 s | **1.11x** | Agreement 1.0000, map Pearson >= 0.99989 | 1331 to 1350 MHz |
| `Refine3D` MPI (`-np 3`) | 64 px tutorial, 500 ptcls | **39.01 s** (`dev=21.89 s`) | 52.33 s | **1.34x** | Half-map Pearson 1.0000, FSC 1.0000 | 1337 to 1350 MHz |
| `Class2D` EM (`K=50`, batched) | 256 px, 200 ptcls, 2 iters (1x BH Galaxy chip) | **11.24 s** (`ttb=2.08 s`, 32 batches) | 7.08 s | 4.48x vs unbatched (0.63x wall incl. ~7.5 s init) | Agreement 1.0000, weighted corr 1.0000 | 1331 to 1350 MHz |
| `Class2D` EM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 2 iters (1x BH Galaxy chip) | **25.69 s** (`ttb=6.23 s`, 186 batches) | 23.48 s | 1.14x marginal/ptcl (0.91x wall incl. init) | Agreement 1.0000, weighted corr 1.0000 | 1331 to 1350 MHz |
| `Class2D` VDAM (`K=10`) | 64 px tutorial, 500 ptcls, 10 iters | Verified parity | Reference | — | Agreement 1.0000, psi MAD 0.0 deg | 1343 to 1350 MHz |
| `InitialModel` VDAM | 64 px tutorial, 500 ptcls, 20 iters | Verified parity | Reference | — | Map Pearson 1.0000, FSC (>15 A) 1.0000 | 1350 MHz med |

Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default) collapses all `K` classes per particle into one `[K * O_psi, P]` device call and keeps tiny 2D fine calls (`significant_num * image_size < 2e6`) on CPU, cutting `Class2D` device batches from 3,185 to 32 (4.48x faster than unbatched 50.36 s on the same host). Remaining wall time on short runs is one-time device startup (~7.5 s) plus host M-step/backprojection.

## 3. Blush 3D U-Net Regularization & Small-Particle (<100 kDa) Validation

Measured on EMPIAR-11807 / EMD-17754 (88 kDa Human CAK-CT7030 kinase, `strides=32`) on one Blackhole card (`benchmarks/blush/results_qb2.json` and `benchmarks/empiar_11807/results_qb2.json`).

| Box / Test | Blocks | 1x Blackhole | CPU baseline | Volume PCC | FSC mean | Active AICLK |
|---|---:|---:|---:|---:|---:|---|
| 128^3 | 27 | 3.37 s (115.6 ms/blk) | 3.34 s | 0.999922 | 0.999848 | 1268 to 1350 MHz |
| 192^3 | 117 | 14.46 s (116.4 ms/blk) | 17.86 s | 0.999843 | 0.999845 | 1287 to 1350 MHz |
| 256^3 | 287 | 35.16 s (114.9 ms/blk) | 31.25 s | 0.999527 | 0.999281 | 1306 to 1350 MHz |
| 360^3 (non-32) | 913 | 115.30 s (117.4 ms/blk) | 0.86 s/blk ref | 0.999945 | 0.999948 | 1287 to 1350 MHz |
| EMPIAR-11807 88 kDa native (`182^3`) | 81 | 8.21 s | Reference | 0.999934 / 0.999940 | 0.9996 | 1337 to 1350 MHz |
| EMPIAR-11807 low-SNR stress (1.5x noise) | 81 | Recovers 8.33 A -> **3.007 A** | **3.007 A** (PyTorch fp32) | 0.999843 / 0.999848 | 0.9998 | 1300 to 1350 MHz |

The table above reflects the initial port (~115 ms/block). Subsequent `InstanceNorm3d` parallelization, two-pass `ttnn.max_pool2d`, 2D-flattened trilinear upsampling, and wide-row H2D/D2H transfers cut per-block latency in interleaved A/B on a single Blackhole Galaxy chip (AICLK 1343 to 1350 MHz, median 1350 MHz) to **37.44 ms/block** (**3.03x** faster than 113.56 ms/block, PCC 0.999935 vs PyTorch fp32). See `docs/blush.md`.

## 4. Picking, Denoising, and 2D Class Ranking (Single Blackhole Card)

Measured on real RELION 5.0 tutorial micrographs (`3838x3710`) and 2D class averages (`results/pick_denoise_rank_qb2.json`).

| Model | Mode | Parity vs PyTorch fp32 | 1x Blackhole | CPU baseline | Speedup vs CPU | Active AICLK |
|---|---|---|---:|---:|---:|---|
| Topaz `resnet8_u64` | Strided (`scale=4`) | PCC 0.999990, F1 0.9980 | **30.48 mic/s** | 1.27 mic/s | **23.9x** | 1331 to 1350 MHz |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`) | PCC 0.999993, F1 1.0000 | **6.44 mic/s** | 0.66 mic/s | **9.7x** | 1318 to 1350 MHz |
| Topaz-Denoise `unet` | Tiled `512+128` (`3838x3710`) | PCC 0.999997, 75.11 dB | **0.194 mic/s** (5.15 s) | 53.02 s (est) | **10.3x** | 1293 to 1350 MHz |
| Topaz-Denoise `unet-small` | Tiled `512+128` (`3838x3710`) | PCC 0.999997, 71.85 dB | **0.203 mic/s** (4.92 s) | 47.64 s (est) | **9.7x** | 1287 to 1350 MHz |
| RELION `ClassRanker v1.0` | `B=64` | PCC 0.999993, 100% match | **5,328.6 classes/s** | 2,620.8 classes/s | **2.03x** | 1350 MHz |

## 5. Box-256 2D FFT Primitive

- **Blackhole p300c (1 chip):** 556,900 images/s (1,760 images in 3.160 ms, AICLK 1343 to 1350 MHz, data on device).
- **Blackhole p150 (1 chip):** 616,078 images/s (16.2x faster than stock `ttnn` matmuls, 77% of measured DRAM bandwidth; AICLK not recorded).
- **Accuracy:** relative L2 error 7.0e-3 vs `numpy.fft.fft2` (bf16 storage, fp32 accumulation; 0.0000 A shift in simulated gold-standard FSC 0.143).
