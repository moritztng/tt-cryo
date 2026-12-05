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

Measured on one Blackhole p300c card (`workstation` preset with `OWN_DIRECT` fine-pass fusion and warm kernel cache) versus unpatched RELION 5.0 (`--j 16 --cpu`) on the same AMD EPYC host (interleaved A/B runs).

| Job | Dataset / Size | 1x Blackhole | 16-core CPU | Ratio | Parity vs CPU | Active AICLK |
|---|---|---:|---:|---:|---|---|
| `Class3D` (`K=3`, 40 A) | 256 px, 200 ptcls, 2 iters | **12.04 s** (`dev=3.78-3.86 s`) | 18.27 s | **1.52x** | Agreement 1.0000, map Pearson 1.0000 | 1343 to 1350 MHz |
| `Class3D` (`K=3`, 15 A) | 256 px, 400 ptcls, 3 iters | **19.37 s** (`dev=8.91-8.93 s`) | 35.04 s | **1.81x** | Agreement 1.0000, map Pearson >= 0.99989 | 1331 to 1350 MHz |
| `Refine3D` MPI (`-np 3`) | 64 px tutorial, 500 ptcls | **39.01 s** (`dev=21.89 s`) | 52.33 s | **1.34x** | Half-map Pearson 1.0000, FSC 1.0000 | 1337 to 1350 MHz |
| `Class2D` EM (`K=50`, 200 ptcls) | 256 px, 200 ptcls, 2 iters (1x BH Galaxy chip) | **8.89 s** (`dev=1.44-1.56 s`, 32 batches) | 6.96 s | 5.67x vs unbatched (0.78x wall incl. 1.3 s JIT) | Agreement 1.0000, weighted corr 1.0000 | 1343 to 1350 MHz |
| `Class2D` EM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 2 iters (1x BH Galaxy chip) | **20.61 s** (`dev=4.03-4.12 s`, 166 batches) | 23.47 s | **1.14x** end-to-end (**1.41x** steady-state/ptcl) | Agreement 1.0000, weighted corr 1.0000 | 1343 to 1350 MHz |
| `Class2D` VDAM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 10 iters (1x BH Galaxy chip) | **43.17 s** (`dev=9.88 s`, warm; 54.31 s cold) | 63.49 s | **1.47x** (1.17x cold) | Agreement 1.0000, psi MAD 0.0 deg, corr 1.0000 | 1331 to 1350 MHz |
| `Class2D` VDAM (`K=10`) | 64 px tutorial, 500 ptcls, 20 iters (1x BH Galaxy chip) | **8.29 s** (auto CPU below 5e7 work) | 8.09 s | 0.98x (was 21.57 s / 0.37x) | Agreement 1.0000, psi MAD 0.0 deg, corr 1.0000 | 1350 MHz |
| `InitialModel` VDAM | 64 px tutorial, 500 ptcls, 20 iters (1x BH Galaxy chip) | **56.67 s** (auto CPU below 5e7 work) | 56.39 s | 1.00x (was 97.31 s / 0.58x) | Map Pearson 1.0000, FSC (>15 A) 1.0000 | 1350 MHz |

Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default) collapses all `K` classes per particle into one `[K * O_psi, P]` device call, uses tight `{256, 384, 512}` row buckets, caps batch size to RELION's `--j` thread count, and overlaps `device_server` startup with RELION's pre-iteration CPU setup. Unified work-size gates (`TT_RELION_COARSE_MIN_WORK=50000000`, `TT_RELION_FINE_MIN_WORK=5000000`, set to `0` to force device) keep tiny low-resolution calls that fit in CPU L1/L2 cache on host threads while routing production 256 to 360 px iterations to Blackhole. For 3D candidate filtering, the compiled C `window_cut_fast` helper cuts candidate post-processing (`rd_post_s`) by 2.63x (10.62 to 4.04 s on 168.75M candidates, bit-exact). On 256 px `Class2D`, Blackhole reaches 1.14x end-to-end (1.41x steady-state) on EM and 1.47x end-to-end on VDAM, while tiny 64 px tutorial VDAM jobs match 16-core CPU out of the box under `--preset workstation`.

## 3. Blush 3D U-Net Regularization & Small-Particle (<100 kDa) Validation

Measured on EMPIAR-11807 / EMD-17754 (88 kDa Human CAK-CT7030 kinase, `strides=32`) on one Blackhole chip (`benchmarks/blush/results_blackhole.json` and `benchmarks/empiar_11807/results_blackhole.json`).

| Box / Test | Blocks | 1x Blackhole | CPU baseline | Speedup | Volume PCC | FSC mean | Active AICLK |
|---|---:|---:|---:|---:|---:|---:|---|
| 128^3 | 27 | **1.36 s** (37.1 ms/blk) | 3.96 s (8-thr) | **2.91x** | 0.999917 | 0.999853 | 1350 MHz |
| 192^3 | 117 | **5.19 s** (37.1 ms/blk) | 13.27 s (8-thr) | **2.56x** | 0.999842 | 0.999813 | 1350 MHz |
| 256^3 | 287 | **12.67 s** (37.1 ms/blk) | 27.46 s (8-thr) | **2.17x** | 0.999527 | 0.999310 | 1343 to 1350 MHz |
| 360^3 (non-32) | 913 | **40.12 s** (37.2 ms/blk) | 0.72 s/1-blk ref | — | 0.999942 | 0.999948 | 1343 to 1350 MHz |
| EMPIAR-11807 88 kDa native (`182^3`) | 81 | **2.88 s** (2.35 s model) | 4.36 s (default CPU) | **1.52x** | 0.999932 / 0.999935 | 0.9995 | 1343 to 1350 MHz |
| EMPIAR-11807 low-SNR stress (1.5x noise) | 81 | Recovers 8.33 A -> **3.007 A** | **3.007 A** (PyTorch fp32) | — | 0.999854 / 0.999851 | 0.9998 | 1343 to 1350 MHz |
| RELION-5 `external_reconstruct.star` hook | 81 | **3.55 s** (`mode=refine`) | — | — | Verified E2E (0 NaNs) | — | 1350 MHz med |

Per-block latency is **37.1 ms/block** across 128^3 to 360^3 (**3.03x** faster than the initial ~115 ms/block port; `182^3` drops from 8.21 s to 2.88 s and `360^3` drops from 115.30 s to 40.12 s). See `docs/blush.md`.

## 4. Picking, Denoising, and 2D Class Ranking (Single Blackhole Card)

Measured on real RELION 5.0 tutorial micrographs (`3838x3710`) and 2D class averages (`results/pick_denoise_rank_qb2.json`).

| Model | Mode | Parity vs PyTorch fp32 | 1x Blackhole | CPU baseline | Speedup vs CPU | Active AICLK |
|---|---|---|---:|---:|---:|---|
| Topaz `resnet8_u64` | Strided (`scale=4`) | PCC 0.999990, F1 0.9980 | **40.27 mic/s** (24.8 ms) | 2.71 mic/s | **14.9x** | 1350 MHz |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`) | PCC 0.999993, F1 1.0000 | **8.44 mic/s** (118.4 ms) | 1.01 mic/s | **8.3x** | 1318 to 1350 MHz |
| Topaz-Denoise `unet` | Tiled `512+128` (`3838x3710`) | PCC 0.999997, 75.11 dB | **0.337 mic/s** (2.97 s) | 44.40 s (est) | **15.0x** | 1300 to 1350 MHz |
| Topaz-Denoise `unet-small` | Tiled `512+128` (`3838x3710`) | PCC 0.999997, 71.85 dB | **0.355 mic/s** (2.82 s) | 44.63 s (est) | **15.8x** | 1243 to 1350 MHz |
| RELION `ClassRanker v1.0` | `B=64` | PCC 0.999993, 100% match | **16,800.3 classes/s** (3.81 ms) | 3,513.0 classes/s | **4.78x** | 1343 to 1350 MHz |

## 5. Box-256 2D FFT Primitive

- **Blackhole p300c (1 chip):** 556,900 images/s (1,760 images in 3.160 ms, AICLK 1343 to 1350 MHz, data on device).
- **Blackhole p150 (1 chip):** 616,078 images/s (16.2x faster than stock `ttnn` matmuls, 77% of measured DRAM bandwidth; AICLK not recorded).
- **Accuracy:** relative L2 error 7.0e-3 vs `numpy.fft.fft2` (bf16 storage, fp32 accumulation; 0.0000 A shift in simulated gold-standard FSC 0.143).
