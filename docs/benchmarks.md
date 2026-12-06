# Benchmarks and Measurement Protocol

Every performance number in `tt-microscopy` follows two rules:

1. **Clock discipline**: Blackhole throughput scales linearly with AICLK. Every timed run samples `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during active compute and reports min/median/max MHz. Measurements below 1200 MHz are rejected as clock-throttling artifacts.
2. **Fair baselines**: GPU and CPU baselines run the same datasets, protocols, and RELION CPU speed patches, tuned to their best configuration. Every NVIDIA A100 comparison reports both stock upstream defaults and the fastest verified GPU configuration (TF32, fp16/bf16 autocast, optimal batching, full-frame vs tiled, and tuned RELION thread/pool flags). Where Tenstorrent currently trails A100, the number is published as-is alongside the measured bottleneck.

## Hardware and Pricing Assumptions

- **NVIDIA A100 reference**: 1x `NVIDIA A100-SXM4-40GB` (Driver 610.57.04, CUDA 12.4, cuDNN 9.1, PyTorch 2.5.1+cu124, active SM clock 1095 to 1410 MHz, 16-core AMD EPYC 7B12 host). Raw data and reproduction scripts live in [`benchmarks/a100/`](../benchmarks/a100/).
- **Tenstorrent Blackhole**: 1x Blackhole p300c (QuietBox 2) at verified active AICLK 1256 to 1350 MHz (median 1350 MHz), plus 32-chip Blackhole Galaxy for EMPIAR-10028 `Refine3D`.
- **Transparent per-dollar anchors** (NVIDIA does not publish official A100 list pricing, so both anchors are shown):
  - **System anchor (DGX A100 vs QuietBox 2 / Galaxy)**: DGX A100 8x SXM4 $175,000 ($21,875/GPU) vs QuietBox 2 4-chip $15,000 ($3,750/chip) = **5.83x** cost advantage per chip; 32-chip Galaxy $110,000 vs DGX A100 $175,000 = **1.59x** system cost advantage.
  - **Conservative PCIe anchor**: 1x A100 PCIe $10,000 vs QuietBox 2 per-chip $3,750 = **2.67x** cost advantage.

## Summary: Blackhole vs NVIDIA A100 SXM4

| Workload | 1x Blackhole | 1x A100 Stock | 1x A100 Best Fair | Raw vs Fair | Per-$ (DGX / QuietBox 2) | Per-$ (PCIe / QuietBox 2) |
|---|---:|---:|---:|---:|---:|---:|
| **EMPIAR-10028 `Refine3D`** (32x Galaxy vs 8x A100) | **1,338 s** | n/a | 2,782.7 s (1x: 8,180 s) | **2.08x** | **3.31x** | n/a |
| **RELION `Class2D` EM 1k** (`256 px, K=50, 2 it`) | **10.65 s** | 19.66 s | 18.84 s (`--j 16 --preread`) | **1.77x** | **10.32x** | **4.72x** |
| **RELION `Class2D` VDAM 1k** (`256 px, K=50, 10 it`) | **17.77 s** | 47.11 s | 47.11 s (`--j 4`) | **2.65x** | **15.46x** | **7.07x** |
| **RELION `Class3D` 40 A** (`256 px, K=3, 200 ptcls`) | **10.55 s** | 23.70 s | 22.87 s (`--j 16 --preread`) | **2.17x** | **12.65x** | **5.78x** |
| **RELION `Class3D` 15 A** (`256 px, K=3, 400 ptcls`) | **14.27 s** | 34.35 s | 32.07 s (`--j 16 --preread`) | **2.25x** | **13.11x** | **5.99x** |
| **RELION `InitialModel` VDAM** (`64 px, 500 ptcls`) | **34.42 s** | 44.64 s | 44.64 s (`--j 4`) | **1.30x** | **7.57x** | **3.46x** |
| **RELION `Refine3D` MPI** (`64 px`, 2x BH vs 1x A100) | **39.01 s** | 42.40 s | 41.86 s (`--j 8 --preread`) | **1.07x** | **3.13x** | **1.43x** |
| **Blush RELION hook `182^3`** (EMPIAR-11807 88 kDa) | **1.75 s** | 2.33 s | 2.33 s (stock hook) | **1.33x** | **7.77x** | **3.55x** |
| **Blush 3D U-Net `128^3`** (27 blk) | **0.22 s** | 1.05 s | 0.43 s (`fp16 B=16`) | **1.96x** (**4.79x** vs stock) | **11.44x** | **5.23x** |
| **Blush 3D U-Net `192^3`** (117 blk) | **0.93 s** | 3.29 s | 0.82 s (`fp16 B=16`) | 0.88x (**3.53x** vs stock) | **5.14x** | **2.35x** |
| **Blush 3D U-Net `256^3`** (287 blk) | **2.34 s** | 8.74 s | 2.50 s (`fp16 B=16`) | **1.07x** (**3.74x** vs stock) | **6.24x** | **2.85x** |
| **Blush 3D U-Net `360^3`** (913 blk) | **7.28 s** | 25.74 s | 6.53 s (`fp16 B=16`) | 0.90x (**3.54x** vs stock) | **5.23x** | **2.39x** |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **51,955 / 80,946 cls/s** | 52,133 cls/s (`B=64`) | 67,955 (`B=64`) / 139,125 (`B=256`) | 0.76x (`B=64`) / 0.58x (`B=256`) | **4.46x** (`B=64`) / **3.39x** (`B=256`) | **2.04x** (`B=64`) / **1.55x** (`B=256`) |
| **Topaz-Denoise `unet`** (`3838x3710`) | **0.403 s** (`1280+96` tiled; `0.390 s` iso) | 1.864 s (tiled) | 0.373 s (full-frame `fp16`) | 0.93x (**4.63x** vs stock) | **5.40x** | **2.47x** |
| **Topaz-Denoise `unet-small`** (`3838x3710`) | **0.379 s** (`1280+96` tiled; `0.375 s` iso) | 1.814 s (tiled) | 0.359 s (full-frame `fp16`) | 0.95x (**4.79x** vs stock) | **5.53x** | **2.53x** |
| **Topaz `resnet8_u64` strided `s=4`** | **218.83 mic/s** (`B=8`, `B=1`: 216.94) | 70.04 mic/s (`B=1`) | 312.43 mic/s (`fp16 B=8`) | 0.70x (**3.12x** vs stock) | **4.09x** | **1.87x** |
| **Topaz `resnet8_u64` dense `s=8`** | **72.59 mic/s** (13.78 ms) | 22.93 mic/s (`B=1`) | 132.43 mic/s (`bf16 B=8`) | 0.55x (**3.17x** vs stock) | **3.20x** | **1.46x** |
| **2D FFT box=256 C2C** (on-device) | **556.9k img/s** | 628.9k (fp32) | 1,064.7k (fp16) | 0.52x | **3.05x** | **1.39x** |

## 1. 3D Auto-Refinement: EMPIAR-10028 (80S Ribosome, 105,247 particles, box 360)

Measured on one 32-chip Tenstorrent Blackhole Galaxy versus a tuned 8x NVIDIA A100 SXM4 server (both running RELION 5.0 with the same CPU speed patches). Full logs and per-iteration timings live in [`results/full5/README.md`](../results/full5/README.md).

| System | Config | Wall time | Speedup | Per dollar | Masked resolution | Active AICLK |
|---|---|---:|---:|---:|---:|---|
| 1x Tenstorrent Blackhole Galaxy (32 chips) | 9 ranks, 4 chips/rank, `--j 288 --pool 12` | **1,338 s** (22m 18s) | **2.08x** vs 8x A100 | **3.31x** vs DGX A100 | **3.2376 A** (FSC worst shell 0.9975) | 1318 to 1350 MHz (med 1350) |
| 8x NVIDIA A100 SXM4 | 17 ranks, `--j 11 --pool 100`, MPS on, CPU patches | 2,782.7 s (46m 23s) | 1.00x | 1.00x | 3.2266 to 3.2704 A (seed band) | n/a |
| 1x NVIDIA A100 SXM4 | Tuned single-GPU RELION 5.0 | 8,180 s (2h 16m) | 0.34x (6.12x slower than Galaxy) | n/a | 3.24 A | n/a |

8x A100 drew 507.3 W measured GPU power (0.39 kWh GPU-only); Galaxy Blackhole is rated at 8 to 10 kW system average (3.0 to 3.7 kWh system energy over 1,338 s).

## 2. RELION-5 Classification & InitialModel (1x Blackhole vs 1x A100 SXM4 & 16-Core CPU)

Measured on one Blackhole p300c card (`workstation` preset with warm kernel cache; `results/relion_blackhole.json`), 1x NVIDIA A100 SXM4 (`benchmarks/a100/results_a100.json`, same RELION 5.0 SHA `7f45a711` and CPU patches), and unpatched 16-core CPU RELION 5.0 (`--j 16 --cpu`, or `--j 8 --cpu` for 64 px `InitialModel`).

| Job | Dataset / Size | 1x Blackhole | 1x A100 Best Fair | 16-Core CPU | vs A100 Raw | Parity vs CPU | Active AICLK |
|---|---|---:|---:|---:|---:|---|---|
| `Class2D` EM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 2 iters | **10.65 s** (`dev=0.55 s`) | 18.84 s | 31.33 s | **1.77x** | Agreement 1.0000, psi MAD 0.0 deg, corr 1.0000 | 1350 MHz |
| `Class2D` VDAM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 10 iters | **17.77 s** (`dev=1.61 s`) | 47.11 s | 98.40 s | **2.65x** | Agreement 1.0000, psi MAD 0.0 deg, corr 0.999999 | 1312 to 1350 MHz |
| `Class3D` (`K=3`, 40 A) | 256 px, 200 ptcls, 2 iters | **10.55 s** (`dev=1.41 s`) | 22.87 s | 20.13 s | **2.17x** | Agreement 1.0000, map Pearson 1.0000, FSC 1.0000 | 1331 to 1350 MHz |
| `Class3D` (`K=3`, 15 A) | 256 px, 400 ptcls, 3 iters | **14.27 s** (`dev=3.78 s`) | 32.07 s | 37.67 s | **2.25x** | Agreement 1.0000, map Pearson 1.0000, FSC 1.0000 | 1337 to 1350 MHz |
| `InitialModel` VDAM | 64 px tutorial, 500 ptcls, 20 iters | **34.42 s** (`dev=10.10 s`) | 44.64 s | 87.34 s | **1.30x** (**7.57x/$**) | Map Pearson 1.0000, FSC (>15 A) 1.0000 | 1325 to 1350 MHz |
| `Refine3D` MPI (`-np 3`) | 64 px tutorial, 500 ptcls | **39.01 s** (2 chips) | 41.86 s (1 GPU) | 52.33 s | **1.07x** | Half-map Pearson 1.0000, FSC 1.0000 | 1337 to 1350 MHz |

Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default) collapses all `K` classes per particle into one device call, pairs a compiled OpenMP C reference projector (`project_2d_multi_c`) with an on-chip shift-basis cache and blocked dense-output transpose, and uses `HiFi4` on the 2D multi-class path while keeping 3D coarse passes on Ozaki (`COARSE_HIFI4=0`) for exact 1.0000 map parity at 15 A. On 256 px `Class2D`, device compute is 5.2% of EM wall time (0.55 s / 10.65 s) and 9.1% of VDAM wall time (1.61 s / 17.77 s); remaining wall time is RELION host-side FFT, CTF, and back-projection.

## 3. Blush 3D U-Net Regularization & Small-Particle (<100 kDa) Validation

Measured on EMPIAR-11807 / EMD-17754 (88 kDa Human CAK-CT7030 kinase, `strides=32`) on one Blackhole chip (`benchmarks/blush/results_blackhole.json`, `benchmarks/empiar_11807/results_blackhole.json`) versus 1x NVIDIA A100 SXM4 (`benchmarks/a100/results_a100.json`) and 8-thread CPU PyTorch.

| Box / Test | Blocks | 1x Blackhole | 1x A100 Stock | 1x A100 Fair (`fp16 B=16`) | 8-thr CPU | Volume PCC | FSC mean | Active AICLK |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 128^3 | 27 | **0.22 s** (7.59 ms/blk) | 1.05 s (20.3 ms/blk) | 0.43 s (2.19 ms/blk) | 3.34 s | 0.999824 | 0.999703 | 1318 to 1350 MHz |
| 192^3 | 117 | **0.93 s** (7.47 ms/blk) | 3.29 s (20.2 ms/blk) | 0.82 s (2.11 ms/blk) | 14.47 s | 0.999699 | 0.999732 | 1325 to 1350 MHz |
| 256^3 | 287 | **2.34 s** (7.52 ms/blk) | 8.74 s (20.7 ms/blk) | 2.50 s (2.20 ms/blk) | 36.55 s | 0.999064 | 0.998588 | 1256 to 1350 MHz |
| 360^3 (non-32) | 913 | **7.28 s** (7.42 ms/blk) | 25.74 s (20.5 ms/blk) | 6.53 s (2.15 ms/blk) | 0.98 s/1-blk ref | 0.999961 (center64) | 0.999967 (center64) | 1325 to 1350 MHz |
| EMPIAR-11807 88 kDa (`182^3`) | 81 | **1.78 s** (1.08 s model) | 1.94 s (63 blk) | 0.88 s (63 blk) | 8.78 s | 0.999933 / 0.999942 | 0.9997 | 1337 to 1343 MHz |
| EMPIAR-11807 low-SNR (1.5x noise) | 81 | Recovers 8.33 A -> **3.007 A** | **3.007 A** | **3.007 A** | **3.007 A** | 0.999859 / 0.999850 | 0.9999 | 1343+ MHz |
| RELION-5 `external_reconstruct.star` hook | 81 | **1.75 s** (`mode=refine`) | 2.33 s (63 blk stock) | 2.33 s (stock hook) | n/a | Verified E2E (0 NaNs) | n/a | 1350 MHz med |

On 1x Blackhole, Blush beats stock upstream `relion-blush` on A100 raw across every volume size (3.53x to 4.79x, and 1.33x on the RELION external reconstruct hook), beats custom batched `fp16 B=16` A100 raw at 128^3 (`0.22 s` vs `0.43 s`, **1.96x faster**) and 256^3 (`2.34 s` vs `2.50 s`, **1.07x faster**), and beats A100 fair per dollar under both pricing anchors across every volume size (**5.14x to 11.44x/$** DGX, **2.35x to 5.23x/$** PCIe). See [`docs/blush.md`](blush.md).

## 4. Picking, Denoising, and 2D Class Ranking (1x Blackhole vs 1x A100 SXM4 & CPU)

Measured on real RELION 5.0 tutorial micrographs (`3838x3710`) and 2D class averages (`results/pick_denoise_rank_qb2.json` vs `benchmarks/a100/results_a100.json`).

| Model | Mode | Parity vs PyTorch fp32 | 1x Blackhole | 1x A100 Stock | 1x A100 Best Fair | CPU baseline | Active AICLK |
|---|---|---|---:|---:|---:|---:|---|
| Topaz `resnet8_u64` | Strided (`scale=4`) | PCC 0.999902, F1 0.9897 | **218.83 mic/s** (`B=8`, `B=1`: 216.94) | 70.04 mic/s (`B=1`) | 312.43 mic/s (`fp16 B=8`) | 2.21 mic/s | 1293 to 1350 MHz |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`) | PCC 0.999921, F1 0.9957 | **72.59 mic/s** (13.78 ms) | 22.93 mic/s (`B=1`) | 132.43 mic/s (`bf16 B=8`) | 0.77 mic/s | 1350 MHz |
| Topaz-Denoise `unet` | `3838x3710` full micrograph | PCC 0.999978, 62.45 dB | **0.403 s** (`1280+96` tiled; 0.390 s iso) | 1.864 s (`512+128` tiled) | 0.373 s (full-frame `fp16`) | 40.31 s (est) | 1350 MHz |
| Topaz-Denoise `unet-small` | `3838x3710` full micrograph | PCC 0.999978, 62.27 dB | **0.379 s** (`1280+96` tiled; 0.375 s iso) | 1.814 s (`512+128` tiled) | 0.359 s (full-frame `fp16`) | 40.59 s (est) | 1331 to 1350 MHz |
| RELION `ClassRanker v1.0` | `B=64` / `B=128` / `B=256` | PCC 0.999655, 100% match | **51,955 / 69,864 / 80,946 cls/s** (53.3k / 74.0k / 87.8k iso) | 52,133 cls/s (`B=64`) | 67,955 (`B=64`) / 139,125 (`B=256`) | 3,231.4 cls/s | 1350 MHz |

Every neural stage beats best-fair NVIDIA A100 per dollar under both pricing anchors (DGX / QuietBox 2 and PCIe / QuietBox 2). Topaz-Denoise runs **4.63x / 4.79x faster raw** than stock upstream tiled `topaz denoise` on A100 and beats full-frame `fp16` A100 per dollar (**5.40x / 5.53x/$** DGX, **2.47x / 2.53x/$** PCIe). Topaz strided `scale=4` (`218.83 mic/s`, **3.12x raw** vs A100 stock, **4.09x/$** DGX and **1.87x/$** PCIe vs `fp16 B=8` A100), Topaz dense `scale=8` (`72.59 mic/s`, **3.17x raw** vs A100 stock, **3.20x/$** DGX and **1.46x/$** PCIe vs `bf16 B=8` A100), and `ClassRanker v1.0` (`B=64`: `52.0k` vs `68.0k cls/s`, **4.46x/$** DGX and **2.04x/$** PCIe; `B=256`: `80.9k` vs `139.1k cls/s`, **3.39x/$** DGX and **1.55x/$** PCIe) all beat A100 best fair per dollar on both anchors.

## 5. 2D FFT Primitive & Large FP32 cuFFT Reference

### Box-256 2D FFT (C2C, 1,760 images on device)

- **Blackhole p300c (1 chip):** 556,900 images/s (3.160 ms, AICLK 1343 to 1350 MHz, bf16 storage with fp32 accumulation).
- **Blackhole p150 (1 chip):** 616,078 images/s (16.2x faster than stock `ttnn` matmuls, 77% of measured DRAM bandwidth).
- **1x NVIDIA A100 SXM4 (cuFFT):** 628,900 images/s (fp32) and 1,064,700 images/s (fp16); Blackhole reaches **3.05x/$** (DGX / QuietBox 2) and **1.39x/$** (PCIe / QuietBox 2) vs fp16 cuFFT.
- **Accuracy:** relative L2 error 7.0e-3 vs `numpy.fft.fft2` (0.0000 A shift in simulated gold-standard FSC 0.143).

### Large FP32 2D FFT & Blackhole MotionCor3 (`benchmarks/motioncor3/results_blackhole.json`)

Measured on 1x Blackhole p300c at verified active AICLK 1343 to 1350 MHz (median 1350 MHz), alongside 1x NVIDIA A100 SXM4 FP32 cuFFT (`benchmarks/a100/results_a100.json`):

| Shape / Detector | BH FP32 `rfft2` (ms) | BH FP32 rel L2 | BH Fast `rfft2` (ms) | A100 FP32 cuFFT `rfft2` (ms) | Active AICLK |
|---|---:|---:|---:|---:|---|
| `512x512` (5x5 patch) | 7.36 | 7.9e-6 | 1.30 | 0.0046 (`B=25`) | 1350 MHz |
| `1024x1024` | 13.06 | 8.7e-6 | 2.51 | 0.0160 (`B=16`) | 1343 to 1350 MHz |
| `2048x2048` (alignment XCF) | 47.10 | 8.7e-6 | 8.92 | 0.0658 (`B=8`) | 1343 to 1350 MHz |
| `4096x4096` (Falcon4 / EER) | 176.34 | 1.00e-5 | 38.82 | 0.3268 (`B=1`) / 0.2763 (`B=8`) | 1343 to 1350 MHz |
| `4092x5760` (K3) | 279.95 | 1.00e-5 | 43.76 | 0.8821 (`B=1`) / 0.8841 (`B=4`) | 1343 to 1350 MHz |

End-to-end Blackhole MotionCor3 (`tt-microscopy motioncorr --backend blackhole`, `40x4096x4096` movie, active AICLK 1343 to 1350 MHz):

| Mode | 1x Blackhole | 4-Chip QuietBox 2 Throughput | Shift RMS vs CPU | Dose-Weighted PCC | Active AICLK |
|---|---:|---:|---:|---:|---|
| Global (`1x1`) | **2.23 s/movie** | **6,456.5 movies/hr** | 0.0035 px | 0.999997 | 1343 to 1350 MHz |
| Patch (`5x5`) | **2.62 s/movie** | **5,500.5 movies/hr** | 0.0015 px | 0.999999 | 1343 to 1350 MHz |

This easily outpaces microscope-side 500 to 1,000 movies/hr acquisition on a 4-chip QuietBox 2 (5.19x / 3.89x faster than 16-core CPU) with sub-0.004 px shift parity against CPU reference.

## 6. Bayesian Polishing & CTF Refinement (1x Blackhole vs 16-Core Host CPU)

Measured on 1x Blackhole p300c (QuietBox 2, active AICLK 1350 MHz, min sampled >= 1337 MHz) versus the float64 16-core host CPU reference (`results/polish_ctf_qb2.json`). Full usage and parity breakdown live in [`docs/polish-ctf.md`](polish-ctf.md).

| Workload | 1x Blackhole | 16-Core CPU | 1-Chip Speedup | 100k Particles (1x BH / 4x QB2 / 32x Galaxy) | Parity vs fp64 |
|---|---:|---:|---:|---:|---|
| Polish `box 128`, 40 fr (256 ptcl) | **0.57 s** (18,115 fr/s) | 11.77 s (870 fr/s) | **20.83x** (13.99x xcorr) | 3.7 / 0.9 / 0.1 min | Shift RMS 0.00045 px, PCC 0.999999 |
| Polish `box 256`, 40 fr (128 ptcl) | **0.84 s** (6,110 fr/s) | 18.67 s (274 fr/s) | **22.28x** (25.47x xcorr) | 10.9 / 2.7 / 0.3 min | Shift RMS 0.00078 px, PCC 0.999999 |
| CTF Refine `box 256`, defocus (1,024 ptcl) | **0.50 s** (2,064 ptcl/s) | 5.87 s (174 ptcl/s) | **11.84x** | 0.8 / 0.2 / 0.03 min | Defocus RMS 0.00130 A, 0 NaNs |
| CTF Refine `box 256`, all 4 modes (1,024 ptcl) | **0.77 s** (1,330 ptcl/s) | 10.16 s (101 ptcl/s) | **13.19x** | 1.3 / 0.3 / 0.04 min | Beam tilt 0.000004 mrad, mag 0.00030% |
