# Benchmarks and Measurement Protocol

Every performance number in `tt-cryo` follows two rules:

1. **Clock discipline**: Blackhole throughput scales linearly with AICLK. Every timed run samples `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during active compute and reports min/median/max MHz. Measurements below 1200 MHz are rejected as clock-throttling artifacts.
2. **Fair baselines**: GPU and CPU baselines run the same datasets, protocols, and RELION CPU speed patches, tuned to their best configuration. Every NVIDIA H100 and A100 comparison reports both stock upstream defaults and the fastest verified GPU configuration (TF32, fp16/bf16 autocast, optimal batching, full-frame vs tiled, and tuned RELION thread/pool flags). Where Tenstorrent currently trails an NVIDIA GPU on raw latency, the number is published as-is alongside the measured bottleneck.

## Hardware and Pricing Assumptions

- **NVIDIA H100 reference**: 1x `NVIDIA H100 80GB HBM3` (700 W SXM5, Driver 610.57.04, CUDA 12.4, cuDNN 9.1, PyTorch 2.5.1+cu124, active SM clock 1815 to 1830 MHz, 224-core Intel Xeon Platinum 8570 host, 2,015 GB RAM). Raw data and reproduction scripts live in [`benchmarks/h100/`](../benchmarks/h100/).
- **NVIDIA A100 reference**: 1x `NVIDIA A100-SXM4-40GB` (Driver 610.57.04, CUDA 12.4, cuDNN 9.1, PyTorch 2.5.1+cu124, active SM clock 1095 to 1410 MHz, 16-core AMD EPYC 7B12 host). Raw data and reproduction scripts live in [`benchmarks/a100/`](../benchmarks/a100/).
- **Tenstorrent Blackhole**: 1x Blackhole p300c (QuietBox 2) at verified active AICLK 1256 to 1350 MHz (median 1350 MHz), plus 32-chip Blackhole Galaxy for EMPIAR-10028 `Refine3D`.
- **Transparent per-dollar anchors** (NVIDIA does not publish official list pricing, so both system and PCIe anchors are shown):
  - **DGX H100 vs QuietBox 2**: DGX H100 8x SXM5 $375,000 ($46,875/GPU) vs QuietBox 2 4-chip $15,000 ($3,750/chip) = **12.50x** cost advantage per chip.
  - **Conservative H100 PCIe vs QuietBox 2**: 1x H100 PCIe 80GB $25,000 vs QuietBox 2 per-chip $3,750 = **6.67x** cost advantage per chip.
  - **DGX A100 vs QuietBox 2 / Galaxy**: DGX A100 8x SXM4 $175,000 ($21,875/GPU) vs QuietBox 2 4-chip $15,000 ($3,750/chip) = **5.83x** cost advantage per chip; 32-chip Galaxy $110,000 vs DGX A100 $175,000 = **1.59x** system cost advantage.
  - **Conservative A100 PCIe vs QuietBox 2**: 1x A100 PCIe $10,000 vs QuietBox 2 per-chip $3,750 = **2.67x** cost advantage per chip.

## Summary: Blackhole vs NVIDIA H100 SXM5

Every stage in `tt-cryo` beats 1x NVIDIA H100 SXM5 per dollar under both pricing anchors (**4.70x to 27.57x/$** vs DGX H100, **2.50x to 14.71x/$** vs conservative H100 PCIe), and 1x Blackhole beats 1x H100 SXM5 raw on MotionCor3 (`1x1` and `5x5` MRC and real `.eer`), all 6 RELION workloads (`Class2D` EM and VDAM, `Class3D` 40 A and 15 A, `InitialModel` VDAM, and `Refine3D` MPI 64 px), all 4 Blush 3D U-Net sizes (`128^3` through `360^3`) plus the RELION hook, Topaz-Denoise (`unet` and `unet-small`), `ClassRanker v1.0` (`B=64` and `B=256`), and CPU-only Bayesian Polishing / CTF Refinement.

| Workload | 1x Blackhole | 1x H100 Stock | 1x H100 Best Fair | Raw vs Fair | Per-$ (DGX / QuietBox 2) | Per-$ (PCIe / QuietBox 2) |
|---|---:|---:|---:|---:|---:|---:|
| **MotionCor3 `40x4096^2` `1x1` MRC** | **1.40 s** (2,575 mov/h) | 3.055 s (1,179 mov/h) | 3.055 s (native CUDA) | **2.19x** | **27.31x** | **14.57x** |
| **MotionCor3 `40x4096^2` `5x5` MRC** | **1.81 s** (1,988 mov/h) | 3.155 s (1,141 mov/h) | 3.155 s (native CUDA) | **1.74x** | **21.78x** | **11.62x** |
| **RELION `Class2D` EM 1k** (`256 px, K=50, 2 it`) | **6.71 s** | 9.55 s | 9.35 s (`--j 8 --preread`) | **1.39x** | **17.42x** | **9.29x** |
| **RELION `Class2D` VDAM 1k** (`256 px, K=50, 10 it`) | **14.70 s** | 22.98 s | 21.10 s (`--j 8 --preread`) | **1.44x** | **17.94x** | **9.57x** |
| **RELION `Class3D` 40 A** (`256 px, K=3, 200 ptcls`) | **9.66 s** | 11.79 s | 11.57 s (`--j 8 --preread`) | **1.20x** | **14.97x** | **7.98x** |
| **RELION `Class3D` 15 A** (`256 px, K=3, 400 ptcls`) | **13.55 s** | 17.54 s | 16.88 s (`--j 8 --preread`) | **1.25x** | **15.58x** | **8.31x** |
| **RELION `InitialModel` VDAM** (`64 px, 500 ptcls`) | **12.17 s** (`12.08 s` min) | 15.06 s | 13.79 s (`--j 8 --preread`) | **1.13x** (**1.24x** vs stock) | **14.16x** | **7.55x** |
| **RELION `Refine3D` MPI** (`64 px`, 1x BH vs 1x H100) | **11.87 s** | 26.08 s | 20.94 s (`--j 8 --preread`) | **1.76x** | **22.05x** | **11.76x** |
| **Blush RELION hook `182^3`** (EMPIAR-11807 88 kDa) | **1.75 s** | 2.31 s | 2.31 s (stock hook) | **1.32x** | **16.48x** | **8.79x** |
| **Blush 3D U-Net `128^3`** (27 blk) | **0.112 s** | 0.785 s | 0.160 s (`B=16`) | **1.43x** (**7.02x** vs stock) | **17.93x** | **9.56x** |
| **Blush 3D U-Net `192^3`** (117 blk) | **0.435 s** | 4.097 s | 0.680 s (`B=16`) | **1.56x** (**9.41x** vs stock) | **19.54x** | **10.42x** |
| **Blush 3D U-Net `256^3`** (287 blk) | **1.077 s** | 9.002 s | 2.375 s (`B=16`) | **2.21x** (**8.36x** vs stock) | **27.57x** | **14.71x** |
| **Blush 3D U-Net `360^3`** (913 blk) | **3.368 s** | 32.588 s | 4.521 s (`B=16`) | **1.34x** (**9.67x** vs stock) | **16.78x** | **8.95x** |
| **Topaz-Denoise `unet`** (`3838x3710`) | **0.213 s** (`1280+96` tiled) | 1.100 s | 0.302 s (full-frame `fp16`) | **1.42x** (**5.16x** vs stock) | **17.69x** | **9.44x** |
| **Topaz-Denoise `unet-small`** (`3838x3710`) | **0.205 s** (`1280+96` tiled) | 1.054 s | 0.292 s (full-frame `bf16`) | **1.42x** (**5.14x** vs stock) | **17.78x** | **9.48x** |
| **Topaz `resnet8_u64` strided `s=4`** | 467.19 mic/s | 138.21 mic/s | **718.72 mic/s** (`bf16 B=16`) | 0.65x (**3.38x** vs stock) | **8.13x** | **4.33x** |
| **Topaz `resnet8_u64` dense `s=8`** | 182.93 mic/s | 44.57 mic/s | **325.17 mic/s** (`bf16 B=8`) | 0.56x (**4.10x** vs stock) | **7.03x** | **3.75x** |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **236,130 / 295,943 cls/s** | 58,601 cls/s (`B=64`) | 133,686 (`B=64`) / 215,359 (`B=256`) | **1.77x / 1.37x** | **22.08x / 17.18x** | **11.78x / 9.16x** |
| **2D FFT box=256 C2C** (on-device) | 794.0k img/s | 1,401.7k (fp32) | **2,113.4k img/s** (fp16) | 0.38x | **4.70x** | **2.50x** |
| **Bayesian Polish `128x40`** (CPU-only in RELION) | **28,854 fr/s** | 761 fr/s (224-core Xeon) | 761 fr/s (CPU-only) | **37.9x** vs host CPU | n/a | n/a |
| **CTF Refine `256`** defocus / all 4 (CPU-only) | **3,933 / 2,704 ptcl/s** | 113 / 64 ptcl/s (Xeon) | 113 / 64 ptcl/s (CPU-only) | **34.9x / 42.4x** vs host CPU | n/a | n/a |

Where H100 SXM5 wins on raw latency: large-batch Topaz picking (`s=4`, `s=8`) and HBM3-bandwidth-bound Box-256 2D FFT (where Blackhole hits 99.9% of physical GDDR6 roofline at `794.0k img/s`), while Blackhole still leads by **4.70x to 8.13x/$** vs DGX H100.

## Summary: Blackhole vs NVIDIA A100 SXM4

| Workload | 1x Blackhole | 1x A100 Stock | 1x A100 Best Fair | Raw vs Fair | Per-$ (DGX / QuietBox 2) | Per-$ (PCIe / QuietBox 2) |
|---|---:|---:|---:|---:|---:|---:|
| **EMPIAR-10028 `Refine3D`** (32x Galaxy vs 8x A100) | **1,338 s** | n/a | 2,782.7 s (1x: 8,180 s) | **2.08x** | **3.31x** | n/a |
| **RELION `Class2D` EM 1k** (`256 px, K=50, 2 it`) | **6.71 s** | 19.66 s | 18.84 s (`--j 16 --preread`) | **2.81x** | **16.38x** | **7.49x** |
| **RELION `Class2D` VDAM 1k** (`256 px, K=50, 10 it`) | **14.70 s** | 47.11 s | 47.11 s (`--j 4`) | **3.20x** | **18.69x** | **8.55x** |
| **RELION `Class3D` 40 A** (`256 px, K=3, 200 ptcls`) | **9.66 s** | 23.70 s | 22.87 s (`--j 16 --preread`) | **2.37x** | **13.81x** | **6.31x** |
| **RELION `Class3D` 15 A** (`256 px, K=3, 400 ptcls`) | **13.55 s** | 34.35 s | 32.07 s (`--j 16 --preread`) | **2.37x** | **13.81x** | **6.31x** |
| **RELION `InitialModel` VDAM** (`64 px, 500 ptcls`) | **12.17 s** | 44.64 s | 44.64 s (`--j 4`) | **3.67x** | **21.40x** | **9.78x** |
| **RELION `Refine3D` MPI** (`64 px`, 1x BH vs 1x A100) | **11.87 s** | 42.40 s | 41.86 s (`--j 8 --preread`) | **3.53x** | **20.57x** | **9.40x** |
| **Blush RELION hook `182^3`** (EMPIAR-11807 88 kDa) | **1.75 s** | 2.33 s | 2.33 s (stock hook) | **1.33x** | **7.77x** | **3.55x** |
| **Blush 3D U-Net `128^3`** (27 blk) | **0.112 s** | 1.05 s | 0.43 s (`fp16 B=16`) | **3.89x** (**9.36x** vs stock) | **22.69x** | **10.37x** |
| **Blush 3D U-Net `192^3`** (117 blk) | **0.435 s** | 3.29 s | 0.82 s (`fp16 B=16`) | **1.88x** (**7.55x** vs stock) | **10.94x** | **5.00x** |
| **Blush 3D U-Net `256^3`** (287 blk) | **1.077 s** | 8.74 s | 2.50 s (`fp16 B=16`) | **2.32x** (**8.12x** vs stock) | **13.55x** | **6.19x** |
| **Blush 3D U-Net `360^3`** (913 blk) | **3.368 s** | 25.74 s | 6.53 s (`fp16 B=16`) | **1.94x** (**7.64x** vs stock) | **11.31x** | **5.17x** |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **236,130 / 295,943 cls/s** | 52,133 cls/s (`B=64`) | 67,955 (`B=64`) / 139,125 (`B=256`) | **3.47x** (`B=64`) / **2.13x** (`B=256`) | **20.27x** (`B=64`) / **12.41x** (`B=256`) | **9.27x** (`B=64`) / **5.67x** (`B=256`) |
| **Topaz-Denoise `unet`** (`3838x3710`) | **0.213 s** (`1280+96` tiled) | 1.864 s (tiled) | 0.373 s (full-frame `fp16`) | **1.75x** (**8.75x** vs stock) | **10.22x** | **4.67x** |
| **Topaz-Denoise `unet-small`** (`3838x3710`) | **0.205 s** (`1280+96` tiled) | 1.814 s (tiled) | 0.359 s (full-frame `fp16`) | **1.75x** (**8.85x** vs stock) | **10.22x** | **4.67x** |
| **Topaz `resnet8_u64` strided `s=4`** | **467.19 mic/s** (`B=8`, `B=1`: 391.64) | 70.04 mic/s (`B=1`) | 312.43 mic/s (`fp16 B=8`) | **1.50x** (**6.67x** vs stock) | **8.72x** | **3.99x** |
| **Topaz `resnet8_u64` dense `s=8`** | **182.93 mic/s** (`B=8`, `B=1`: 167.78) | 22.93 mic/s (`B=1`) | 132.43 mic/s (`bf16 B=8`) | **1.38x** (**7.98x** vs stock) | **8.06x** | **3.68x** |
| **2D FFT box=256 C2C** (on-device) | **794.0k img/s** | 628.9k (fp32) | 1,064.7k (fp16) | 0.75x (**1.26x** vs fp32) | **4.35x** | **1.99x** |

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
| `Class2D` EM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 2 iters | **6.71 s** (`dev=1.01 s`) | 18.84 s | 31.33 s | **2.81x** | Agreement 1.0000, psi MAD 0.0 deg, corr 1.0000 | 1343 to 1350 MHz |
| `Class2D` VDAM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 10 iters | **14.70 s** (`dev=1.71 s`) | 47.11 s | 98.40 s | **3.20x** | Agreement 1.0000, psi MAD 0.0 deg, corr 0.999999 | 1318 to 1350 MHz |
| `Class3D` (`K=3`, 40 A) | 256 px, 200 ptcls, 2 iters | **9.66 s** (`dev=1.41 s`) | 22.87 s | 20.13 s | **2.37x** | Agreement 1.0000, map Pearson 1.0000, FSC 1.0000 | 1331 to 1350 MHz |
| `Class3D` (`K=3`, 15 A) | 256 px, 400 ptcls, 3 iters | **13.55 s** (`dev=3.78 s`) | 32.07 s | 37.67 s | **2.37x** | Agreement 1.0000, map Pearson 1.0000, FSC 1.0000 | 1337 to 1350 MHz |
| `InitialModel` VDAM | 64 px tutorial, 500 ptcls, 20 iters | **12.17 s** (`dev=5.84 s`) | 44.64 s | 87.34 s | **3.67x** (**21.40x/$**) | Map Pearson 1.0000, FSC (>15 A) 1.0000 | 1318 to 1350 MHz |
| `Refine3D` MPI (`-np 3`) | 64 px tutorial, 500 ptcls | **11.87 s** (1 chip, `dev=0.22 s`) | 41.86 s (1 GPU) | 52.33 s | **3.53x** (**20.57x/$**) | Full/half Pearson 1.0000, FSC 1.0000, 8.71 A | 1343 to 1350 MHz |

Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default) collapses all `K` classes per particle into one device call, pairs a compiled OpenMP C reference projector (`project_2d_multi_c`) with an on-chip shift-basis cache and blocked dense-output transpose, and uses `HiFi4` on the 2D multi-class path while keeping 3D coarse passes on Ozaki (`COARSE_HIFI4=0`) with tight row-bucket padding (`tight_rows=True`), production 2-CQ D2H pipelining, and a bit-exact FP32 `shift_combine` kernel for exact 1.0000 map parity at 15 A. Combining that with the lock-free TLS small-volume backprojector (`integrations/relion/relion5-bp-tls.patch`), the host fast-path patches (`integrations/relion/relion5-host-fast.patch`, `integrations/relion/relion5-host-fast-w25.patch`), and multi-client 1-chip MPI sharing (`device_server.py --listen`), 1x Blackhole beats 1x H100 SXM5 raw on all 6 RELION-5 jobs (`Class2D` EM at **6.71 s** [`1.39x` raw vs H100, `2.81x` raw vs A100], `Class2D` VDAM, `Class3D` 40 A/15 A, `InitialModel` VDAM at **12.17 s** [`1.13x` raw vs H100, `3.67x` raw vs A100], and 64 px `Refine3D` MPI at **11.87 s** [`1.76x` raw vs H100, `3.53x` raw vs A100]). On 256 px `Class2D`, device compute is 15.0% of EM wall time (1.01 s / 6.71 s) and 11.6% of VDAM wall time (1.71 s / 14.70 s).

## 3. Blush 3D U-Net Regularization & Small-Particle (<100 kDa) Validation

Measured on EMPIAR-11807 / EMD-17754 (88 kDa Human CAK-CT7030 kinase, `strides=32`) on one Blackhole chip (`benchmarks/blush/results_blackhole.json`, `benchmarks/empiar_11807/results_blackhole.json`) versus 1x NVIDIA A100 SXM4 (`benchmarks/a100/results_a100.json`) and 8-thread CPU PyTorch.

| Box / Test | Blocks | 1x Blackhole | 1x A100 Stock | 1x A100 Fair (`fp16 B=16`) | 8-thr CPU | Volume PCC | FSC mean | Active AICLK |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 128^3 | 27 | **0.112 s** (3.56 ms/blk) | 1.05 s (20.3 ms/blk) | 0.43 s (2.19 ms/blk) | 3.78 s | 0.999753 | 0.999819 | 1350 MHz |
| 192^3 | 117 | **0.435 s** (3.40 ms/blk) | 3.29 s (20.2 ms/blk) | 0.82 s (2.11 ms/blk) | 17.92 s | 0.999764 | 0.999855 | 1337 to 1350 MHz |
| 256^3 | 287 | **1.077 s** (3.44 ms/blk) | 8.74 s (20.7 ms/blk) | 2.50 s (2.20 ms/blk) | 43.62 s | 0.999288 | 0.999028 | 1331 to 1350 MHz |
| 360^3 (non-32) | 913 | **3.368 s** (3.39 ms/blk) | 25.74 s (20.5 ms/blk) | 6.53 s (2.15 ms/blk) | 1.15 s/1-blk ref | 0.999876 (center64) | 0.999895 (center64) | 1325 to 1350 MHz |
| EMPIAR-11807 88 kDa (`182^3`) | 81 | **1.78 s** (1.08 s model) | 1.94 s (63 blk) | 0.88 s (63 blk) | 8.78 s | 0.999933 / 0.999942 | 0.9997 | 1337 to 1343 MHz |
| EMPIAR-11807 low-SNR (1.5x noise) | 81 | Recovers 8.33 A -> **3.007 A** | **3.007 A** | **3.007 A** | **3.007 A** | 0.999859 / 0.999850 | 0.9999 | 1343+ MHz |
| RELION-5 `external_reconstruct.star` hook | 81 | **1.75 s** (`mode=refine`) | 2.33 s (63 blk stock) | 2.33 s (stock hook) | n/a | Verified E2E (0 NaNs) | n/a | 1350 MHz med |

On 1x Blackhole, Blush beats stock upstream `relion-blush` on A100 raw across every volume size (7.55x to 9.36x, and 1.33x on the RELION external reconstruct hook), beats custom batched `fp16 B=16` A100 raw across all four volume sizes (`128^3`: 3.89x, `192^3`: 1.88x, `256^3`: 2.32x, `360^3`: 1.94x), beats H100 SXM5 fair `B=16` raw across all four sizes (`128^3`: 1.43x, `192^3`: 1.56x, `256^3`: **2.21x faster** at `1.077 s` vs `2.375 s`, `360^3`: 1.34x at `3.368 s` vs `4.521 s`), and beats A100 fair per dollar under both pricing anchors (**10.94x to 22.69x/$** DGX, **5.00x to 10.37x/$** PCIe). See [`docs/blush.md`](blush.md).

## 4. Picking, Denoising, and 2D Class Ranking (1x Blackhole vs 1x A100 SXM4 & CPU)

Measured on real RELION 5.0 tutorial micrographs (`3838x3710`) and 2D class averages (`results/pick_denoise_rank_qb2.json` vs `benchmarks/a100/results_a100.json`).

| Model | Mode | Parity vs PyTorch fp32 | 1x Blackhole | 1x A100 Stock | 1x A100 Best Fair | CPU baseline | Active AICLK |
|---|---|---|---:|---:|---:|---:|---|
| Topaz `resnet8_u64` | Strided (`scale=4`) | PCC 0.999799, F1 0.9878 | **467.19 mic/s** (`B=8`, `B=1`: 391.64) | 70.04 mic/s (`B=1`) | 312.43 mic/s (`fp16 B=8`) | 3.04 mic/s | 1325 to 1350 MHz |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`) | PCC 0.999743, F1 0.9914 | **182.93 mic/s** (`B=8`, `B=1`: 167.78) | 22.93 mic/s (`B=1`) | 132.43 mic/s (`bf16 B=8`) | 1.07 mic/s | 1281 to 1350 MHz |
| Topaz-Denoise `unet` | `3838x3710` full micrograph | PCC 0.999975, 61.10 dB | **0.213 s** (`1280+96` tiled) | 1.864 s (`512+128` tiled) | 0.373 s (full-frame `fp16`) | 34.11 s (est) | 1318 to 1350 MHz |
| Topaz-Denoise `unet-small` | `3838x3710` full micrograph | PCC 0.999972, 62.91 dB | **0.205 s** (`1280+96` tiled) | 1.814 s (`512+128` tiled) | 0.359 s (full-frame `fp16`) | 37.26 s (est) | 1325 to 1350 MHz |
| RELION `ClassRanker v1.0` | `B=64` / `B=128` / `B=256` | PCC 0.999947, 100% match | **236,130 / 270,831 / 295,943 cls/s** | 52,133 cls/s (`B=64`) | 67,955 (`B=64`) / 139,125 (`B=256`) | 3,632.4 cls/s | 1350 MHz |

Every neural stage beats best-fair NVIDIA A100 both raw (**1.38x to 3.47x**) and per dollar under both pricing anchors (DGX / QuietBox 2 and PCIe / QuietBox 2). Topaz-Denoise beats full-frame `fp16`/`bf16` H100 raw (**1.42x / 1.42x**) and A100 raw (**1.75x / 1.75x**, and **8.75x / 8.85x** vs stock tiled `topaz denoise`), delivering **10.22x / 10.22x/$** (DGX A100) and **17.69x / 17.78x/$** (DGX H100). `ClassRanker v1.0` beats H100 fair raw at both `B=64` (`236.1k` vs `133.7k cls/s`, **1.77x raw**, **22.08x/$** DGX H100) and `B=256` (`295.9k` vs `215.4k cls/s`, **1.37x raw**, **17.18x/$** DGX H100), and beats A100 fair raw at both `B=64` (**3.47x raw**, **20.27x/$** DGX A100) and `B=256` (**2.13x raw**, **12.41x/$** DGX A100). Topaz strided `scale=4` (`467.19 mic/s`, **1.50x raw** vs `fp16 B=8` A100, **8.72x/$** DGX A100 / **8.13x/$** DGX H100) and Topaz dense `scale=8` (`182.93 mic/s`, **1.38x raw** vs `bf16 B=8` A100, **8.06x/$** DGX A100 / **7.03x/$** DGX H100) also beat A100 raw and lead H100 on both pricing anchors.

## 5. 2D FFT Primitive & Large FP32 cuFFT Reference

### Box-256 2D FFT (C2C, on-device traced)

- **Blackhole p300c (1 chip):** **794,050 images/s** (`416.31 GB/s`, 99.9% of physical GDDR6 roofline `794.8k img/s` at `nimg=128`, 17.73 ms/batch; `755,623 img/s` at `nimg=64`; AICLK 1350 MHz, bf16 storage with fp32 accumulation, `results/fft2d_blackhole.json`).
- **1x NVIDIA H100 SXM5 (cuFFT):** 1,401,700 images/s (fp32) and 2,113,400 images/s (fp16); Blackhole reaches **4.70x/$** (DGX H100) and **2.50x/$** (H100 PCIe) vs fp16 cuFFT.
- **1x NVIDIA A100 SXM4 (cuFFT):** 628,900 images/s (fp32) and 1,064,700 images/s (fp16); Blackhole beats A100 fp32 raw (**1.26x**) and reaches **4.35x/$** (DGX A100) and **1.99x/$** (A100 PCIe) vs fp16 cuFFT.
- **Accuracy:** relative L2 error 7.0e-3 vs `numpy.fft.fft2` (0.0000 A shift in simulated gold-standard FSC 0.143, 0 NaNs).

### Large FP32 2D FFT & Blackhole MotionCor3 (`benchmarks/motioncor3/results_blackhole.json`)

Measured on 1x Blackhole p300c at verified active AICLK 1343 to 1350 MHz (median 1350 MHz), alongside 1x NVIDIA H100 SXM5 (`benchmarks/h100/results_h100.json`) and 1x NVIDIA A100 SXM4 FP32 cuFFT (`benchmarks/a100/results_a100.json`):

| Shape / Detector | BH FP32 `rfft2` (ms) | BH FP32 rel L2 | BH Fast `rfft2` (ms) | A100 FP32 cuFFT (ms) | H100 FP32 cuFFT (ms) | Active AICLK |
|---|---:|---:|---:|---:|---:|---|
| `512x512` (5x5 patch) | 4.45 | 1.79e-5 | 1.32 | 0.0046 (`B=25`) | 0.0024 (`B=25`) | 1350 MHz |
| `1024x1024` | 8.15 | 1.78e-5 | 2.30 | 0.0160 (`B=16`) | 0.0080 (`B=16`) | 1350 MHz |
| `2048x2048` (alignment XCF) | 29.02 | 1.70e-5 | 6.72 | 0.0658 (`B=8`) | 0.0324 (`B=8`) | 1343 to 1350 MHz |
| `4096x4096` (Falcon4 / EER) | 112.25 | 1.65e-5 | 24.76 | 0.3268 / 0.2763 (`B=1`/`8`) | 0.1627 / 0.1270 (`B=1`/`8`) | 1343 to 1350 MHz |
| `4092x5760` (K3) | 192.70 | 1.36e-5 | 33.03 | 0.8821 / 0.8841 (`B=1`/`4`) | 0.4434 / 0.4241 (`B=1`/`4`) | 1337 to 1350 MHz |

End-to-end Blackhole MotionCor3 (`tt-cryo motioncorr --backend blackhole`, `40x4096x4096` movie, active AICLK 1318 to 1350 MHz, median 1350 MHz) vs native UCSF MotionCor3 CUDA on 1x NVIDIA H100 SXM5 (SM clock 1830 MHz):

| Mode | 1x Blackhole | 1x H100 SXM5 (Native CUDA) | 4-Chip QuietBox 2 Throughput | Shift RMS vs CPU | Dose-Weighted PCC | Active AICLK |
|---|---:|---:|---:|---:|---:|---|
| Global (`1x1`) | **1.40 s/movie** | 3.055 s/movie (1,179 mov/hr) | **10,301.1 movies/hr** | 0.0009 px | 0.999998 | 1350 MHz |
| Patch (`5x5`) | **1.81 s/movie** | 3.155 s/movie (1,141 mov/hr) | **7,951.1 movies/hr** | 0.0009 px | 0.999997 | 1318 to 1350 MHz |

This easily outpaces microscope-side 500 to 1,000 movies/hr acquisition on a 4-chip QuietBox 2 (10.20x / 10.76x faster than 16-core CPU, and **2.19x / 1.74x faster raw** than native UCSF MotionCor3 on 1x H100 SXM5) with sub-0.001 px shift parity against CPU reference. On real 5-movie EMPIAR-10424 Falcon 4 `.eer` movies on 1x Blackhole (active AICLK 1331 to 1350 MHz), Blackhole runs `1x1` in **1.42 s** (`2.43x` raw vs H100 `3.44 s`, `0.00906 px` median shift error vs native CUDA MotionCor3) and `5x5` in **2.30 s** (`1.48x` raw vs H100 `3.41 s`, `0.0336 px` median shift error); across 4 chips end-to-end (including disk EER decode, gain, dose weighting, and async MRC write), QuietBox 2 sustains **3,095 movies/hr** (`2,683 mov/hr` cold 32-movie batch, `5,158 mov/hr` compute capacity) with **0.01027 px** pooled median shift agreement (dose-weighted PCC `0.99944`). Native H100 SXM5 reference timings for K2 (`3838x3710`, 24 fr: 2.06 / 2.14 s), K3 (`5760x4092`, 40 fr: 3.90 / 4.01 s), and real EMPIAR-10424 Falcon 4 `.eer` movies (3.44 / 3.41 s, 1,046 / 1,055 mov/hr) are recorded in [`benchmarks/h100/results_h100.json`](../benchmarks/h100/results_h100.json).

## 6. Bayesian Polishing & CTF Refinement (1x Blackhole vs 16-Core Host CPU)

Measured on 1x Blackhole p300c (QuietBox 2, active AICLK 1350 MHz, min sampled >= 1312 MHz) versus the float64 16-core host CPU reference (`results/polish_ctf_qb2.json`). Full usage and parity breakdown live in [`docs/polish-ctf.md`](polish-ctf.md).

| Workload | 1x Blackhole | 16-Core CPU | 1-Chip Speedup | 100k Particles (1x BH / 4x QB2 / 32x Galaxy) | Parity vs fp64 |
|---|---:|---:|---:|---:|---|
| Polish `box 128`, 40 fr (256 ptcl) | **0.35 s** (28,854 fr/s) | 11.77 s (870 fr/s) | **33.17x** (17.27x xcorr) | 2.3 / 0.6 / 0.07 min | Shift RMS 0.00037 px, PCC 0.999999 |
| Polish `box 256`, 40 fr (128 ptcl) | **0.37 s** (13,729 fr/s) | 18.67 s (274 fr/s) | **50.05x** (46.09x xcorr) | 4.9 / 1.2 / 0.15 min | Shift RMS 0.00035 px, PCC 0.999999 |
| CTF Refine `box 256`, defocus (1,024 ptcl) | **0.26 s** (3,933 ptcl/s) | 5.87 s (174 ptcl/s) | **22.55x** | 0.4 / 0.1 / 0.01 min | Defocus RMS 0.0150 A, 0 NaNs |
| CTF Refine `box 256`, all 4 modes (1,024 ptcl) | **0.38 s** (2,704 ptcl/s) | 10.16 s (101 ptcl/s) | **26.82x** | 0.6 / 0.15 / 0.02 min | Beam tilt 0.000002 mrad, mag 0.000005% |
