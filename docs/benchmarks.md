# Benchmarks and Measurement Protocol

Every performance number in `tt-cryo` follows two rules:

1. **Clock discipline**: Blackhole throughput scales linearly with AICLK. Every timed run samples `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during active compute and reports min/median/max MHz. Measurements below 1200 MHz are rejected as clock-throttling artifacts.
2. **Fair baselines**: GPU and CPU baselines run the same datasets and protocols, tuned to their best configuration. RELION on NVIDIA is stock RELION 5 (`7f45a711`) plus two small fixes from this repo that only make the GPU run faster (`relion5-coarse-blocking.patch`, `relion5-nonzeroprob.patch`); TT-Cryo's own RELION host-speed patches run only on the Tenstorrent side. Every NVIDIA H100 and A100 comparison reports both stock upstream defaults and the fastest verified GPU configuration (TF32, fp16/bf16 autocast, optimal batching, full-frame vs tiled, and tuned RELION thread/pool flags). Where Tenstorrent currently trails an NVIDIA GPU on raw latency, the number is published as-is alongside the measured bottleneck.

## Datasets

All benchmark data comes from EMPIAR ([Iudin et al., *Nucleic Acids Res* 2023](https://doi.org/10.1093/nar/gkac1062)). Thanks to the authors who deposited it.

- [EMPIAR-10028](https://www.ebi.ac.uk/empiar/EMPIAR-10028/), *Plasmodium falciparum* 80S ribosome: Wong W, Bai XC, et al. *eLife* 3, e03080 (2014). [doi:10.7554/eLife.03080](https://doi.org/10.7554/eLife.03080)
- [EMPIAR-10424](https://www.ebi.ac.uk/empiar/EMPIAR-10424/), apoferritin Falcon 4 `.eer` movies: Nakane T, Kotecha A, et al. *Nature* 587, 152-156 (2020). [doi:10.1038/s41586-020-2829-0](https://doi.org/10.1038/s41586-020-2829-0)
- [EMPIAR-11807](https://www.ebi.ac.uk/empiar/EMPIAR-11807/) and [EMD-17754](https://www.ebi.ac.uk/emdb/EMD-17754), human CAK with CT7030: Cushing VI, Koh AF, et al. *Nat Commun* 15, 2265 (2024). [doi:10.1038/s41467-024-46375-9](https://doi.org/10.1038/s41467-024-46375-9)

## Hardware and Pricing Assumptions

- **NVIDIA RTX PRO 6000 Blackwell Server Edition reference (1x and 8x):**
  - **8x server (uncapped 256T headline)**: 8x `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GB GDDR7 ECC, 600 W TDP, PCIe Gen5 x16, native `sm_120`, Driver 620.70.06, CUDA 12.8.93, active SM clock 2,257 to 2,422 MHz median 2,362 MHz, max 54.7 C, 0 throttling, dual AMD EPYC 9575F 64-core host, 256 vCPU, 1,007 GB RAM). Raw JSON in [`benchmarks/rtxpro6000/results_rtxpro6000_8x.json`](../benchmarks/rtxpro6000/results_rtxpro6000_8x.json).
  - **8x server (CPU-matched 64T + same-box 256T control)**: 8x `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GB GDDR7 ECC, 600 W TDP, PCIe Gen5 x16, native `sm_120`, Driver 620.73.04, CUDA 12.8.93, active SM clock 2,287 to 2,430 MHz median 2,355 MHz [64T] / 2,400 MHz [256T], max 57.1 C / 59.1 C, 0 throttling, dual AMD EPYC 9535 64-core host, 256 vCPU, 1,133 GB RAM), pinned via `taskset` to 32 physical cores / 64 hardware threads (16C/32T per NUMA node, matching Galaxy's 32C/64T host while keeping local PCIe/NUMA affinity for all 8 GPUs). Raw JSON in [`benchmarks/rtxpro6000/results_rtxpro6000_8x_64t.json`](../benchmarks/rtxpro6000/results_rtxpro6000_8x_64t.json).
  - **1x card**: 1x `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GB GDDR7 ECC, 600 W TDP, native `sm_120`, Driver 615.71.09, CUDA 12.8, PyTorch 2.11.0+cu128, cuDNN 9.19, active SM clock 2,265 to 2,392 MHz (median of run medians 2,329 MHz), max 62 C, 0 thermal throttling, 32-thread AMD Threadripper PRO 9955WX host, 755 GB RAM). Raw JSON and harness in [`benchmarks/rtxpro6000/`](../benchmarks/rtxpro6000/) and [`benchmarks/nvidia/`](../benchmarks/nvidia/).
- **NVIDIA H200 SXM reference (8x server):** 8x `NVIDIA H200 SXM` (141 GB HBM3e, NVLink, `sm_90`, mean SM clock 1,956.5 MHz, 224-vCPU Xeon host, 2,015 GB RAM) on full EMPIAR-10028 `Refine3D` (`1,776.4 s` seed 0 / `1,647.9 s` seed 1).
- **NVIDIA H100 reference**: 1x `NVIDIA H100 80GB HBM3` (700 W SXM5, Driver 610.57.04, CUDA 12.4, cuDNN 9.1, PyTorch 2.5.1+cu124, active SM clock 1815 to 1830 MHz, 224-core Intel Xeon Platinum 8570 host, 2,015 GB RAM). Raw data and reproduction scripts live in [`benchmarks/h100/`](../benchmarks/h100/).
- **NVIDIA A100 reference**: 1x `NVIDIA A100-SXM4-40GB` (Driver 610.57.04, CUDA 12.4, cuDNN 9.1, PyTorch 2.5.1+cu124, active SM clock 1095 to 1410 MHz, 16-core AMD EPYC 7B12 host). Raw data and reproduction scripts live in [`benchmarks/a100/`](../benchmarks/a100/).
- **Tenstorrent Blackhole**: 1x Blackhole p300c (QuietBox 2) at verified active AICLK 1250 to 1350 MHz (median 1350 MHz), plus 32-chip Blackhole Galaxy for EMPIAR-10028 `Refine3D`.
- **Transparent form-factor-matched per-dollar anchors** (NVIDIA does not publish official list pricing; turnkey servers are compared only against turnkey servers, complete workstations against complete workstations, and standalone cards against standalone cards):
  - **Server vs Server (Galaxy vs 8x RTX PRO 6000 Blackwell S)**: 1x Tenstorrent Blackhole Galaxy (32 chips, $110,000; $3,437.50/chip) vs turnkey 8x RTX PRO 6000 Blackwell Server ($150,000 anchor; 2026 street quotes $140k to $170k; $18,750/GPU) = **1.36x** lower server price, **4.0x** chip count, **5.45x** per-dollar multiplier on equal per-chip throughput for embarrassingly data-parallel stages. EMPIAR-10028 `Refine3D` is measured full-system on both servers.
  - **Server vs Server (Galaxy vs 8x H200 SXM)**: 1x Blackhole Galaxy ($110,000) vs 8x H200 SXM ($350,000 anchor; street $340k to $400k) = **3.18x** lower server price. Measured full-system on EMPIAR-10028 `Refine3D` (**2.44x to 2.63x** raw, **7.76x to 8.36x/$**).
  - **Server vs Server (Galaxy vs DGX H100)**: 1x Tenstorrent Blackhole Galaxy (32 chips, $110,000; $3,437.50/chip) vs 1x NVIDIA DGX H100 (8x H100 SXM5, $375,000; $46,875/GPU) = **3.41x** lower server price, **4.0x** chip count, **13.64x** per-dollar multiplier on equal per-chip throughput. Applied only to embarrassingly data-parallel stages (independent micrographs, volumes, or classes).
  - **Server vs Server (Galaxy vs DGX A100)**: 1x Tenstorrent Blackhole Galaxy (32 chips, $110,000) vs 1x NVIDIA DGX A100 (8x A100 SXM4, $175,000) = **1.59x** lower server price (**6.36x** per-chip cost ratio). EMPIAR-10028 `Refine3D` is measured full-system on both servers (`4.12x` raw, `6.55x/$`).
  - **Card vs Card (Blackhole P150 vs RTX PRO 6000 Blackwell S)**: 1x standalone Blackhole P150 (~$1,400) vs 1x RTX PRO 6000 Blackwell Server Edition card ($12,500 anchor; 2026 OEM tray $10k to $13k, retail $16,699) = **8.93x** card cost ratio (7.14x to 11.93x across street band).
  - **Workstation vs Workstation (QuietBox 2 vs 1x RTX PRO 6000 Workstation)**: 4-chip Blackhole QuietBox 2 ($10,000 complete workstation) vs 1x RTX PRO 6000 Blackwell complete workstation ($17,500 anchor = $12.5k card + $5k host/chassis/RAM/PSU) = **7.00x** combined chip and price multiplier on data-parallel stages.
  - **Workstation / PCIe (QuietBox 2 vs H100 PCIe)**: 1x Blackhole chip in a $10,000 4-chip QuietBox 2 ($2,500/chip) vs 1x H100 PCIe 80GB ($25,000) = **10.00x** cost ratio per chip, using the faster 700 W H100 SXM5 raw timings (conservative in NVIDIA's favor).
  - **Workstation / PCIe (QuietBox 2 vs A100 PCIe)**: 1x Blackhole chip in QuietBox 2 ($2,500/chip) vs 1x A100 PCIe ($10,000) = **4.00x** cost ratio per chip, using the faster A100 SXM4 raw timings.

## Summary: Server vs Server (1x Blackhole Galaxy vs 8x RTX PRO 6000 Blackwell S, 8x H200, DGX H100, DGX A100)

For coupled multi-rank refinement (`EMPIAR-10028 Refine3D`), full 32-chip Galaxy, 8x RTX PRO 6000 Blackwell S, 8x H200 SXM, and DGX A100 (8x A100) wall times are measured directly end-to-end on the same RELION 5.0 job: stock RELION 5 on the GPUs, the full TT-Cryo build on the Galaxy (see [Refine3D: what each side runs](#refine3d-what-each-side-runs)). For embarrassingly data-parallel cryo-EM stages (independent movies, micrographs, volumes, or classes), per-server throughput scales verified single-chip rates across 32 Blackhole chips (`$110k` Galaxy) vs 8 NVIDIA GPUs (`$150k` 8x RTX PRO 6000 Blackwell S or `$375k` DGX H100).

| Workload | 1x Blackhole Galaxy (32 chips, $110k) | 8x RTX PRO 6000 S ($150k, Best Fair) | Galaxy vs 8x RTX PRO 6000 (Raw / Perf/$) | Galaxy vs 8x H200 / DGX H100 / DGX A100 |
|---|---:|---:|---:|---:|
| **EMPIAR-10028 `Refine3D`** (measured full system, 105k ptcls, box 360; GPUs on stock RELION 5) | **11m 16s** (`675.8 s`, 3.24 A) | **12m 27s** (`747.1 s`, 256T) / **13m 59s** (`838.8 s`, 64T) | **1.11x** raw / **1.51x/$** (**1.24x** / **1.69x/$** at 64T) | **2.44x-2.63x** raw (**7.76x-8.36x/$**) vs 8x H200 ($350k); **4.12x** raw (**6.55x/$**) vs DGX A100 ($175k) |
| **RELION `ClassRanker v1.0` `B=64`** (data-parallel*) | **7.81M cls/s** (244.2k/chip) | 1.52M cls/s (`fp16`) | **5.15x** raw / **7.03x/$** | **7.31x** raw / **24.90x/$** vs DGX H100 ($375k) |
| **MotionCor3 EMPIAR-10424 `.eer` `1x1`** (E2E `-Serial 1`, data-parallel*) | **92.9k mov/hr** (1.24 s/chip) | 30.5k mov/hr (`0.945 s`) | **3.05x** raw / **4.16x/$** | **11.10x** raw / **37.80x/$** vs DGX H100 CLI |
| **MotionCor3 `40x4096^2` `1x1` MRC** (data-parallel*) | **96.6k mov/hr** (1.19 s/chip) | 43.3k (int) / 25.6k (CLI) | **2.23x / 3.77x** raw (**3.04x / 5.14x/$**) | **10.24x** raw / **34.92x/$** vs DGX H100 ($375k) |
| **Topaz-Denoise `unet` `3838x3710`** (E2E on-GPU `fp16`, data-parallel*) | **230.2 mic/s** (0.139 s/chip) | 50.0 mic/s (`0.160 s`) | **4.60x** raw / **6.28x/$** | **8.69x** raw / **29.63x/$** vs DGX H100 ($375k) |
| **Topaz `resnet8_u64` strided `s=4`** (data-parallel*) | **18,215 mic/s** (569.2/chip) | 5,450 mic/s (`bf16`) | **3.34x** raw / **4.56x/$** | **3.17x** raw / **10.80x/$** vs DGX H100 ($375k) |
| **2D FFT `box=256` C2C** (data-parallel*) | **25.4M img/s** (794.0k/chip) | 10.3M (`fp16`) / 5.6M (`fp32`) | **2.47x** raw / **3.37x/$** (`fp16`) | **1.50x** raw / **5.12x/$** vs DGX H100 (`fp16`) |
| **Blush RELION hook `182^3`** (stock hook, data-parallel*) | **2,894 vol/min** (0.66 s/chip) | 394 vol/min (`1.217 s`) | **7.34x** raw / **10.00x/$** | **13.93x** raw / **47.48x/$** vs DGX H100 ($375k) |
| **Blush 3D U-Net `256^3`** (E2E custom on-GPU `fp16`, data-parallel*) | **3,095 vol/min** (0.620 s/chip E2E) | 1,882 (`on-GPU`) / 668 (`cpu_prep`) / 112 (stock) | **1.64x** raw / **2.24x/$** (`on-GPU`); **4.63x** / **6.32x/$** (`cpu_prep`) | **15.31x** raw / **52.20x/$** vs DGX H100 (`cpu_prep`) |

*\*Data-parallel rows multiply verified 1-chip throughput by 32 (Galaxy) vs 8 (NVIDIA 8-GPU server); coupled MPI jobs are never linearly extrapolated.*

### Refine3D: what each side runs

The comparison is hardware plus software as each user gets it. The GPUs run stock RELION 5 (`7f45a711`, `CUDA-ACC=single`) with the best flags we found (17 MPI ranks, MPS, tuned `--j`/`--pool`) and two small fixes from this repo that only make the GPU run faster: a 7-line CUDA blocking fix (`relion5-coarse-blocking.patch`) and a bit-identical CPU speedup (`relion5-nonzeroprob.patch`). The Galaxy runs the full TT-Cryo build: RELION's compute offloaded to the 32 chips plus TT-Cryo's RELION host-speed patches (back-projection, reconstruction, FFT windowing, image reads, MPI sums; built as described in [`integrations/relion/README.md`](../integrations/relion/README.md)). To reproduce the 675.8 s run, build with `perf/rlx/build_relion_galaxy.sh` and run `perf/rlx/galaxy_refine3d_empiar10028.sh`, which carries the measured environment; `tt-cryo refine --preset galaxy` uses an earlier, simpler configuration of the same device path.

Those host patches are open source and also speed up GPU RELION. On one RTX PRO 6000, building RELION with them cut the same job from 6,614 s to 3,746 s (1.77x; see the workstation section below). An 8-GPU run on the patched tree has not been measured.

Host CPU is not what decides the GPU number: pinning the 8x RTX PRO 6000 S host to 64 threads (matching Galaxy's 32C/64T EPYC 9354P) adds only `+50.6 s` (`838.8 s` vs `788.2 s` same-box 256T control on dual EPYC 9535). The Galaxy run (run140) held AICLK at or above 1,281 MHz for every sample, passed all three FSC gates, and fell back to the CPU for 0 batches.

## Workstation vs Workstation: EMPIAR-10028 `Refine3D` (4-chip QuietBox vs 1x RTX PRO 6000 Blackwell S)

Full 105,247-particle, box-360 `Refine3D` with RELION 5.0 `7f45a711`, timed end to end with `relion_postprocess` masked FSC. The QuietBox runs the TT-Cryo build; the RTX PRO 6000 headline runs stock RELION 5 with the two small GPU-side fixes described [above](#refine3d-what-each-side-runs). The last row rebuilds the GPU side with TT-Cryo's host-speed patches (`perf/rlx/build_relion_cuda_hostpatch.sh`: host patches kept, TT device code excluded), so you can see how much of the gap is host code.

| System | RELION build | Setup | Wall time (27 it) | QuietBox raw | QuietBox perf/$ | Masked resolution | Clock |
|---|---|---|---|---|---|---|---|
| 4-chip Blackhole QuietBox ($10,000), EPYC 8124P 16c/32t | TT-Cryo | 5 ranks (1 chip per worker), `--j 48 --pool 100`, `TT_RELION_SYNC_SLEEP=0` | **3,783 s** (1h 03m 03s) | `1.00x` | `1.00x` | **3.259 A** | AICLK min 1,343 MHz across all 4 chips, 0 samples under 1,200 |
| 1x RTX PRO 6000 Blackwell S workstation (~$17,500) | stock RELION 5 | 5 ranks, `--j 8 --pool 100`, MPS on, `sm_120` | **6,614 s** (1h 50m 14s) | **1.75x** | **3.06x** | **3.259 A** | SM 2,302 to 2,422 MHz (median 2,377) |
| 1x RTX PRO 6000 Blackwell S workstation (~$17,500), 2x Xeon Platinum 8563C | stock + TT-Cryo host patches | 5 ranks, `--j 8 --pool 100`, MPS on, `sm_120` | **3,746 s** (1h 02m 26s) | `0.99x` | **1.73x** | **3.238 A** | SM 2,325 to 2,422 MHz (median 2,422) |

All three FSC parity gates pass on every run, with 0 NaNs. The QuietBox averaged 18.3 active host cores, the patched RTX PRO 6000 run 22.8 and the stock run 18.2. Raw JSON: [`results/relion_qb_4chip.json`](../results/relion_qb_4chip.json), [`benchmarks/rtxpro6000/results_rtxpro6000_1x_refine3d.json`](../benchmarks/rtxpro6000/results_rtxpro6000_1x_refine3d.json) and [`benchmarks/rtxpro6000/results_rtxpro6000_1x_hostpatch.json`](../benchmarks/rtxpro6000/results_rtxpro6000_1x_hostpatch.json).

## Summary: Single-Card / Workstation (1x Blackhole vs 1x NVIDIA RTX PRO 6000 Blackwell S)

Paired under strict identical end-to-end timing boundaries (CPU array in to CPU array out) and matched pricing tiers: **Card vs Card** (1x Blackhole P150 `~$1,400` vs 1x RTX PRO 6000 Blackwell S `$12,500` anchor, `$10k-$16.7k` band) and **Workstation vs Workstation** (4-chip QuietBox 2 `$10,000` vs 1x RTX PRO 6000 complete workstation `$17,500`). Across every stage, 1x Blackhole P150 delivers **3.61x to 16.38x per dollar** vs 1x RTX PRO 6000 S even against custom on-GPU PyTorch optimizations and `-Serial 1` batch mode, while beating 1x RTX PRO 6000 S raw on `ClassRanker B=64` (`1.29x`), `Box-256 fp32` 2D FFT (`1.14x`), `MotionCor3` CLI (`1.24x-1.54x`), and all stock upstream neural pipelines (`1.83x-9.77x`).

| Workload (Strict E2E Timing Boundary) | 1x Blackhole | 1x RTX PRO 6000 Stock | 1x RTX PRO 6000 Best Fair | 1-Chip Raw vs Fair | Card vs Card Perf/$ (P150 `$1.4k` vs `$12.5k`) | Workstation Perf/$ (4x QB2 `$10k` vs 1x WS `$17.5k`) |
|---|---:|---:|---:|---:|---:|---:|
| **RELION `ClassRanker v1.0` `B=64`** | **244.2k cls/s** | 111.8k cls/s | 189.5k cls/s (`fp16`) | **1.29x** (**2.18x** stock) | **11.50x/$** (`9.20-15.37x`) | **9.02x/$** |
| **RELION `ClassRanker v1.0` `B=256`** | **334.6k cls/s** | n/a | 324.6k cls/s (`fp16`) | **1.03x** | **9.20x/$** (`7.36-12.29x`) | **7.22x/$** |
| **2D FFT `box=256` C2C** (on-device) | **794.0k img/s** | 698.9k (`fp32`) | **1,285.4k img/s** (`fp16`) | 0.62x (**1.14x** `fp32`) | **5.52x/$** (**10.14x** `fp32`) | **4.32x/$** |
| **MotionCor3 EMPIAR-10424 `.eer` `1x1` / `5x5`** | 1.240 / 1.633 s | 1.905 / 2.046 s (CLI) | **0.945 / 1.030 s** (`-Serial 1`) | 0.76x / 0.63x (**1.54x / 1.25x** CLI) | **6.81x / 5.63x/$** | **5.34x / 4.43x/$** |
| **MotionCor3 `40x4096^2` MRC `1x1` / `5x5`** | 1.193 / 1.441 s | 1.125 / 1.780 s (CLI) | **0.665 / 0.787 s** (internal) | 0.56x / 0.55x (`0.94x / 1.24x` CLI) | **4.98x / 4.88x/$** (`8.42x / 11.03x` CLI) | **3.90x / 3.83x/$** |
| **Topaz-Denoise `unet` / `unet-small`** (`3838x3710`) | **0.139 / 0.132 s** | 1.006 / 0.975 s | 0.160 / 0.159 s (on-GPU `fp16`; `0.213 / 0.215 s` `cpu_prep`) | **1.15x / 1.20x** (`1.53x / 1.63x` `cpu_prep`) | **10.28x / 10.75x/$** | **8.06x / 8.43x/$** |
| **Topaz `resnet8_u64`** (`s=4` / `s=8`) | 569.2 / 233.5 mic/s | 173.1 / 61.1 mic/s | **681.3 / 277.9 mic/s** | 0.84x / 0.84x (**3.29x / 3.82x** stock) | **7.46x / 7.50x/$** | **5.85x / 5.88x/$** |
| **Blush RELION hook `182^3`** (stock hook) | **0.664 s** | 1.217 s | 1.217 s (stock hook) | **1.83x** | **16.38x/$** | **12.83x/$** |
| **Blush 3D U-Net `128^3` / `192^3` / `256^3` / `360^3`** | 0.060 / 0.249 / 0.620 / 1.904 s (E2E; model only 0.049 / 0.197 / 0.475 / 1.536 s) | 0.581 / 2.115 / 4.301 / 14.024 s | **0.027 / 0.101 / 0.255 / 0.841 s** (on-GPU; `0.113 / 0.341 / 0.719 / 2.201 s` `cpu_prep`) | 0.40x-0.46x (**1.16x-1.90x** `cpu_prep`, **6.93x-9.77x** stock) | **3.61x-4.08x/$** (`10.32x-16.99x` `cpu_prep`) | **2.82x-3.20x/$** |
| **Bayesian Polish `128x40`** (CPU-only in RELION) | **28,854 fr/s** | 1,861 fr/s (32c host) | 1,861 fr/s (CPU-only) | **15.50x** vs host CPU | n/a | **108.5x/$** (4-chip QB2, `62.0x` raw) |
| **CTF Refine `256`** defocus / all 4 (CPU-only) | **3,933 / 2,704 ptcl/s** | 226 / 125 ptcl/s (32c host) | 226 / 125 ptcl/s (CPU-only) | **17.39x / 21.56x** vs host CPU | n/a | **121.8x / 150.9x/$** (4-chip QB2, `69.6x / 86.2x` raw) |

On single-card raw speed, 1x RTX PRO 6000 Blackwell S (600 W, 1,792 GB/s GDDR7) leads 1x Blackhole (~512 GB/s GDDR6) on custom on-GPU Blush (`0.70-0.76 ms/blk` vs `1.65-1.82 ms/blk`, while Blackhole beats RTX PRO 6000 `cpu_prep` by `1.16x-1.90x` and the stock RELION hook by `1.83x`), bandwidth-bound `fp16` 2D FFT (`1.285M` vs `794k img/s`), Topaz (`1.19x-1.20x`), and `-Serial 1` EER MotionCor3 (`1.31x-1.59x`), while 1x Blackhole beats 1x RTX PRO 6000 Blackwell S raw on Topaz-Denoise (`1.15x-1.20x`), `ClassRanker v1.0` (`1.29x` `B=64` / `1.03x` `B=256`), `Box-256 fp32` 2D FFT (`1.14x`), and Blush RELION hook (`1.83x`), and retains a **3.6x to 16.4x per-dollar advantage** across every stage.

## Summary: Single-Chip / Workstation (1x Blackhole vs 1x NVIDIA H100)

On a workstation per-chip basis (`$2,500/chip` in a `$10k` QuietBox 2 vs `$25,000` H100 PCIe, using the faster H100 SXM5 raw timings), every stage in `tt-cryo` delivers **3.75x to 38.28x per dollar vs 1x H100 PCIe**, and 1x Blackhole beats 1x H100 SXM5 raw on MotionCor3 (`1x1` and `5x5` MRC and real `.eer`), all 6 RELION workloads (`Class2D` EM and VDAM, `Class3D` 40 A and 15 A, `InitialModel` VDAM, and `Refine3D` MPI 64 px), all 4 Blush 3D U-Net sizes (`128^3` through `360^3`) plus the RELION hook, Topaz-Denoise (`unet` and `unet-small`), `ClassRanker v1.0` (`B=64` and `B=256`), and CPU-only Bayesian Polishing / CTF Refinement.

| Workload | 1x Blackhole | 1x H100 Stock | 1x H100 Best Fair | Raw vs Fair | Workstation Perf/$ (QuietBox 2 vs H100 PCIe) | Server Perf/$ (Galaxy vs DGX H100*) |
|---|---:|---:|---:|---:|---:|---:|
| **MotionCor3 `40x4096^2` `1x1` MRC** | **1.19 s** (3,018 mov/h) | 3.055 s (1,179 mov/h) | 3.055 s (native CUDA) | **2.56x** | **25.61x** | **34.92x*** |
| **MotionCor3 `40x4096^2` `5x5` MRC** | **1.44 s** (2,498 mov/h) | 3.155 s (1,141 mov/h) | 3.155 s (native CUDA) | **2.19x** | **21.90x** | **29.86x*** |
| **RELION `Class2D` EM 1k** (`256 px, K=50, 2 it`) | **6.52 s** | 9.55 s | 9.35 s (`--j 8 --preread`) | **1.43x** | **14.34x** | coupled job |
| **RELION `Class2D` VDAM 1k** (`256 px, K=50, 10 it`) | **12.14 s** | 22.98 s | 21.10 s (`--j 8 --preread`) | **1.74x** | **17.39x** | coupled job |
| **RELION `Class3D` 40 A** (`256 px, K=3, 200 ptcls`) | **9.63 s** | 11.79 s | 11.57 s (`--j 8 --preread`) | **1.20x** | **12.02x** | coupled job |
| **RELION `Class3D` 15 A** (`256 px, K=3, 400 ptcls`) | **13.55 s** | 17.54 s | 16.88 s (`--j 8 --preread`) | **1.25x** | **12.47x** | coupled job |
| **RELION `InitialModel` VDAM** (`64 px, 500 ptcls`) | **12.17 s** (`12.08 s` min) | 15.06 s | 13.79 s (`--j 8 --preread`) | **1.13x** (**1.24x** vs stock) | **11.33x** | coupled job |
| **RELION `Refine3D` MPI** (`64 px`, 1x BH vs 1x H100) | **9.38 s** | 26.08 s | 20.94 s (`--j 8 --preread`) | **2.23x** | **22.32x** | coupled job |
| **Blush RELION hook `182^3`** (EMPIAR-11807 88 kDa) | **0.664 s** | 2.31 s | 2.31 s (stock hook) | **3.48x** | **34.82x** | **47.48x*** |
| **Blush 3D U-Net `128^3`** (27 blk) | **0.060 s** (E2E) | 0.785 s | 0.160 s (`B=16`) | **2.69x** (**13.18x** vs stock) | **26.93x** | **36.72x*** |
| **Blush 3D U-Net `192^3`** (117 blk) | **0.249 s** (E2E) | 4.097 s | 0.680 s (`B=16`) | **2.73x** (**16.46x** vs stock) | **27.33x** | **37.28x*** |
| **Blush 3D U-Net `256^3`** (287 blk) | **0.620 s** (E2E) | 9.002 s | 2.375 s (`B=16`) | **3.83x** (**14.51x** vs stock) | **38.28x** | **52.20x*** |
| **Blush 3D U-Net `360^3`** (913 blk) | **1.904 s** (E2E) | 32.588 s | 4.521 s (`B=16`) | **2.37x** (**17.12x** vs stock) | **23.75x** | **32.38x*** |
| **Topaz-Denoise `unet`** (`3838x3710`) | **0.139 s** (`1280+96` tiled) | 1.100 s | 0.302 s (full-frame `fp16`) | **2.17x** (**7.91x** vs stock) | **21.72x** | **29.63x*** |
| **Topaz-Denoise `unet-small`** (`3838x3710`) | **0.132 s** (`1280+96` tiled) | 1.054 s | 0.292 s (full-frame `bf16`) | **2.21x** (**7.98x** vs stock) | **22.13x** | **30.17x*** |
| **Topaz `resnet8_u64` strided `s=4`** | 569.21 mic/s | 138.21 mic/s | **718.72 mic/s** (`bf16 B=16`) | 0.79x (**4.12x** vs stock) | **7.92x** | **10.80x*** |
| **Topaz `resnet8_u64` dense `s=8`** | 233.48 mic/s | 44.57 mic/s | **325.17 mic/s** (`bf16 B=8`) | 0.72x (**5.24x** vs stock) | **7.19x** | **9.79x*** |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **244,154 / 334,570 cls/s** | 58,601 cls/s (`B=64`) | 133,686 (`B=64`) / 215,359 (`B=256`) | **1.83x / 1.55x** | **18.27x / 15.54x** | **24.90x / 21.18x*** |
| **2D FFT box=256 C2C** (on-device) | 794.0k img/s | 1,401.7k (fp32) | **2,113.4k img/s** (fp16) | 0.38x | **3.75x** | **5.12x*** |
| **Bayesian Polish `128x40`** (CPU-only in RELION) | **28,854 fr/s** | 761 fr/s (224-core Xeon) | 761 fr/s (CPU-only) | **37.9x** vs host CPU | n/a | n/a |
| **CTF Refine `256`** defocus / all 4 (CPU-only) | **3,933 / 2,704 ptcl/s** | 113 / 64 ptcl/s (Xeon) | 113 / 64 ptcl/s (CPU-only) | **34.9x / 42.4x** vs host CPU | n/a | n/a |

Where 1x H100 SXM5 wins on raw single-chip latency: large-batch Topaz picking (`s=4`, `s=8`) and HBM3-bandwidth-bound Box-256 2D FFT (where Blackhole hits 99.9% of physical GDDR6 roofline at `794.0k img/s`), while Blackhole still leads by **3.75x to 7.92x/$** (QuietBox 2 vs H100 PCIe) and **5.12x to 10.80x/$** (Galaxy vs DGX H100).

## Summary: Single-Chip / Workstation (1x Blackhole vs 1x NVIDIA A100)

| Workload | 1x Blackhole | 1x A100 Stock | 1x A100 Best Fair | Raw vs Fair | Workstation Perf/$ (QuietBox 2 vs A100 PCIe) | Server Perf/$ (Galaxy vs DGX A100*) |
|---|---:|---:|---:|---:|---:|---:|
| **EMPIAR-10028 `Refine3D`** (32x Galaxy vs 8x A100) | **675.8 s** | n/a | 2,782.7 s (1x: 8,180 s) | **4.12x** | n/a | **6.55x** (measured) |
| **RELION `Class2D` EM 1k** (`256 px, K=50, 2 it`) | **6.52 s** | 19.66 s | 18.84 s (`--j 16 --preread`) | **2.89x** | **11.57x** | coupled job |
| **RELION `Class2D` VDAM 1k** (`256 px, K=50, 10 it`) | **12.14 s** | 47.11 s | 47.11 s (`--j 4`) | **3.88x** | **15.53x** | coupled job |
| **RELION `Class3D` 40 A** (`256 px, K=3, 200 ptcls`) | **9.63 s** | 23.70 s | 22.87 s (`--j 16 --preread`) | **2.38x** | **9.51x** | coupled job |
| **RELION `Class3D` 15 A** (`256 px, K=3, 400 ptcls`) | **13.55 s** | 34.35 s | 32.07 s (`--j 16 --preread`) | **2.37x** | **9.47x** | coupled job |
| **RELION `InitialModel` VDAM** (`64 px, 500 ptcls`) | **12.17 s** | 44.64 s | 44.64 s (`--j 4`) | **3.67x** | **14.67x** | coupled job |
| **RELION `Refine3D` MPI** (`64 px`, 1x BH vs 1x A100) | **9.38 s** | 42.40 s | 41.86 s (`--j 8 --preread`) | **4.46x** | **17.85x** | coupled job |
| **Blush RELION hook `182^3`** (EMPIAR-11807 88 kDa) | **0.664 s** | 2.33 s | 2.33 s (stock hook) | **3.51x** | **14.04x** | **22.35x*** |
| **Blush 3D U-Net `128^3`** (27 blk) | **0.060 s** (E2E) | 1.05 s | 0.43 s (`fp16 B=16`) | **7.30x** (**17.57x** vs stock) | **29.21x** | **46.46x*** |
| **Blush 3D U-Net `192^3`** (117 blk) | **0.249 s** (E2E) | 3.29 s | 0.82 s (`fp16 B=16`) | **3.28x** (**13.20x** vs stock) | **13.13x** | **20.88x*** |
| **Blush 3D U-Net `256^3`** (287 blk) | **0.620 s** (E2E) | 8.74 s | 2.50 s (`fp16 B=16`) | **4.03x** (**14.08x** vs stock) | **16.13x** | **25.65x*** |
| **Blush 3D U-Net `360^3`** (913 blk) | **1.904 s** (E2E) | 25.74 s | 6.53 s (`fp16 B=16`) | **3.43x** (**13.52x** vs stock) | **13.71x** | **21.82x*** |
| **RELION `ClassRanker v1.0`** (`B=64` / `B=256`) | **244,154 / 334,570 cls/s** | 52,133 cls/s (`B=64`) | 67,955 (`B=64`) / 139,125 (`B=256`) | **3.59x** (`B=64`) / **2.40x** (`B=256`) | **14.37x / 9.62x** | **22.86x / 15.30x*** |
| **Topaz-Denoise `unet`** (`3838x3710`) | **0.139 s** (`1280+96` tiled) | 1.864 s (tiled) | 0.373 s (full-frame `fp16`) | **2.68x** (**13.41x** vs stock) | **10.74x** | **17.08x*** |
| **Topaz-Denoise `unet-small`** (`3838x3710`) | **0.132 s** (`1280+96` tiled) | 1.814 s (tiled) | 0.359 s (full-frame `fp16`) | **2.72x** (**13.74x** vs stock) | **10.88x** | **17.31x*** |
| **Topaz `resnet8_u64` strided `s=4`** | **569.21 mic/s** (`B=8`, `B=1`: 468.32) | 70.04 mic/s (`B=1`) | 312.43 mic/s (`fp16 B=8`) | **1.82x** (**8.13x** vs stock) | **7.29x** | **11.59x*** |
| **Topaz `resnet8_u64` dense `s=8`** | **233.48 mic/s** (`B=8`, `B=1`: 215.34) | 22.93 mic/s (`B=1`) | 132.43 mic/s (`bf16 B=8`) | **1.76x** (**10.18x** vs stock) | **7.05x** | **11.22x*** |
| **2D FFT box=256 C2C** (on-device) | **794.0k img/s** | 628.9k (fp32) | 1,064.7k (fp16) | 0.75x (**1.26x** vs fp32) | **2.99x** | **4.75x*** |

## 1. 3D Auto-Refinement: EMPIAR-10028 (80S Ribosome, 105,247 particles, box 360)

Measured end-to-end on one 32-chip Tenstorrent Blackhole Galaxy versus tuned 8-GPU NVIDIA servers (8x RTX PRO 6000 Blackwell S, 8x H200 SXM, and 8x A100 SXM4), with the GPUs on stock RELION 5.0 `7f45a711` plus the two GPU-side fixes and the Galaxy on the full TT-Cryo build ([what each side runs](#refine3d-what-each-side-runs)). Galaxy runs, environment and per-run timings live in [`results/relion_galaxy_32chip.json`](../results/relion_galaxy_32chip.json); raw 8x RTX PRO 6000 Blackwell S JSON lives in [`benchmarks/rtxpro6000/results_rtxpro6000_8x.json`](../benchmarks/rtxpro6000/results_rtxpro6000_8x.json).

| System | Config | Wall time | Galaxy Raw Ratio | Galaxy Per Dollar | Masked resolution | Active Clocks |
|---|---|---:|---:|---:|---:|---|
| 8x NVIDIA RTX PRO 6000 Blackwell S ($150k) | 17 ranks, `--j 12 --pool 100`, MPS on, `sm_120`, 2x EPYC 9575F | **747.1 s** (12m 27s, 27 it) | **1.11x** | **1.51x** (`1.41-1.71x` band) | **3.259 A** (3.954 A unmasked) | SM 2,257 to 2,422 MHz (med 2,362) |
| 1x Tenstorrent Blackhole Galaxy (32 chips, $110k) | TT-Cryo build, 9 ranks over 32 chips (run140) | **675.8 s** (11m 16s, 27 it) | `1.00x` | `1.00x` | **3.238 A** (all 3 FSC gates pass) | AICLK min 1,281 MHz, 0 samples under 1,200 |
| 8x NVIDIA H200 SXM ($350k) | 17 ranks, `--j 12 --pool 100`, MPS on, `sm_90`, 224-vCPU Xeon | 1,647.9 s (s1, 29 it) / 1,776.4 s (s0, 30 it) | **2.44x / 2.63x** | **7.76x / 8.36x** | 3.954 A unmasked | n/a |
| 8x NVIDIA A100 SXM4 ($175k) | 17 ranks, `--j 11 --pool 100`, MPS on | 2,782.7 s (46m 23s) | **4.12x** | **6.55x** | 3.227 to 3.270 A (seed band) | n/a |
| 1x NVIDIA A100 SXM4 | Tuned single-GPU RELION 5.0 | 8,180 s (2h 16m) | **12.10x** | n/a | 3.24 A | n/a |

Measured GPU-only power: 8x RTX PRO 6000 Blackwell S averaged 1,314.1 W (164.3 W/GPU, 0.273 kWh GPU-only over 747.1 s); 8x H200 SXM averaged 786.6 W (98.3 W/GPU); 8x A100 drew 507.3 W (0.39 kWh GPU-only). Galaxy Blackhole is rated at 8 to 10 kW system average (1.5 to 1.9 kWh system energy over 675.8 s).

## 2. RELION-5 Classification & InitialModel (1x Blackhole vs 1x A100 SXM4 & 16-Core CPU)

Measured on one Blackhole p300c card (`workstation` preset with warm kernel cache; `results/relion_blackhole.json`), 1x NVIDIA A100 SXM4 (`benchmarks/a100/results_a100.json`, same RELION 5.0 SHA `7f45a711` and CPU patches), and unpatched 16-core CPU RELION 5.0 (`--j 16 --cpu`, or `--j 8 --cpu` for 64 px `InitialModel`).

| Job | Dataset / Size | 1x Blackhole | 1x A100 Best Fair | 16-Core CPU | vs A100 Raw | Parity vs CPU | Active AICLK |
|---|---|---:|---:|---:|---:|---|---|
| `Class2D` EM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 2 iters | **6.52 s** (`dev=1.01 s`) | 18.84 s | 31.33 s | **2.89x** | Agreement 1.0000, psi MAD 0.0 deg, corr 1.0000 | 1350 MHz |
| `Class2D` VDAM (`K=50`, 1k ptcls) | 256 px, 1,000 ptcls, 10 iters | **12.14 s** (`dev=1.71 s`) | 47.11 s | 98.40 s | **3.88x** | Agreement 1.0000, classes PCC 0.999998 | 1350 MHz |
| `Class3D` (`K=3`, 40 A) | 256 px, 200 ptcls, 2 iters | **9.63 s** (`dev=1.41 s`) | 22.87 s | 20.13 s | **2.37x** | Agreement 1.0000, map Pearson 1.0000, FSC 1.0000 | 1350 MHz |
| `Class3D` (`K=3`, 15 A) | 256 px, 400 ptcls, 3 iters | **13.55 s** (`dev=3.78 s`) | 32.07 s | 37.67 s | **2.37x** | Agreement 1.0000, map Pearson 1.0000, FSC 1.0000 | 1337 to 1350 MHz |
| `InitialModel` VDAM | 64 px tutorial, 500 ptcls, 20 iters | **12.17 s** (`dev=5.84 s`) | 44.64 s | 87.34 s | **3.67x** (**14.67x/$** PCIe) | Map Pearson 1.0000, FSC (>15 A) 1.0000 | 1325 to 1350 MHz |
| `Refine3D` MPI (`-np 3`) | 64 px tutorial, 500 ptcls | **9.38 s** (1 chip, `dev=0.22 s`) | 41.86 s (1 GPU) | n/a | **4.46x** (**17.85x/$** PCIe) | Full/half Pearson 1.0000, FSC 1.0000, 8.71 A | 1350 MHz |

Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default) collapses all `K` classes per particle into one device call, pairs a compiled OpenMP C reference projector (`project_2d_multi_c`) with an on-chip shift-basis cache and blocked dense-output transpose, and uses `HiFi4` on the 2D multi-class path while keeping 3D coarse passes on Ozaki (`COARSE_HIFI4=0`) with tight row-bucket padding (`tight_rows=True`), production 2-CQ D2H pipelining, and a fused FP32 `shift_turn_combine_reim` kernel for exact 1.0000 map parity at 15 A. Combining that with the lock-free TLS small-volume backprojector (`integrations/relion/relion5-bp-tls.patch`), the host fast-path patches (`integrations/relion/relion5-host-fast.patch`, `integrations/relion/relion5-host-fast-w25.patch`), and multi-client 1-chip MPI sharing (`device_server.py --listen`), 1x Blackhole beats 1x H100 SXM5 raw on all 6 RELION-5 jobs (`Class2D` EM at **6.52 s** [`1.43x` raw vs H100, `2.89x` raw vs A100], `Class2D` VDAM at **12.14 s** [`1.74x` raw vs H100, `3.88x` raw vs A100], `Class3D` 40 A/15 A, `InitialModel` VDAM at **12.17 s** [`1.13x` raw vs H100, `3.67x` raw vs A100], and 64 px `Refine3D` MPI at **9.38 s** [`2.23x` raw vs H100, `4.46x` raw vs A100]). On Box-360 EMPIAR-10028, the fused `shift_turn_combine_reim` kernel and host fast paths cut Galaxy-weighted top-6 coarse buckets by **28.1%** (`423.5 -> 304.7 s`, up to `2.78x` at `P=51177`).

## 3. Blush 3D U-Net Regularization & Small-Particle (<100 kDa) Validation

Measured on EMPIAR-11807 / EMD-17754 (88 kDa Human CAK-CT7030 kinase, `strides=32`) on one Blackhole chip (`benchmarks/blush/results_blackhole.json`, `benchmarks/empiar_11807/results_blackhole.json`) versus 1x NVIDIA A100 SXM4 (`benchmarks/a100/results_a100.json`) and 8-thread CPU PyTorch.

| Box / Test | Blocks | 1x Blackhole | 1x A100 Stock | 1x A100 Fair (`fp16 B=16`) | 8-thr CPU | Volume PCC | FSC mean | Active AICLK |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 128^3 | 27 | **0.060 s** E2E (0.049 s model, 1.82 ms/blk) | 1.05 s (20.3 ms/blk) | 0.43 s (2.19 ms/blk) | 3.31 s | 0.999572 | 0.999668 | 1350 MHz |
| 192^3 | 117 | **0.249 s** E2E (0.197 s model, 1.68 ms/blk) | 3.29 s (20.2 ms/blk) | 0.82 s (2.11 ms/blk) | 14.14 s | 0.999822 | 0.999874 | 1312 to 1350 MHz |
| 256^3 | 287 | **0.620 s** E2E (0.475 s model, 1.65 ms/blk) | 8.74 s (20.7 ms/blk) | 2.50 s (2.20 ms/blk) | 24.58 s | 0.999463 | 0.999236 | 1331 to 1350 MHz |
| 360^3 (non-32) | 913 | **1.904 s** E2E (1.536 s model, 1.68 ms/blk) | 25.74 s (20.5 ms/blk) | 6.53 s (2.15 ms/blk) | 0.79 s/1-blk ref | 0.999906 (center64) | 0.999917 (center64) | 1331 to 1350 MHz |
| EMPIAR-11807 88 kDa (`182^3`) | 81 | **0.531 s** (0.481 s model) | 1.94 s (63 blk) | 0.88 s (63 blk) | 8.65 s | 0.999879 / 0.999880 | 0.9993 / 0.9996 | 1343 to 1350 MHz |
| EMPIAR-11807 low-SNR (1.5x noise) | 81 | Recovers 8.33 A -> **3.007 A** | **3.007 A** | **3.007 A** | **3.007 A** | 0.999700 / 0.999707 | 0.9997 | 1337+ MHz |
| RELION-5 `external_reconstruct.star` hook | 81 | **0.664 s** (`mode=refine`) | 2.33 s (63 blk stock) | 2.33 s (stock hook) | n/a | Verified E2E (0 NaNs) | n/a | 1346 MHz med |

On 1x Blackhole, with end-to-end time on both sides (volume in, volume out), Blush beats stock upstream `relion-blush` on A100 raw across every volume size (13.20x to 17.57x, and 3.51x on the RELION external reconstruct hook), beats custom batched `fp16 B=16` A100 raw across all four volume sizes (`128^3`: 7.30x, `192^3`: 3.28x, `256^3`: 4.03x, `360^3`: 3.43x), beats H100 SXM5 fair `B=16` raw across all four sizes (`128^3`: 2.69x, `192^3`: 2.73x, `256^3`: **3.83x faster** at `0.620 s` vs `2.375 s`, `360^3`: 2.37x at `1.904 s` vs `4.521 s`), beats RTX PRO 6000 `cpu_prep` (`1.16x-1.90x`) and the stock RELION hook (`1.83x`), and beats A100 fair per dollar on both workstation (`13.13x to 29.21x/$` QuietBox 2 vs A100 PCIe) and server (`20.88x to 46.46x/$` Galaxy vs DGX A100) tiers. The Blackhole model-only times (0.049 / 0.197 / 0.475 / 1.536 s) are listed for reference; every ratio above uses end-to-end time. See [`docs/blush.md`](blush.md).

## 4. Picking, Denoising, and 2D Class Ranking (1x Blackhole vs 1x A100 SXM4 & CPU)

Measured on real RELION 5.0 tutorial micrographs (`3838x3710`) and 2D class averages (`results/pick_denoise_rank_qb2.json` vs `benchmarks/a100/results_a100.json`).

| Model | Mode | Parity vs PyTorch fp32 | 1x Blackhole | 1x A100 Stock | 1x A100 Best Fair | CPU baseline | Active AICLK |
|---|---|---|---:|---:|---:|---:|---|
| Topaz `resnet8_u64` | Strided (`scale=4`) | PCC 0.999863, F1 0.9877 | **569.21 mic/s** (`B=8`, `B=1`: 468.32) | 70.04 mic/s (`B=1`) | 312.43 mic/s (`fp16 B=8`) | 2.53 mic/s | 1268 to 1350 MHz |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`) | PCC 0.999823, F1 0.9957 | **233.48 mic/s** (`B=8`, `B=1`: 215.34) | 22.93 mic/s (`B=1`) | 132.43 mic/s (`bf16 B=8`) | 0.97 mic/s | 1250 to 1350 MHz |
| Topaz-Denoise `unet` | `3838x3710` full micrograph | PCC 0.999975, 61.15 dB | **0.139 s** (`1280+96` tiled) | 1.864 s (`512+128` tiled) | 0.373 s (full-frame `fp16`) | 40.30 s (est) | 1318 to 1350 MHz |
| Topaz-Denoise `unet-small` | `3838x3710` full micrograph | PCC 0.999972, 62.95 dB | **0.132 s** (`1280+96` tiled) | 1.814 s (`512+128` tiled) | 0.359 s (full-frame `fp16`) | 33.97 s (est) | 1318 to 1350 MHz |
| RELION `ClassRanker v1.0` | `B=64` / `B=128` / `B=256` | PCC 0.999947, 100% match | **244,154 / 288,815 / 334,570 cls/s** | 52,133 cls/s (`B=64`) | 67,955 (`B=64`) / 139,125 (`B=256`) | 3,057.6 cls/s | 1350 MHz |

Every neural stage beats best-fair NVIDIA A100 both raw (**1.76x to 7.30x**) and per dollar on both workstation (QuietBox 2 vs A100 PCIe) and server (Galaxy vs DGX A100) tiers. Topaz-Denoise `unet` / `unet-small` beats full-frame `fp16`/`bf16` H100 raw (**2.17x / 2.21x**) and A100 raw (**2.68x / 2.72x**, and **13.41x / 13.74x** vs stock tiled `topaz denoise` on A100), delivering **21.72x / 22.13x/$** (QuietBox 2 vs H100 PCIe) and **29.63x / 30.17x/$** (Galaxy vs DGX H100). `ClassRanker v1.0` beats H100 fair raw at both `B=64` (`244.2k` vs `133.7k cls/s`, **1.83x raw**, **18.27x/$** QuietBox 2 vs H100 PCIe, **24.90x/$** Galaxy vs DGX H100) and `B=256` (`334.6k` vs `215.4k cls/s`, **1.55x raw**, **15.54x/$** PCIe, **21.18x/$** Galaxy vs DGX H100), and beats A100 fair raw at both `B=64` (**3.59x raw**) and `B=256` (**2.40x raw**). Topaz strided `scale=4` (`569.21 mic/s`, **1.82x raw** vs `fp16 B=8` A100, **7.92x/$** QuietBox 2 vs H100 PCIe, **10.80x/$** Galaxy vs DGX H100) and Topaz dense `scale=8` (`233.48 mic/s`, **1.76x raw** vs `bf16 B=8` A100, **7.19x/$** QuietBox 2 vs H100 PCIe, **9.79x/$** Galaxy vs DGX H100) also beat A100 raw and lead H100 per dollar on both workstation and server tiers.

## 5. 2D FFT Primitive & Large FP32 cuFFT Reference

### Box-256 2D FFT (C2C, on-device traced)

- **Blackhole p300c (1 chip):** **794,050 images/s** (`416.31 GB/s`, 99.9% of physical GDDR6 roofline `794.8k img/s` at `nimg=128`, 17.73 ms/batch; `755,623 img/s` at `nimg=64`; AICLK 1350 MHz, bf16 storage with fp32 accumulation, `results/fft2d_blackhole.json`).
- **1x NVIDIA H100 SXM5 (cuFFT):** 1,401,700 images/s (fp32) and 2,113,400 images/s (fp16); Blackhole reaches **3.75x/$** (QuietBox 2 vs H100 PCIe) and **5.12x/$** (Galaxy vs DGX H100) vs fp16 cuFFT.
- **1x NVIDIA A100 SXM4 (cuFFT):** 628,900 images/s (fp32) and 1,064,700 images/s (fp16); Blackhole beats A100 fp32 raw (**1.26x**) and reaches **2.99x/$** (QuietBox 2 vs A100 PCIe) and **4.75x/$** (Galaxy vs DGX A100) vs fp16 cuFFT.
- **Accuracy:** relative L2 error 7.0e-3 vs `numpy.fft.fft2` (0.0000 A shift in simulated gold-standard FSC 0.143, 0 NaNs).

### Large FP32 2D FFT & Blackhole MotionCor3 (`benchmarks/motioncor3/results_blackhole.json`)

Measured on 1x Blackhole p300c at verified active AICLK 1337 to 1350 MHz (median 1350 MHz), alongside 1x NVIDIA H100 SXM5 (`benchmarks/h100/results_h100.json`) and 1x NVIDIA A100 SXM4 FP32 cuFFT (`benchmarks/a100/results_a100.json`):

| Shape / Detector | BH FP32 `rfft2` (ms) | BH FP32 rel L2 | BH Fast `rfft2` (ms) | A100 FP32 cuFFT (ms) | H100 FP32 cuFFT (ms) | Active AICLK |
|---|---:|---:|---:|---:|---:|---|
| `512x512` (5x5 patch) | 4.59 | 1.79e-5 | 1.34 | 0.0046 (`B=25`) | 0.0024 (`B=25`) | 1350 MHz |
| `1024x1024` | 8.27 | 1.78e-5 | 2.30 | 0.0160 (`B=16`) | 0.0080 (`B=16`) | 1350 MHz |
| `2048x2048` (alignment XCF) | 29.01 | 1.70e-5 | 6.72 | 0.0658 (`B=8`) | 0.0324 (`B=8`) | 1350 MHz |
| `4096x4096` (Falcon4 / EER) | 112.86 | 1.65e-5 | 24.73 | 0.3268 / 0.2763 (`B=1`/`8`) | 0.1627 / 0.1270 (`B=1`/`8`) | 1343 to 1350 MHz |
| `4092x5760` (K3) | 193.09 | 1.36e-5 | 33.06 | 0.8821 / 0.8841 (`B=1`/`4`) | 0.4434 / 0.4241 (`B=1`/`4`) | 1337 to 1350 MHz |

End-to-end Blackhole MotionCor3 (`tt-cryo motioncorr --backend blackhole`, `40x4096x4096` movie, active AICLK 1343 to 1350 MHz, median 1350 MHz) vs native UCSF MotionCor3 CUDA on 1x NVIDIA H100 SXM5 (SM clock 1830 MHz):

| Mode | 1x Blackhole | 1x H100 SXM5 (Native CUDA) | 4-Chip QuietBox 2 Throughput | Shift RMS vs CPU | Dose-Weighted PCC | Active AICLK |
|---|---:|---:|---:|---:|---:|---|
| Global (`1x1`) | **1.19 s/movie** | 3.055 s/movie (1,179 mov/hr) | **12,071.5 movies/hr** | 0.0007 px | 0.999998 | 1350 MHz |
| Patch (`5x5`) | **1.44 s/movie** | 3.155 s/movie (1,141 mov/hr) | **9,993.3 movies/hr** | 0.0014 px | 0.999975 | 1343 to 1350 MHz |

This easily outpaces microscope-side 500 to 1,000 movies/hr acquisition on a 4-chip QuietBox 2 (10.19x / 12.50x faster than 16-core CPU, and **2.56x / 2.19x faster raw** than native UCSF MotionCor3 on 1x H100 SXM5) with sub-0.002 px shift parity against CPU reference. On real 5-movie EMPIAR-10424 Falcon 4 `.eer` movies on 1x Blackhole (active AICLK 1343 to 1350 MHz), Blackhole runs `1x1` in **1.24 s** (`2.77x` raw vs H100 `3.44 s`, `0.01022 px` median shift error vs native CUDA MotionCor3, DW PCC `0.9970`) and `5x5` in **1.63 s** (`2.09x` raw vs H100 `3.41 s`, `0.04402 px` median shift error); across 4 chips end-to-end (including disk EER decode, gain, dose weighting, and async MRC write), QuietBox 2 sustains **3,095 movies/hr** (`2,683 mov/hr` cold 32-movie batch, `5,158 mov/hr` compute capacity) with **0.01027 px** pooled median shift agreement (dose-weighted PCC `0.99943` mean). Blackhole `.eer` figures: [`benchmarks/motioncor3/results_eer_blackhole.json`](../benchmarks/motioncor3/results_eer_blackhole.json); the 4-chip run predates the wave-26 kernels, so it is a conservative figure. Native H100 SXM5 reference timings for K2 (`3838x3710`, 24 fr: 2.06 / 2.14 s), K3 (`5760x4092`, 40 fr: 3.90 / 4.01 s), and real EMPIAR-10424 Falcon 4 `.eer` movies (3.44 / 3.41 s, 1,046 / 1,055 mov/hr) are recorded in [`benchmarks/h100/results_h100.json`](../benchmarks/h100/results_h100.json).

## 6. Bayesian Polishing & CTF Refinement (1x Blackhole vs 16-Core Host CPU)

Measured on 1x Blackhole p300c (QuietBox 2, active AICLK 1350 MHz, min sampled >= 1312 MHz) versus the float64 16-core host CPU reference (`results/polish_ctf_qb2.json`). Full usage and parity breakdown live in [`docs/polish-ctf.md`](polish-ctf.md).

| Workload | 1x Blackhole | 16-Core CPU | 1-Chip Speedup | 100k Particles (1x Blackhole / 4x QuietBox 2 / 32x Galaxy) | Parity vs fp64 |
|---|---:|---:|---:|---:|---|
| Polish `box 128`, 40 fr (256 ptcl) | **0.35 s** (28,854 fr/s) | 11.77 s (870 fr/s) | **33.17x** (17.27x xcorr) | 2.3 / 0.6 / 0.07 min | Shift RMS 0.00037 px, PCC 0.999999 |
| Polish `box 256`, 40 fr (128 ptcl) | **0.37 s** (13,729 fr/s) | 18.67 s (274 fr/s) | **50.05x** (46.09x xcorr) | 4.9 / 1.2 / 0.15 min | Shift RMS 0.00035 px, PCC 0.999999 |
| CTF Refine `box 256`, defocus (1,024 ptcl) | **0.26 s** (3,933 ptcl/s) | 5.87 s (174 ptcl/s) | **22.55x** | 0.4 / 0.1 / 0.01 min | Defocus RMS 0.0150 A, 0 NaNs |
| CTF Refine `box 256`, all 4 modes (1,024 ptcl) | **0.38 s** (2,704 ptcl/s) | 10.16 s (101 ptcl/s) | **26.82x** | 0.6 / 0.15 / 0.02 min | Beam tilt 0.000002 mrad, mag 0.000005% |
