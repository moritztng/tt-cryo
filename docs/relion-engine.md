# RELION-5 Engine on Tenstorrent

`tt-cryo` extends RELION 5's expectation step (`src/acc/tt`) across single-particle classification, ab-initio model generation, and 3D auto-refinement on Tenstorrent hardware.

## Supported RELION-5 stages

| CLI command | RELION-5 job | Algorithm | Multi-class |
|---|---|---|---|
| `tt-cryo classify2d` | `Class2D` | EM or VDAM (`--vdam`) | Yes (up to 256 resident classes) |
| `tt-cryo init-model` | `InitialModel` | VDAM (`--vdam`, `--denovo_3dref`) | Yes |
| `tt-cryo classify3d` | `Class3D` | Multi-class / decoy EM | Yes (up to 256 resident classes) |
| `tt-cryo refine` | `Refine3D` | Gold-standard 3D auto-refine (`--blush` optional) | Half-maps |

## Architecture summary

RELION 5 runs on the host CPU and forwards expectation-step projection and squared-difference scoring (`diff2Coarse`, `diff2Fine`) plus weighted backprojection through `integrations/relion/src_acc_tt/tt_bridge.cpp` into `tt_cryo.refine`.

Key components:

- **Resident E-step engine** (`tt_cryo/refine/resident.py`): keeps reference Fourier volumes and per-class models resident in Blackhole DRAM using an LRU cache (up to 256 models with 4 GiB headroom) and re-uploads transparently on eviction.
- **2D and 3D projection**: supports both 3D volumes (`Z > 0`) and 2D class references (`Z == 0`, exact bilinear slice interpolation).
- **Multi-chip and shared-chip device server** (`tt_cryo/refine/device_server.py`): fans particle batches across 1 to 4 Blackhole cards on a QuietBox 2 or 32 cards on a Blackhole Galaxy, and supports multi-client AF_UNIX socket sharing (`--listen`, `TT_RELION_SHARED_CHIP=auto`) so MPI worker ranks share one Blackhole chip cleanly.
- **Collision-resistant model keys**: hashes both strided and DC-origin Fourier samples so low-pass-filtered (`--ini_high`) and multi-class references never collide in cache.

See [resident-estep.md](resident-estep.md) and [particle-prep.md](particle-prep.md) for implementation details of the E-step and host preparation path.

## Runtime presets

Select a preset with `--preset`:

- `workstation` (default): 1 to 4 Blackhole cards (QuietBox 2). Enables the resident engine, fused direct fine-pass scoring (`TT_RELION_OWN_FORM=1`, `TT_RELION_OWN_DIRECT=1`, `TT_RELION_OWN_FOLD=1`), `TT_RELION_BATCH=16` and `TT_RELION_BATCH_WAIT_MS=1`, and keeps the exact Ozaki coarse scoring (default `TT_RELION_COARSE_HIFI4=0`) for multi-class `Class3D` parity. `InitialModel` runs (`--denovo_3dref`) use the HiFi4 coarse path (`TT_RELION_COARSE_HIFI4=2`).
- `galaxy`: 32-chip Blackhole Galaxy. Tunes batch sizing, candidate windows, and host worker threads for 32-card MPI runs.
- `cpu`: runs the RELION CPU fixes without opening a Tenstorrent device.

## CLI examples

```bash
# 2D classification with VDAM
tt-cryo classify2d --preset workstation --vdam --threads 16 -- \
  --i particles.star --o Class2D/job001/run --K 50 --particle_diameter 200 --iter 200

# Ab-initio 3D initial model
tt-cryo init-model --preset workstation --vdam --threads 16 -- \
  --i particles.star --o InitialModel/job002/run --denovo_3dref --K 1 --sym C1

# Multi-class 3D classification
tt-cryo classify3d --preset workstation --threads 16 -- \
  --i particles.star --ref initial.mrc --o Class3D/job003/run --K 3 --ini_high 40 --iter 25

# 3D auto-refinement with Blush regularization
tt-cryo refine --preset galaxy --ranks 3 --threads 16 --blush -- \
  --i particles.star --ref initial.mrc --o Refine3D/job004/run --auto_refine --split_random_halves
```

Append `--dry-run --json` to any command to inspect the resolved binary, MPI wrapper, and environment variables without running RELION.

## Verified parity and throughput

All Blackhole timings below were measured on a single Blackhole p300c card with live AICLK sampled during active E-step windows (1325 to 1350 MHz). Reference runs used unpatched CPU RELION 5 (`--j 16 --cpu`) on the same AMD EPYC host.

### 64 px end-to-end parity (RELION 5.0 tutorial dataset, 500 particles)

| Job | Metric vs CPU RELION 5 | Active AICLK |
|---|---|---|
| `Class2D` EM (`K=10`, 5 iters) | Class agreement 1.0000 (500/500), psi MAD 0.0 deg, weighted corr 1.0000 | 1350 MHz med |
| `Class2D` VDAM (`K=10`, 10 iters) | Class agreement 1.0000 (500/500), psi MAD 0.0 deg, weighted corr 1.0000 | 1343 to 1350 MHz |
| `Class3D` (`K=3`, 5 iters) | Class agreement 0.994, map Pearson 0.9952 / 0.9995 / 0.9997, FSC (>15 A) 0.978 to 0.996 | 1350 MHz med |
| `InitialModel` VDAM (20 iters) | Map Pearson 1.0000, FSC (>15 A) 1.0000 | 1350 MHz med |
| `Refine3D` MPI (`-np 3`, 1x shared BH) | Full/half-map Pearson 1.0000, FSC (>15 A) 1.0000 | 1343 to 1350 MHz |

### 256 px timed throughput (1x Blackhole vs 1x A100 SXM4 and 16-core CPU)

Per-dollar figures compare a QuietBox 2 chip (`$2,500`, a quarter of a `$10,000` 4-chip QuietBox) with an A100 PCIe (`$10,000`). Raw data: [`results/relion_blackhole.json`](../results/relion_blackhole.json), [`benchmarks/a100/results_a100.json`](../benchmarks/a100/results_a100.json).

| Job | 1x Blackhole | 1x A100 Best Fair | 16-core CPU | vs A100 Raw | Parity vs CPU |
|---|---:|---:|---:|---:|---|
| `Class2D` EM (`K=50`, 1,000 ptcls, 2 iters) | **6.52 s** (`dev=1.01 s`) | 18.84 s | 31.33 s | **2.89x** | Agreement 1.0000, weighted corr 1.0000 |
| `Class2D` VDAM (`K=50`, 1,000 ptcls, 10 iters) | **12.14 s** (`dev=1.71 s`) | 47.11 s | 98.40 s | **3.88x** | Agreement 1.0000, weighted corr 0.999999 |
| `Class3D` (`K=3`, 40 A, 200 ptcls, 2 iters) | **9.63 s** (`dev=1.41 s`) | 22.87 s | 20.13 s | **2.37x** | Agreement 1.0000, map Pearson 1.0000 |
| `Class3D` (`K=3`, 15 A, 400 ptcls, 3 iters) | **13.55 s** (`dev=3.78 s`) | 32.07 s | 37.67 s | **2.37x** | Agreement 1.0000, map Pearson 1.0000 |
| `InitialModel` VDAM (64 px, 500 ptcls, 20 iters) | **12.17 s** (`dev=5.84 s`) | 44.64 s | 87.34 s | **3.67x** (**14.67x/$**) | Map Pearson 1.0000, FSC (>15 A) 1.0000 |
| `Refine3D` MPI (64 px, 500 ptcls, `-np 3`) | **9.38 s** (`dev=0.22 s`) | 41.86 s | n/a | **4.46x** (**17.85x/$**) | Full/half Pearson 1.0000, FSC 1.0000 |

**Note on `Class2D` throughput:** Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default; disable with `TT_RELION_MULTI2D=0`) packs all `K` classes per particle into one device call, pairs a compiled OpenMP C reference projector (`project_2d_multi_c`) with an on-chip shift-basis cache and blocked dense-output transpose, and lowers `TT_RELION_COARSE_MIN_WORK=1000000` so early VDAM iterations, `Class3D`, and `InitialModel` run directly on Blackhole. Combined with the lock-free TLS small-volume backprojector (`integrations/relion/relion5-bp-tls.patch`), host fast-path patches (`relion5-host-fast.patch`, `relion5-host-fast-w25.patch`), and production 2-CQ D2H pipelining, 1,000 particles at 256 px (`K=50`, AICLK 1318 to 1350 MHz) finishes in **6.52 s** on EM (**1.43x** faster than 1x H100 SXM5 and **2.89x** faster than 1x A100 SXM4) and **12.14 s** on VDAM (**1.74x** faster than 1x H100 SXM5 and **3.88x** faster than 1x A100 SXM4).

For full 32-chip Blackhole Galaxy `Refine3D` scaling (675.8 s on EMPIAR-10028 80S ribosome at 3.24 A, 4.12x vs 8x A100 and 1.11x vs 8x RTX PRO 6000 on stock RELION 5) and complete A100 comparisons, see [benchmarks.md](benchmarks.md).
