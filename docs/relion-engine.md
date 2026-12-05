# RELION-5 Engine on Tenstorrent Blackhole

`tt-microscopy` extends RELION 5's expectation step (`src/acc/tt`) across single-particle classification, ab-initio model generation, and 3D auto-refinement on Tenstorrent Blackhole.

## Supported RELION-5 stages

| CLI command | RELION-5 job | Algorithm | Multi-class |
|---|---|---|---|
| `tt-microscopy classify2d` | `Class2D` | EM or VDAM (`--vdam`) | Yes (up to 256 resident classes) |
| `tt-microscopy init-model` | `InitialModel` | VDAM (`--vdam`, `--denovo_3dref`) | Yes |
| `tt-microscopy classify3d` | `Class3D` | Multi-class / decoy EM | Yes (up to 256 resident classes) |
| `tt-microscopy refine` | `Refine3D` | Gold-standard 3D auto-refine (`--blush` optional) | Half-maps |

## Architecture summary

RELION 5 runs on the host CPU and forwards expectation-step projection and squared-difference scoring (`diff2Coarse`, `diff2Fine`) plus weighted backprojection through `integrations/relion/src_acc_tt/tt_bridge.cpp` into `tt_microscopy.refine`.

Key components:

- **Resident E-step engine** (`tt_microscopy/refine/resident.py`): keeps reference Fourier volumes and per-class models resident in Blackhole DRAM using an LRU cache (up to 256 models with 4 GiB headroom) and re-uploads transparently on eviction.
- **2D and 3D projection**: supports both 3D volumes (`Z > 0`) and 2D class references (`Z == 0`, exact bilinear slice interpolation).
- **Multi-chip device server** (`tt_microscopy/refine/device_server.py`): fans particle batches across 1 to 4 Blackhole cards on a QuietBox 2 or 32 cards on a Blackhole Galaxy.
- **Collision-resistant model keys**: hashes both strided and DC-origin Fourier samples so low-pass-filtered (`--ini_high`) and multi-class references never collide in cache.

See [resident-estep.md](resident-estep.md) and [particle-prep.md](particle-prep.md) for implementation details of the E-step and host preparation path.

## Runtime presets

Select a preset with `--preset`:

- `workstation` (default): 1 to 4 Blackhole cards (QuietBox 2). Enables the resident engine, fused direct fine-pass scoring (`TT_RELION_OWN_FORM=1`, `TT_RELION_OWN_DIRECT=1`, `TT_RELION_OWN_FOLD=1`), `TT_RELION_BATCH=32` (automatically capped to `--j` threads), and `TT_RELION_BATCH_WAIT_MS=6` to coalesce full worker batches cleanly while keeping exact Ozaki coarse scoring (`TT_RELION_COARSE_HIFI4=0`) for multi-class `Class3D` parity.
- `galaxy`: 32-chip Blackhole Galaxy. Tunes batch sizing, candidate windows, and host worker threads for 32-card MPI runs.
- `cpu`: runs the RELION CPU fixes without opening a Tenstorrent device.

## CLI examples

```bash
# 2D classification with VDAM
tt-microscopy classify2d --preset workstation --vdam --threads 16 -- \
  --i particles.star --o Class2D/job001/run --K 50 --particle_diameter 200 --iter 200

# Ab-initio 3D initial model
tt-microscopy init-model --preset workstation --vdam --threads 16 -- \
  --i particles.star --o InitialModel/job002/run --denovo_3dref --K 1 --sym C1

# Multi-class 3D classification
tt-microscopy classify3d --preset workstation --threads 16 -- \
  --i particles.star --ref initial.mrc --o Class3D/job003/run --K 3 --ini_high 40 --iter 25

# 3D auto-refinement with Blush regularization
tt-microscopy refine --preset galaxy --ranks 3 --threads 16 --blush -- \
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
| `Refine3D` MPI (`-np 3`, rank 1 on 1 BH) | Half-map Pearson 1.0000, FSC (>15 A) 1.0000; 39.01 s vs 52.33 s CPU (1.34x) | 1337 to 1350 MHz |

### 256 px timed throughput (single Blackhole card vs 16-core CPU)

| Job | 1x Blackhole | 16-core CPU | Ratio | Parity vs CPU |
|---|---|---|---|---|
| `Class3D` (`K=3`, 40 A, 200 ptcls, 2 iters) | 12.04 s (`dev=3.78-3.86 s`) | 18.27 s | **1.52x** faster | Agreement 1.0000, map Pearson 1.0000 |
| `Class3D` (`K=3`, 15 A, 400 ptcls, 3 iters) | 19.37 s (`dev=8.91-8.93 s`) | 35.04 s | **1.81x** faster | Agreement 1.0000, map Pearson >= 0.99989 |
| `Class2D` EM (`K=50`, 200 ptcls, 2 iters, 1x BH Galaxy chip) | 8.89 s (`dev=1.44-1.56 s`, 32 batches) | 6.96 s | 5.67x vs unbatched (0.78x wall incl. 1.3 s JIT) | Agreement 1.0000, weighted corr 1.0000 |
| `Class2D` EM (`K=50`, 1,000 ptcls, 2 iters, 1x BH Galaxy chip) | 20.61 s (`dev=4.03-4.12 s`, 166 batches) | 23.47 s | **1.14x faster** (1.41x steady state) | Agreement 1.0000, weighted corr 1.0000 |
| `Class2D` VDAM (`K=50`, 1,000 ptcls, 10 iters, 1x BH Galaxy chip) | 43.17 s (`dev=9.88 s`, warm; 54.31 s cold) | 63.49 s | **1.47x faster** (1.17x cold) | Agreement 1.0000, weighted corr 1.0000 |

**Note on `Class2D` throughput:** Multi-class 2D batching (`diff2CoarseMulti2D`, enabled by default; disable with `TT_RELION_MULTI2D=0`) packs all `K` classes per particle into one `[K * O_psi, P]` device call, uses tight `{256, 384, 512}` row buckets, caps batch size to `--j` threads, overlaps `device_server` startup with RELION pre-iteration setup, and applies unified work-size thresholds (`TT_RELION_COARSE_MIN_WORK=50000000`, `TT_RELION_FINE_MIN_WORK=5000000`, set to `0` to force device) so tiny early-iteration or 64 px tutorial calls stay on CPU. On `K=50` at 256 px (AICLK 1331 to 1350 MHz, median 1350 MHz), 1,000 particles runs in 20.61 s vs 23.47 s on EM (1.14x end-to-end, 1.41x steady-state) and 43.17 s vs 63.49 s on VDAM (1.47x end-to-end).

For full 32-chip Blackhole Galaxy `Refine3D` scaling (1,338 s on EMPIAR-10028 80S ribosome, 2.08x vs 8x A100 at 3.24 A), see [benchmarks.md](benchmarks.md).
