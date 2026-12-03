```text
████████╗████████╗        ██████╗ ███████╗██╗     ██╗ ██████╗ ███╗   ██╗
╚══██╔══╝╚══██╔══╝        ██╔══██╗██╔════╝██║     ██║██╔═══██╗████╗  ██║
   ██║      ██║    █████╗ ██████╔╝█████╗  ██║     ██║██║   ██║██╔██╗ ██║
   ██║      ██║    ╚════╝ ██╔══██╗██╔══╝  ██║     ██║██║   ██║██║╚██╗██║
   ██║      ██║           ██║  ██║███████╗███████╗██║╚██████╔╝██║ ╚████║
   ╚═╝      ╚═╝           ╚═╝  ╚═╝╚══════╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝
```

RELION 5 cryo-EM single-particle 3D auto-refinement on Tenstorrent Blackhole hardware, plus a
fast 2D FFT for Blackhole and standalone CPU speed fixes for RELION 5.

On the standard EMPIAR-10028 80S ribosome 3D auto-refinement (105,247 particles, box 360), one
Tenstorrent Galaxy (32 Blackhole chips, AICLK min 1318 MHz, median 1350 MHz) finishes in **1,338 s**
(22m 18s) vs **2,782.7 s** (46m 23s) on a tuned 8x NVIDIA A100 SXM4 server (**2.08x faster**,
**3.31x per dollar**), reaching **3.24 Å** masked resolution (within the GPU seed floor; worst
map-to-map FSC shell 0.9975 vs 0.9978 across GPU seeds).

## Results

| | result |
|---|---|
| Speed (EMPIAR-10028) | **1,338 s** on 32 Blackhole chips (one Galaxy, AICLK min 1318 MHz) vs **2,782.7 s** on 8x A100 SXM4 (tuned RELION 5.0 + same CPU patches, 17 ranks, `--j 11`, `--pool 100`, MPS on): **2.08x** wall-clock speedup (**6.12x** vs 1x A100 at 8,180 s). |
| Per dollar & energy | At **$110,000** Galaxy Blackhole list vs **$175,000** DGX A100 assumed price (NVIDIA publishes no list price), **3.31x** per dollar. Energy: 8x A100 drew **507.3 W** measured GPU power (**0.39 kWh** GPU-only); Galaxy Blackhole is rated **8-10 kW** system average (**3.0-3.7 kWh** system energy over 1,338 s). |
| Accuracy | **3.2376 Å** masked resolution (GPU seed band 3.2266-3.2704 Å), unmasked 3.9541 Å, map-to-map FSC worst shell 0.9975 vs GPU seeds' 0.9978. On the 4,452-particle tutorial set, reaches **3.79 Å**. |
| RELION CPU fixes | Two patches (`relion5-coarse-blocking.patch`, `relion5-nonzeroprob.patch`) speed up RELION 5 on CPU with a bit-identical map (also applied to the 8x A100 baseline: 3,158.9 s stock -> 2,831.6 s patched at 9 ranks). No Tenstorrent hardware needed. |
| 2D FFT | **616,078 images/s** at box 256 in bf16 on one Blackhole chip, 16x the stock ttnn path, within 7e-3 of `numpy.fft`. Box 256 only. |

Method and architecture: [`docs/resident-estep.md`](docs/resident-estep.md) and
[`docs/particle-prep.md`](docs/particle-prep.md). Full benchmark logs and per-iteration timings:
[`results/full5/README.md`](results/full5/README.md).

## Quick start

### 1. Install

```bash
git clone https://github.com/moritztng/tt-relion.git
cd tt-relion
pip install -e .
```

Verify your environment (Python, `ttnn`, Tenstorrent devices, CPU driver, `mpirun`, `cmake`):

```bash
tt-relion doctor
```

### 2. Build patched RELION 5

`tt-relion build-relion` clones `3dem/relion` (`ver5.0`), applies the verified patch stack in order,
and builds `relion_refine_mpi`:

```bash
# Full Galaxy stack (matches the 1,338 s EMPIAR-10028 run; add --avx512 on AVX-512 hosts)
tt-relion build-relion --preset galaxy --out ./relion-build

# Portable workstation build (1-4 Blackhole cards)
tt-relion build-relion --preset standard --out ./relion-build

# CPU fixes only (no Tenstorrent hardware needed)
tt-relion build-relion --preset cpu-fixes --out ./relion-cpu-build
```

Pass `--dry-run` to inspect the exact commands before building. Manual patch details and every
tuning variable are in [`integrations/relion/README.md`](integrations/relion/README.md).

### 3. Run 3D auto-refinement

`tt-relion refine` launches `mpirun` + `relion_refine_mpi` with the validated environment defaults
and automatically ensures `--cpu` is set so RELION dispatches to `src/acc/tt`:

```bash
# 32-chip Blackhole Galaxy (9 ranks, 4 chips/rank)
tt-relion refine \
  --preset galaxy \
  --relion-bin ./relion-build/build/bin/relion_refine_mpi \
  --ranks 9 --threads 288 --pool 12 \
  -- --i particles.star --ref ref.mrc --o Refine3D/job001/run \
     --auto_refine --split_random_halves --zero_mask --dont_combine_weights_via_disc

# Preview the exact mpirun command and environment without running
tt-relion refine --preset galaxy --ranks 9 --dry-run -- --i particles.star ...
```

## RELION 5 CPU fixes (no Tenstorrent hardware needed)

Two patches in [`integrations/relion/`](integrations/relion/) speed up RELION 5 on CPU with a
bit-identical final map (2.2x faster on the RELION-5 tutorial auto-refinement, 4.033896 Å
post-processed to the last digit):

- `relion5-coarse-blocking.patch`: fixes a one-line modulo bug in `src/acc/acc_helper_functions_impl.h`
  (2.985x faster coarse pass).
- `relion5-nonzeroprob.patch`: caches per-sampling constants in
  `HealpixSampling::selectOrientationsWithNonZeroPriorProbability` (54x faster for that call).
- `relion5-mpi-block.patch`: caps MPI P2P blocks at 1 GiB so box-360 `--pad 2` jobs (> 4 GiB) do
  not drop half 2 on final map reconstruction.

Apply directly to a clean `3dem/relion` `ver5.0` checkout, or run
`tt-relion build-relion --preset cpu-fixes --out ./relion-cpu-build`:

```bash
cd relion
git apply /path/to/tt-relion/integrations/relion/relion5-mpi-block.patch \
          /path/to/tt-relion/integrations/relion/relion5-coarse-blocking.patch \
          /path/to/tt-relion/integrations/relion/relion5-nonzeroprob.patch
```

## 2D FFT on Blackhole

`tt_relion/fft2d.py` computes `np.fft.fft2` of a batch of complex 256x256 images on one Blackhole
chip. Each core holds an image and the DFT matrix in SRAM and computes the transform as two blocked
matrix products, reading and writing DRAM once per image.

```python
import numpy as np
import ttnn
from tt_relion.device import open_device
from tt_relion.fft2d import FFT2D

dev = open_device(0)         # one chip by its /dev/tenstorrent index; also handles a p300 board
fft = FFT2D(dev, box=256)
spectra = fft(images)        # complex [n, 256, 256] -> complex128, same as np.fft.fft2(images)
ttnn.close_device(dev)
```

- Accuracy: relative L2 error 7.0e-3 against `numpy.fft` (bf16 storage, fp32 accumulation). In a
  simulated gold-standard reconstruction this changed the FSC 0.143 resolution by 0.0000 Å.
- Throughput: 556,900 images/s on one Blackhole p300c chip (1,760 images in 3.160 ms, AICLK
  1343–1350 MHz, median 1350 MHz, data on device); 616,078 images/s on one Blackhole p150 (77% of
  measured DRAM bandwidth, 16.2x faster than stock ttnn matmuls, AICLK not recorded).
- Limits: box 256 in bf16, forward transform only. See [`perf/fft2d/`](perf/fft2d/).

## Using with AI agents

Every `tt-relion` subcommand supports `--json` for structured output and `--dry-run` for safe
command previewing. See [`AGENTS.md`](AGENTS.md) for the full agent workflow and CLI contract, or
install the agent skill in [`skills/tt-relion/SKILL.md`](skills/tt-relion/SKILL.md).

## Troubleshooting

- **CPU frequency driver**: on AMD hosts, check
  `cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver`. If it reads `acpi-cpufreq`, switch to
  `amd-pstate-epp` to avoid extra per-op host dispatch latency. `tt-relion doctor` checks this.
- **Silent CPU fallback**: `relion_refine_mpi` must be called with `--cpu` to enter `src/acc/tt`.
  `tt-relion refine` adds `--cpu` automatically.
- **MPI rank count**: gold-standard 3D auto-refine requires at least 3 ranks (1 leader + 2 half-set
  followers).
- **Large boxes (> 4 GiB sums)**: set `MAX_MPI_P2P_BLOCK=1073741824` or apply
  `relion5-mpi-block.patch` (included in every `tt-relion` preset).

## Running the tests

```bash
pip install -e '.[torch,dev]'
pytest tests/                      # host only, never opens a card
pytest tests/ --chip 0             # also runs the 2D FFT device test on chip 0
```

Host-side tests check the tile layout, blocked transforms, batching, and CLI against float64
references and run on any machine. The device test opens only the chip named by `--chip` and is
skipped when `ttnn` or `--chip` is absent.

## License

MIT for this repository, except [`integrations/relion/`](integrations/relion/), which patches RELION
and is GPL-2.0 like RELION itself. The device kernels under `tt_relion/kernels/` carry Apache-2.0
headers.
