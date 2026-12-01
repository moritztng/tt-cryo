# tt-relion

RELION 5 cryo-EM single-particle refinement on Tenstorrent Blackhole hardware, plus a fast 2D FFT
for Blackhole and CPU speed fixes for RELION itself. Research code, not a product.

On the standard EMPIAR-10028 80S ribosome 3D auto-refinement (105,247 particles, box 360), one
Tenstorrent Galaxy (32 Blackhole chips, AICLK min 1318 MHz, median 1350 MHz) finishes in **1,338 s**
(22m 18s) vs **2,782.7 s** (46m 23s) on a tuned 8x NVIDIA A100 SXM4 server (**2.08x faster**),
reaching **3.24 Å** masked resolution (within the GPU seed floor; worst map-to-map FSC shell 0.9975
vs 0.9978 across GPU seeds).

## Status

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

## 2D FFT on Blackhole

`tt_relion/fft2d.py` computes `np.fft.fft2` of a batch of complex 256x256 images on one Blackhole
chip. Each core holds an image and the DFT matrix in its own SRAM and computes the transform as two
blocked matrix products, so every image is read from DRAM once and written once.

```python
import numpy as np
import ttnn
from tt_relion.fft2d import FFT2D

dev = ttnn.open_device(device_id=0)
fft = FFT2D(dev, box=256)
spectra = fft(images)        # complex [n, 256, 256] -> complex128, same as np.fft.fft2(images)
ttnn.close_device(dev)
```

- Accuracy: relative L2 error 7.0e-3 against `numpy.fft` (bf16 storage, fp32 accumulation). In a
  simulated gold-standard reconstruction this precision changed the FSC 0.143 resolution by 0.0000 Å.
- Throughput: 616,078 images/s with the data already on device, 77 % of the chip's measured DRAM
  bandwidth limit. The same transform built from stock ttnn matmuls runs 16.2x slower.
- Limits: box 256 in bf16 only. The dense DFT matrix grows as N² and larger boxes or fp32 do not
  fit in on-chip memory. Forward transform only.

Details and the measurement scripts: [`perf/fft2d/`](perf/fft2d/).

## RELION integration

[`integrations/relion/`](integrations/relion/) holds patches for RELION 5 (`ver5.0`):

- `relion5-tt.patch` plus `src_acc_tt/` add a Tenstorrent backend for the expectation step. RELION
  hands its coarse and fine squared-difference kernels to `tt_relion/relion.py`; any shape it does not
  handle, or any error, falls back to RELION's own CPU code.
- `relion5-coarse-blocking.patch` and `relion5-nonzeroprob.patch` are the two CPU fixes. Apply them
  to any RELION 5 build.
- `relion5-prep.patch` cuts the CPU cost of preparing a particle (shift, mask, two Fourier transforms,
  CTF) from 5 to 6 ms to about 1 ms on a 360 pixel box, with the same outputs. See
  [`docs/particle-prep.md`](docs/particle-prep.md).
- `relion5-sums-*.patch` cut the CPU cost of adding a particle to the reconstruction sums (7.05 to 3.00 ms
  per particle in a chip run of the dev cell, same poses), and `relion5-plan-cache.patch` stops RELION from
  building the same orientation list for every particle.

Build and run instructions are in that directory's README.

## Running the tests

```sh
pip install numpy torch pytest     # plus ttnn for the device test
pytest tests/
```

The host-side tests check the tile layout and the blocked transform against `numpy.fft` in float64
and run anywhere. The device test needs ttnn and a Blackhole card and is skipped otherwise.

## Measurements

[`perf/`](perf/) keeps the raw records behind every number above, one directory per experiment.
The scripts there were written for our own machines and are not turnkey; read them for method.

## License

MIT for this repository, except [`integrations/relion/`](integrations/relion/), which patches RELION
and is GPL-2.0 like RELION itself. The device kernels under `tt_relion/kernels/` carry Apache-2.0
headers.
