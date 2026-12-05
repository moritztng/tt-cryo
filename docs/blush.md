# Blush 3D U-Net Regularization on Tenstorrent Blackhole

`tt-microscopy blush` ports the RELION-5 Blush 3D U-Net (`3dem/relion-blush`, MIT license) to Tenstorrent Blackhole using `ttnn.experimental.conv3d`. It runs standalone on any 3D MRC volume or as a drop-in RELION-5 external regularizer via `--external_reconstruct_executable`.

## Why Blush matters for small particles (<100 kDa)

Small drug-discovery targets (kinases, GPCRs, ion channels) suffer from low signal-to-noise ratios in single-particle cryo-EM. Standard gold-standard 3D refinement can overfit noise or stall at low resolution. Blush applies a pretrained 5-level 3D U-Net prior to half-maps between iterations, suppressing solvent noise while preserving secondary structure without requiring an NVIDIA GPU.

## Usage

### Standalone map denoising

```bash
tt-microscopy blush \
  --in-map half1_unfil.mrc \
  --out-map half1_denoised.mrc \
  --backend ttnn \
  --chip 0 \
  --strides 32 \
  --resample
```

Options:
- `--backend ttnn|torch`: run on Blackhole (`ttnn`, default) or CPU PyTorch (`torch`).
- `--model-name v1.0`: checkpoint name (downloaded automatically with SHA-256 verification) or local `.ckpt` path.
- `--strides`: sliding-window stride in voxels (default `20`; `32` or `48` runs faster with minimal overlap change).
- `--resample`: Fourier-resample the input volume to the model's native 1.5 A/px grid and resample back on output.
- `--dry-run --json`: inspect configuration without opening a device.

### Drop-in RELION-5 external regularizer

Pass `--blush` to `tt-microscopy refine`, or invoke `tt-microscopy blush <external_reconstruct.star>` directly via RELION 5's `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE`:

```bash
tt-microscopy refine --preset workstation --blush -- \
  --i particles.star --ref initial.mrc --o Refine3D/job001/run \
  --auto_refine --split_random_halves --external_reconstruct
```

## Small-particle validation: EMPIAR-11807 / EMD-17754 (88 kDa Human CAK Kinase)

Validated on real experimental half-maps of the 88 kDa Human CAK-CT7030 kinase complex (`384^3` at 0.7125 A/px, Fourier-resampled to non-32-aligned `182^3` at 1.503 A/px, Nyquist 3.007 A, `strides=32`) on a single Blackhole chip at 1343 to 1350 MHz AICLK (median 1350 MHz):

| Test | Metric | PyTorch fp32 | Blackhole (`ttnn`) | Parity (TT vs PyTorch) |
|---|---|---|---|---|
| Native half-maps (`182^3`, 81 blocks) | Gold-standard FSC=0.143 / wall time | 3.007 A (4.36 s CPU) | 3.007 A (**2.88 s**, 2.35 s model) | PCC 0.999932 / 0.999935, FSC mean 0.9995, 0 NaNs |
| Low-SNR stress (1.5x noise) | Raw FSC=0.5: 8.33 A -> denoised FSC=0.5 | 3.007 A | 3.007 A | PCC 0.999854 / 0.999851, FSC mean 0.9998, 0 NaNs |
| RELION-5 `external_reconstruct.star` hook | `mode=refine`, 81 blocks | — | **3.55 s** @ 1350 MHz | Verified end-to-end (zero NVIDIA GPU) |

Source data: `benchmarks/empiar_11807/results_blackhole.json` and `benchmarks/empiar_11807/validate_cak.py`.

## Box-size parity and throughput

Measured on EMPIAR-11807 half-map 1 cropped/padded to 128 to 360 voxels (`strides=32`, single Blackhole chip, AICLK sampled during each run) versus 8-thread CPU PyTorch on the same host (`benchmarks/blush/results_blackhole.json`):

| Box | Blocks | Blackhole total (model) | ms/block | 8-thread CPU total | Speedup vs CPU | Volume PCC | FSC mean | AICLK (min/med/max MHz) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128 | 27 | **1.36 s** (1.00 s) | 37.1 ms | 3.96 s | **2.91x** (3.62x model) | 0.999917 | 0.999853 | 1350 / 1350 / 1350 |
| 192 | 117 | **5.19 s** (4.34 s) | 37.1 ms | 13.27 s | **2.56x** (2.87x model) | 0.999842 | 0.999813 | 1350 / 1350 / 1350 |
| 256 | 287 | **12.67 s** (10.65 s) | 37.1 ms | 27.46 s | **2.17x** (2.41x model) | 0.999527 | 0.999310 | 1343 / 1350 / 1350 |
| 360 (non-32) | 913 | **40.12 s** (33.93 s) | 37.2 ms | 0.72 s/1-blk ref | — | 0.999942 (center64) | 0.999948 (center64) | 1343 / 1350 / 1350 |

The current `ttnn` implementation runs at **37.1 ms/block** end-to-end across all four box sizes (**3.03x** faster than the initial ~115 ms/block port; `360^3` drops from 115.30 s to **40.12 s** and EMPIAR-11807 `182^3` drops from 8.21 s to **2.88 s**). Four optimizations account for the gain:
1. Two-stage spatial `ttnn.mean` (`_parallel_mean`) fanning `InstanceNorm3d` across up to 128 cores, plus combining `inv_std * gamma` before scaling the volume.
2. Exact 3D max-pooling via two native `ttnn.max_pool2d` passes (H/W then D, with `l1_small_size=65536`), cutting pooling from 15.1 ms to 4.28 ms/block.
3. 2D-flattened `permute + matmul` trilinear upsampling (`(1, 1, M, s) @ (1, 1, s, 2s)`), eliminating 64x tile-padding bloat at small spatial sizes and cutting upsampling from 26.6 ms to 4.48 ms/block.
4. Wide-row `(1, 64, 2, 4096)` host-to-device upload and transposed `(1, 64, 2, 4096)` device-to-host readback, cutting host transfer and channel-padding overhead from 25.1 ms to 3.0 ms/block.

## Implementation notes

- All `conv3d` channel dimensions (`C_in`, `C_out`) are padded to multiples of 32 (`2 -> 32`, `16 -> 32`) because `ttnn.experimental.conv3d` requires 32-aligned channel blocks for accurate output.
- All 22 3D convolution layers use L1-safe blocking (`T_out_block=1`, `H_out_block<=8` for `C>=64`) to fit inside Blackhole's 1.5 MB per-core L1 SRAM.
- Trilinear upsampling matches PyTorch's `align_corners=True` exactly via separable 1D interpolation matrices.

Reproduce with:

```bash
python benchmarks/blush/bench_blush.py --map /path/to/emd_17754_half_map_1.map --chip 0
python benchmarks/empiar_11807/validate_cak.py --half1 half1.map --half2 half2.map --chip 0
```
