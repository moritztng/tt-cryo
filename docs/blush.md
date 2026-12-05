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

Validated on real experimental half-maps of the 88 kDa Human CAK-CT7030 kinase complex (`384^3` at 0.7125 A/px, Fourier-resampled to non-32-aligned `182^3` at 1.503 A/px, Nyquist 3.007 A, `strides=32`) on a single Blackhole card at 1300 to 1350 MHz AICLK:

| Test | Metric | PyTorch fp32 | Blackhole (`ttnn`) | Parity (TT vs PyTorch) |
|---|---|---|---|---|
| Native half-maps | Gold-standard FSC=0.143 | 3.007 A | 3.007 A | PCC 0.999934 / 0.999940, FSC mean 0.9996, 0 NaNs |
| Low-SNR stress (1.5x noise) | Raw FSC=0.5: 8.33 A -> denoised FSC=0.5 | 3.007 A | 3.007 A | PCC 0.999843 / 0.999848, FSC mean 0.9998, 0 NaNs |
| RELION-5 `external_reconstruct.star` hook | `mode=refine`, 81 blocks | — | 10.83 s @ 1350 MHz | Verified end-to-end (zero NVIDIA GPU) |

Source data: `benchmarks/empiar_11807/results_qb2.json` and `benchmarks/empiar_11807/validate_cak.py`.

## Box-size parity and throughput

Measured on EMPIAR-11807 half-map 1 cropped/padded to 128 to 360 voxels (`strides=32`, single Blackhole card, AICLK sampled during each run) versus 8-thread CPU PyTorch on the same host:

| Box | Blocks | Blackhole total (model) | ms/block | CPU total | Volume PCC | FSC mean | AICLK (min/med/max MHz) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 128 | 27 | 3.37 s (3.12 s) | 115.6 ms | 3.34 s | 0.999922 | 0.999848 | 1268 / 1350 / 1350 |
| 192 | 117 | 14.46 s (13.62 s) | 116.4 ms | 17.86 s | 0.999843 | 0.999845 | 1287 / 1350 / 1350 |
| 256 | 287 | 35.16 s (32.97 s) | 114.9 ms | 31.25 s | 0.999527 | 0.999281 | 1306 / 1350 / 1350 |
| 360 (non-32) | 913 | 115.30 s (107.19 s) | 117.4 ms | 0.86 s/1-blk ref | 0.999945 (center64) | 0.999948 (center64) | 1287 / 1350 / 1350 |

**Performance note:** On a single Blackhole Galaxy chip at 1343 to 1350 MHz AICLK (median 1350 MHz), interleaved A/B timing cuts per-block latency from the original 113.56 ms to **37.44 ms/block** (**3.03x** faster overall; **2.22x** faster than the 83.11 ms/block parallel-norm baseline, with identical parity: PCC 0.999935 output and 0.999364 mask vs PyTorch fp32). The four changes that close the gap toward the ~16 ms/block 3D convolution floor are:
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
