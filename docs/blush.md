# Blush 3D U-Net Regularization on Tenstorrent Blackhole

`tt-cryo blush` ports the RELION-5 Blush 3D U-Net (`3dem/relion-blush`, MIT license) to Tenstorrent Blackhole using `ttnn.experimental.conv3d`. It runs standalone on any 3D MRC volume or as a drop-in RELION-5 external regularizer via `--external_reconstruct_executable`.

## Why Blush matters for small particles (<100 kDa)

Small drug-discovery targets (kinases, GPCRs, ion channels) suffer from low signal-to-noise ratios in single-particle cryo-EM. Standard gold-standard 3D refinement can overfit noise or stall at low resolution. Blush applies a pretrained 5-level 3D U-Net prior to half-maps between iterations, suppressing solvent noise while preserving secondary structure without requiring an NVIDIA GPU.

## Usage

### Standalone map denoising

```bash
tt-cryo blush \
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

Pass `--blush` to `tt-cryo refine`, or invoke `tt-cryo blush <external_reconstruct.star>` directly via RELION 5's `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE`:

```bash
tt-cryo refine --preset workstation --blush -- \
  --i particles.star --ref initial.mrc --o Refine3D/job001/run \
  --auto_refine --split_random_halves --external_reconstruct
```

## Small-particle validation: EMPIAR-11807 / EMD-17754 (88 kDa Human CAK Kinase)

Validated on real experimental half-maps of the 88 kDa Human CAK-CT7030 kinase complex (`384^3` at 0.7125 A/px, Fourier-resampled to non-32-aligned `182^3` at 1.503 A/px, Nyquist 3.007 A, `strides=32`) on a single Blackhole chip at 1337 to 1350 MHz AICLK:

| Test | Metric | 1x A100 Stock / CPU | Blackhole (`ttnn`) | Parity (TT vs PyTorch) |
|---|---|---|---|---|
| Native half-maps (`182^3`, 81 blocks) | Gold-standard FSC=0.143 / wall time | 3.007 A (1.94 s A100 63 blk / 8.78 s CPU) | 3.007 A (**1.78 s**, 1.08 s model) | PCC 0.999933 / 0.999942, FSC mean 0.9997, 0 NaNs |
| Low-SNR stress (1.5x noise) | Raw FSC=0.5: 8.33 A -> denoised FSC=0.5 | 3.007 A | 3.007 A | PCC 0.999859 / 0.999850, FSC mean 0.9999, 0 NaNs |
| RELION-5 `external_reconstruct.star` hook | `mode=refine`, 81 blocks | 2.33 s (A100 63 blk stock) | **1.75 s** @ 1350 MHz | Verified end-to-end (zero NVIDIA GPU) |

Source data: `benchmarks/empiar_11807/results_blackhole.json`, `benchmarks/a100/results_a100.json`, and `benchmarks/empiar_11807/validate_cak.py`.

## Box-size parity and throughput

Measured on EMPIAR-11807 half-map 1 cropped/padded to 128 to 360 voxels (`strides=32`, single Blackhole chip, AICLK sampled during each run) versus 1x NVIDIA A100 SXM4 and 8-thread CPU PyTorch (`benchmarks/blush/results_blackhole.json`):

| Box | Blocks | Blackhole total (ms/blk) | 1x A100 Stock | 1x A100 Fair (`fp16 B=16`) | 8-thr CPU | Volume PCC | FSC mean | AICLK (MHz) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 128 | 27 | **0.150 s** (5.01 ms) | 1.05 s | 0.43 s | 3.04 s | 0.999860 | 0.999880 | 1350 |
| 192 | 117 | **0.617 s** (4.81 ms) | 3.29 s | 0.82 s | 15.68 s | 0.999862 | 0.999872 | 1343 to 1350 |
| 256 | 287 | **1.535 s** (4.81 ms) | 8.74 s | 2.50 s | 32.57 s | 0.999579 | 0.999367 | 1325 to 1350 |
| 360 (non-32) | 913 | **4.875 s** (4.79 ms) | 25.74 s | 6.53 s | 1.01 s/1-blk ref | 0.999908 (center64) | 0.999923 (center64) | 1318 to 1350 |

Eight-block (`B=8`, with `B=4`/`B=2`/`B=1` tail traces) traced execution with fused `s=64` shift-add, instance-norm stats, zero-softfloat `affine_silu`, tile MaxPool3d, trilinear upsample+skip-add, `HEIGHT_SHARDED` `bfloat16` `conv2d` at `s=64/32/16`, persistent pre-faulted host batch buffers, overlapped host staging, and OpenMP C host preprocessing/overlap-add brings model throughput to **4.79 to 5.01 ms/block**. This beats stock upstream `relion-blush` on 1x A100 raw across every volume size (**5.28x to 6.97x**), beats custom batched `fp16 B=16` A100 raw across all four volume sizes (**1.32x to 2.90x**), and beats H100 SXM5 fair `B=16` raw on three of four sizes (`128^3`: 1.07x, `192^3`: 1.10x, `256^3`: **1.55x faster** at `1.535 s` vs `2.375 s`). See [`docs/benchmarks.md`](benchmarks.md).

## Implementation notes

- All `conv3d` channel dimensions (`C_in`, `C_out`) are padded to multiples of 32 (`2 -> 32`, `16 -> 32`) because `ttnn.experimental.conv3d` requires 32-aligned channel blocks for accurate output.
- All 22 3D convolution layers use L1-safe blocking (`T_out_block=1`, `H_out_block<=8` for `C>=64`) to fit inside Blackhole's 1.5 MB per-core L1 SRAM.
- Trilinear upsampling matches PyTorch's `align_corners=True` exactly via separable 1D interpolation matrices.

Reproduce with:

```bash
python benchmarks/blush/bench_blush.py --map /path/to/emd_17754_half_map_1.map --chip 0
python benchmarks/empiar_11807/validate_cak.py --half1 half1.map --half2 half2.map --chip 0
```
