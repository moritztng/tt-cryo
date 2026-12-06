# Picking, Denoising, and 2D Class Ranking on Blackhole

`tt-microscopy` runs three commercial-safe cryo-EM neural models natively on Tenstorrent Blackhole (`ttnn`) with zero NVIDIA GPU required:

- **Topaz** (`tt-microscopy pick`): ResNet8 particle picking (`resnet8_u64` / `resnet8_u32`) with Fourier-crop downsampling, exact 2x2 space-to-depth input folding, and 2D non-maximum suppression to RELION coordinate `.star` files.
- **Topaz-Denoise** (`tt-microscopy denoise`): 2D U-Net micrograph denoising (`unet` / `unet-small`) with reflect-padded 32-aligned tiled overlap-add for arbitrary micrograph sizes (3838x3710, 4096x4096, 5760x4092).
- **RELION ClassRanker** (`tt-microscopy rank`): ClassRanker v1.0 2D CNN and metadata scorer reading RELION `optimiser.star` / `model.star` + `classes.mrcs` + `data.star` and writing `rank_model.star`, `class_averages.star`, and filtered `particles.star`.

## Usage

### Denoise micrographs

```bash
tt-microscopy denoise \
  --micrographs MotionCorr/job002/corrected_micrographs.star \
  --out Denoise/job003 \
  --model unet \
  --chip 0
```

Options: `--model unet|unet-small`, `--patch-size 512`, `--padding 128`, `--backend ttnn|torch`, `--dry-run`, `--json`.

### Pick particles with Topaz

```bash
tt-microscopy pick \
  --micrographs Denoise/job003 \
  --out Pick/job004 \
  --model resnet8_u64 \
  --mode strided \
  --scale 4 \
  --threshold 0.0 \
  --radius 8 \
  --chip 0
```

`--mode strided` (default) runs fast strided scoring (`scale=4`). `--mode dense` runs exact `model.fill()` scoring via 4x4 polyphase decomposition with no dilated-convolution fallback. Both accept a single `.mrc`, a directory of `.mrc` files, or a RELION micrographs `.star` file.

### Rank and select 2D classes

```bash
tt-microscopy rank \
  --optimiser Class2D/job006 \
  --out Select/job007 \
  --min-score 0.5 \
  --chip 0
```

Accepts an `optimiser.star`, a `model.star`, or a RELION `Class2D` / `Select` directory. Writes `rank_model.star`, `class_averages.star`, and `particles.star` ready for `init-model` or `classify3d`.

## Verified parity and throughput

Measured on a single Blackhole p300c card with live AICLK sampled during inference (`results/pick_denoise_rank_qb2.json`) versus 1x NVIDIA A100 SXM4 (`benchmarks/a100/results_a100.json`) and CPU PyTorch. Micrograph input: RELION 5.0 tutorial micrograph (`3838x3710`, `0.885 A/px`). ClassRanker input: `Select/job009` (36 active classes of 50, `64x64` averages + 24 metadata features, verified against both PyTorch fp32 and RELION's golden `rank_model.star`).

| Model | Mode / Input | Parity vs PyTorch fp32 | 1x Blackhole | 1x A100 (Stock / Best Fair) | CPU baseline | Active AICLK (MHz) |
|---|---|---|---|---|---|---|
| Topaz `resnet8_u64` | Strided (`scale=4`, `960x928`) | PCC 0.999902, F1 0.9897, IoU 0.9797 | **218.83 mic/s** (`B=8`, `B=1`: 216.94) | 70.0 / 312.4 mic/s (`fp16 B=8`) | 2.21 mic/s | 1293 to 1350 (med 1350) |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`, `480x464`) | PCC 0.999921, F1 0.9957, IoU 0.9915 | **72.59 mic/s** (13.78 ms) | 22.9 / 132.4 mic/s (`bf16 B=8`) | 0.77 mic/s | 1350 to 1350 (med 1350) |
| Topaz-Denoise `unet` | `3838x3710` full (`1280+96` tiled) | PCC 0.999978, PSNR 62.45 dB, SSIM 0.999957 | **0.403 s** (2.482 mic/s; 0.390 s isolated) | 1.864 s (tiled) / 0.373 s (full `fp16`) | 40.31 s (est) | 1350 to 1350 (med 1350) |
| Topaz-Denoise `unet-small` | `3838x3710` full (`1280+96` tiled) | PCC 0.999978, PSNR 62.27 dB, SSIM 0.999970 | **0.379 s** (2.641 mic/s; 0.375 s isolated) | 1.814 s (tiled) / 0.359 s (full `fp16`) | 40.59 s (est) | 1331 to 1350 (med 1350) |
| RELION `ClassRanker v1.0` | `B=64` / `B=128` / `B=256` (36 active classes parity) | PCC 0.999655, 100% selection match at 0.5 & 0.15 | **51,955 / 69,864 / 80,946 cls/s** (53,260 / 73,999 / 87,786 isolated) | 52,133 / 67,955 (`B=64`), 139,125 (`B=256`) | 3,231.4 cls/s | 1350 to 1350 (med 1350) |

## Commercial license notes

- `tt_microscopy/pick/` inference code is MIT licensed.
- Upstream pretrained weights for Topaz, Topaz-Denoise, and RELION ClassRanker are GPL-3.0, downloaded on demand with SHA-256 verification into `~/.cache/tt-microscopy/weights/` and loaded into static PyTorch/ttnn modules (no `exec()` on checkpoints).
- All three tools are free for commercial drug discovery with no per-seat fees. Academic-only pickers such as crYOLO are not used.

Reproduce with:

```bash
python benchmarks/pick/benchmark_pick_denoise_rank.py --chip 0
```
