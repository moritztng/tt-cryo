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

Measured on a single Blackhole p300c card with live AICLK sampled during inference (`results/pick_denoise_rank_qb2.json`). Micrograph input: RELION 5.0 tutorial micrograph (`3838x3710`, `0.885 A/px`). ClassRanker input: `Select/job009` (36 active classes of 50, `64x64` averages + 24 metadata features, verified against both PyTorch fp32 and RELION's golden `rank_model.star`).

| Model | Mode / Input | Parity vs PyTorch fp32 | 1x Blackhole | CPU baseline | Speedup vs CPU | Active AICLK (MHz) |
|---|---|---|---|---|---|---|
| Topaz `resnet8_u64` | Strided (`scale=4`, `960x928`) | PCC 0.999990, F1 0.9980, IoU 0.9960 | 40.27 mic/s (24.8 ms) | 2.71 mic/s (370 ms) | 14.9x | 1350 (med 1350) |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`, `480x464`) | PCC 0.999993, F1 1.0000, IoU 1.0000 | 8.44 mic/s (118.4 ms) | 1.01 mic/s (986 ms) | 8.3x | 1318 to 1350 (med 1350) |
| Topaz-Denoise `unet` | Tiled `512+128` (`3838x3710` full) | PCC 0.999997, PSNR 75.11 dB, SSIM 0.999997 | 0.337 mic/s (2.97 s) | 44.40 s (est) | 15.0x | 1300 to 1350 (med 1350) |
| Topaz-Denoise `unet-small` | Tiled `512+128` (`3838x3710` full) | PCC 0.999997, PSNR 71.85 dB, SSIM 0.999996 | 0.355 mic/s (2.82 s) | 44.63 s (est) | 15.8x | 1243 to 1350 (med 1350) |
| RELION `ClassRanker v1.0` | `B=64` timed (36 active classes parity) | PCC 0.999993, 100% selection match at 0.5 & 0.15 | 16,800.3 classes/s (3.81 ms/64) | 3,513.0 classes/s | 4.78x | 1343 to 1350 (med 1350) |

## Commercial license notes

- `tt_microscopy/pick/` inference code is MIT licensed.
- Upstream pretrained weights for Topaz, Topaz-Denoise, and RELION ClassRanker are GPL-3.0, downloaded on demand with SHA-256 verification into `~/.cache/tt-microscopy/weights/` and loaded into static PyTorch/ttnn modules (no `exec()` on checkpoints).
- All three tools are free for commercial drug discovery with no per-seat fees. Academic-only pickers such as crYOLO are not used.

Reproduce with:

```bash
python benchmarks/pick/benchmark_pick_denoise_rank.py --chip 0
```
