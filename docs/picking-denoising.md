# Picking, Denoising, and 2D Class Ranking on Tenstorrent

`tt-cryo` runs three commercial-safe cryo-EM neural models natively on Tenstorrent hardware (`ttnn`):

- **Topaz** (`tt-cryo pick`): ResNet8 particle picking (`resnet8_u64` / `resnet8_u32`) with Fourier-crop downsampling, exact 2x2 space-to-depth input folding, and 2D non-maximum suppression to RELION coordinate `.star` files.
- **Topaz-Denoise** (`tt-cryo denoise`): 2D U-Net micrograph denoising (`unet` / `unet-small`) with reflect-padded 32-aligned tiled overlap-add for arbitrary micrograph sizes (3838x3710, 4096x4096, 5760x4092).
- **RELION ClassRanker** (`tt-cryo rank`): ClassRanker v1.0 2D CNN and metadata scorer reading RELION `optimiser.star` / `model.star` + `classes.mrcs` + `data.star` and writing `rank_model.star`, `class_averages.star`, and filtered `particles.star`.

## Usage

### Denoise micrographs

```bash
tt-cryo denoise \
  --micrographs MotionCorr/job002/corrected_micrographs.star \
  --out Denoise/job003 \
  --model unet \
  --chip 0
```

Options: `--model unet|unet-small`, `--patch-size 512`, `--padding 128`, `--backend ttnn|torch`, `--dry-run`, `--json`.

### Pick particles with Topaz

```bash
tt-cryo pick \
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
tt-cryo rank \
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
| Topaz `resnet8_u64` | Strided (`scale=4`, `960x928`) | PCC 0.999863, F1 0.9877, IoU 0.9756 | **569.21 mic/s** (`B=8`, `B=1`: 468.32) | 70.0 / 312.4 mic/s (`fp16 B=8`) | 2.53 mic/s | 1268 to 1350 (med 1350) |
| Topaz `resnet8_u64` | Dense `fill()` (`scale=8`, `480x464`) | PCC 0.999823, F1 0.9957, IoU 0.9915 | **233.48 mic/s** (`B=8`, `B=1`: 215.34) | 22.9 / 132.4 mic/s (`bf16 B=8`) | 0.97 mic/s | 1250 to 1350 (med 1350) |
| Topaz-Denoise `unet` | `3838x3710` full (`1280+96` tiled) | PCC 0.999975, PSNR 61.15 dB, SSIM 0.999976 | **0.139 s** (7.18 mic/s) | 1.864 s (tiled) / 0.373 s (full `fp16`) | 40.30 s (est) | 1318 to 1350 (med 1325) |
| Topaz-Denoise `unet-small` | `3838x3710` full (`1280+96` tiled) | PCC 0.999972, PSNR 62.95 dB, SSIM 0.999973 | **0.132 s** (7.56 mic/s) | 1.814 s (tiled) / 0.359 s (full `fp16`) | 33.97 s (est) | 1318 to 1350 (med 1337) |
| RELION `ClassRanker v1.0` | `B=64` / `B=128` / `B=256` (36 active classes parity) | PCC 0.999947, 100% selection match at 0.5 & 0.15 | **244,154 / 288,815 / 334,570 cls/s** | 52,133 / 67,955 (`B=64`), 139,125 (`B=256`) | 3,057.6 cls/s | 1350 to 1350 (med 1350) |

## Commercial license notes

- `tt_cryo/pick/` inference code is MIT licensed.
- Upstream pretrained weights for Topaz and Topaz-Denoise are GPL-3.0 and RELION ClassRanker's are CC BY 4.0, all downloaded on demand with SHA-256 verification into `~/.cache/tt-cryo/weights/` and loaded into static PyTorch/ttnn modules (no `exec()` on checkpoints).
- All three tools are free for commercial drug discovery with no per-seat fees. Academic-only pickers such as crYOLO are not used.

Reproduce with:

```bash
python benchmarks/pick/benchmark_pick_denoise_rank.py \
  --micrograph path/to/micrograph.mrc \
  --select-dir path/to/Select/job007 --chip 0
```
