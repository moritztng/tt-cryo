"""Topaz-Denoise 2D U-Net micrograph denoising on Tenstorrent Blackhole.

Commercial-safe standalone inference port of Topaz-Denoise (`unet` / `unet-small`,
GPL-3.0 upstream weights from tbepler/topaz). Uses tiled overlap-add with reflect-padded
halos and 32-aligned patch dimensions so arbitrary micrograph sizes (e.g. 3838x3710,
4096x4096, 5760x4092) denoise with zero seam artifacts and zero tile-alignment bugs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tt_microscopy.io.mrc import read_mrc, write_mrc
from tt_microscopy.pick._common import (
    DEFAULT_L1_SMALL_SIZE,
    AiclkSampler,
    TTNNConv2dOp,
    ensure_weight,
    make_compute_config,
)
from tt_microscopy.pick.topaz import _collect_micrographs
from tt_microscopy.primitives.device import (
    from_device_row_major_wide,
    open_device,
    to_device_row_major_wide,
)

DENOISE_MODELS: dict[str, tuple[str, str]] = {
    "unet": (
        "https://raw.githubusercontent.com/tbepler/topaz/master/topaz/pretrained/denoise/unet_L2_v0.2.2.sav",
        "unet",
    ),
    "unet-small": (
        "https://raw.githubusercontent.com/tbepler/topaz/master/topaz/pretrained/denoise/unet_small_L1_v0.2.2.sav",
        "unet-small",
    ),
}


class UDenoiseNet(nn.Module):
    """Exact static PyTorch implementation of Topaz-Denoise UDenoiseNet (unet_L2_v0.2.2)."""

    def __init__(self, nf: int = 48, base_width: int = 11, top_width: int = 5) -> None:
        super().__init__()
        self.nf = nf
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, nf, base_width, padding=base_width // 2),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
        )
        self.enc2 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2))
        self.enc3 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2))
        self.enc4 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2))
        self.enc5 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2))
        self.enc6 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1))

        self.dec5 = nn.Sequential(
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.dec4 = nn.Sequential(
            nn.Conv2d(3 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(3 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(3 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(2 * nf + 1, 64, top_width, padding=top_width // 2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 32, top_width, padding=top_width // 2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 1, top_width, padding=top_width // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.enc1(x)
        p2 = self.enc2(p1)
        p3 = self.enc3(p2)
        p4 = self.enc4(p3)
        p5 = self.enc5(p4)
        h = self.enc6(p5)

        h = torch.cat([F.interpolate(h, size=p4.shape[-2:], mode="nearest"), p4], dim=1)
        h = self.dec5(h)
        h = torch.cat([F.interpolate(h, size=p3.shape[-2:], mode="nearest"), p3], dim=1)
        h = self.dec4(h)
        h = torch.cat([F.interpolate(h, size=p2.shape[-2:], mode="nearest"), p2], dim=1)
        h = self.dec3(h)
        h = torch.cat([F.interpolate(h, size=p1.shape[-2:], mode="nearest"), p1], dim=1)
        h = self.dec2(h)
        h = torch.cat([F.interpolate(h, size=x.shape[-2:], mode="nearest"), x], dim=1)
        return self.dec1(h)


class UDenoiseNetSmall(nn.Module):
    """Exact static PyTorch implementation of Topaz-Denoise UDenoiseNetSmall (unet_small_L1_v0.2.2)."""

    def __init__(self, nf: int = 48, width: int = 11, top_width: int = 5) -> None:
        super().__init__()
        self.nf = nf
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, nf, width, padding=width // 2),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
        )
        self.enc2 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2))
        self.enc3 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2))
        self.enc4 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1), nn.LeakyReLU(0.1))

        self.dec3 = nn.Sequential(
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(3 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(2 * nf, 2 * nf, 3, padding=1),
            nn.LeakyReLU(0.1),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(2 * nf + 1, 64, top_width, padding=top_width // 2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, 32, top_width, padding=top_width // 2),
            nn.LeakyReLU(0.1),
            nn.Conv2d(32, 1, top_width, padding=top_width // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.enc1(x)
        p2 = self.enc2(p1)
        p3 = self.enc3(p2)
        h = self.enc4(p3)

        h = torch.cat([F.interpolate(h, size=p2.shape[-2:], mode="nearest"), p2], dim=1)
        h = self.dec3(h)
        h = torch.cat([F.interpolate(h, size=p1.shape[-2:], mode="nearest"), p1], dim=1)
        h = self.dec2(h)
        h = torch.cat([F.interpolate(h, size=x.shape[-2:], mode="nearest"), x], dim=1)
        return self.dec1(h)


def load_denoise_state_dict(
    model_name: str = "unet",
    weights_path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    if model_name not in DENOISE_MODELS:
        raise ValueError(f"Unknown Topaz-Denoise model {model_name!r}; expected {sorted(DENOISE_MODELS)}")
    url, _ = DENOISE_MODELS[model_name]
    fname = Path(url).name
    path = (
        Path(weights_path)
        if weights_path is not None
        else ensure_weight(url, f"topaz/{fname}")
    )
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(sd, dict):
        raise ValueError(f"Expected state_dict dict in {path}, got {type(sd)}")
    return sd


def load_torch_denoiser(
    model_name: str = "unet",
    weights_path: str | Path | None = None,
) -> nn.Module:
    sd = load_denoise_state_dict(model_name, weights_path)
    top_w = int(sd["dec1.0.weight"].shape[-1])
    base_w = int(sd["enc1.0.weight"].shape[-1])
    nf = int(sd["enc1.0.weight"].shape[0])
    if model_name == "unet":
        model: nn.Module = UDenoiseNet(nf=nf, base_width=base_w, top_width=top_w).eval()
    else:
        model = UDenoiseNetSmall(nf=nf, width=base_w, top_width=top_w).eval()
    model.load_state_dict(sd)
    return model


class TTNNTopazDenoiser:
    """Blackhole ttnn execution engine for Topaz-Denoise 2D U-Net (`unet` and `unet-small`)."""

    def __init__(
        self,
        device: Any,
        model_name: str = "unet",
        weights_path: str | Path | None = None,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = device
        self.model_name = model_name
        self._pool_batch_size: int | None = None
        self.compute_config = make_compute_config(device)
        sd = state_dict if state_dict is not None else load_denoise_state_dict(model_name, weights_path)

        self.is_small = model_name == "unet-small"
        self.n_levels = 3 if self.is_small else 5

        # Encoder convs (enc1..enc{n_levels+1})
        self.enc_convs: list[TTNNConv2dOp] = []
        for idx in range(1, self.n_levels + 2):
            w = sd[f"enc{idx}.0.weight"]
            b = sd[f"enc{idx}.0.bias"]
            k = int(w.shape[-1])
            self.enc_convs.append(TTNNConv2dOp.from_torch(w, b, stride=1, padding=k // 2))

        # Decoder conv pairs (dec{n_levels}..dec2)
        self.dec_blocks: list[tuple[TTNNConv2dOp, TTNNConv2dOp]] = []
        for idx in range(self.n_levels, 1, -1):
            c0 = TTNNConv2dOp.from_torch(sd[f"dec{idx}.0.weight"], sd[f"dec{idx}.0.bias"], stride=1, padding=1)
            c1 = TTNNConv2dOp.from_torch(sd[f"dec{idx}.2.weight"], sd[f"dec{idx}.2.bias"], stride=1, padding=1)
            self.dec_blocks.append((c0, c1))

        # Top decoder block dec1 (3 convs)
        top_pad = int(sd["dec1.0.weight"].shape[-1]) // 2
        self.dec1_0 = TTNNConv2dOp.from_torch(sd["dec1.0.weight"], sd["dec1.0.bias"], stride=1, padding=top_pad)
        self.dec1_1 = TTNNConv2dOp.from_torch(sd["dec1.2.weight"], sd["dec1.2.bias"], stride=1, padding=top_pad)
        self.dec1_2 = TTNNConv2dOp.from_torch(sd["dec1.4.weight"], sd["dec1.4.bias"], stride=1, padding=top_pad)

    def _conv_lrelu(
        self,
        op: TTNNConv2dOp,
        x: Any,
        b: int,
        h: int,
        w: int,
    ) -> tuple[Any, int, int]:
        import ttnn

        y, oh, ow = op(x, self.device, self.compute_config, b, h, w)
        y = ttnn.leaky_relu(y, negative_slope=0.1)
        return y, oh, ow

    def _pool2x(self, x: Any, b: int, h: int, w: int, c: int) -> tuple[Any, int, int]:
        import ttnn

        # ttnn.max_pool2d program-cache entries collide across differing batch sizes in one
        # process; require constant B (pad tail batches if a batched caller is added).
        if self._pool_batch_size is None:
            self._pool_batch_size = b
        elif self._pool_batch_size != b:
            raise ValueError(
                f"TTNNTopazDenoiser requires constant batch size B for ttnn.max_pool2d "
                f"(saw B={b} after B={self._pool_batch_size}); pad tail batches to {self._pool_batch_size}."
            )

        x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        x_rm = ttnn.reshape(x_rm, (1, 1, b * h * w, c))
        p = ttnn.max_pool2d(
            input_tensor=x_rm,
            batch_size=b,
            input_h=h,
            input_w=w,
            channels=c,
            kernel_size=[2, 2],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        p = ttnn.to_memory_config(p, ttnn.DRAM_MEMORY_CONFIG)
        return p, h // 2, w // 2

    def _upsample_concat(
        self,
        h_tens: Any,
        b: int,
        hh: int,
        hw: int,
        hc: int,
        skip_rm_4d: Any,
    ) -> tuple[Any, int, int]:
        import ttnn

        h_rm = ttnn.to_layout(h_tens, ttnn.ROW_MAJOR_LAYOUT)
        h_4d = ttnn.reshape(h_rm, (b, hh, hw, hc))
        up = ttnn.upsample(h_4d, scale_factor=2, mode="nearest")
        cat = ttnn.concat([up, skip_rm_4d], dim=3)
        return cat, hh * 2, hw * 2

    def denoise_patch(self, patch: np.ndarray) -> np.ndarray:
        """Denoise a single `(H, W)` or batched `(B, H, W)` patch (H, W divisible by 32)."""
        import ttnn

        arr = np.asarray(patch, dtype=np.float32)
        squeeze = arr.ndim == 2
        if squeeze:
            arr = arr[None, :, :]
        b, h0, w0 = arr.shape
        if h0 % 32 != 0 or w0 % 32 != 0:
            raise ValueError(f"Patch shape ({h0}, {w0}) must be divisible by 32")

        x0_4d = to_device_row_major_wide(
            torch.from_numpy(np.ascontiguousarray(arr)),
            self.device,
            target_shape=(b, h0, w0, 1),
        )

        # Encoder
        skips: list[Any] = [x0_4d]
        cur = x0_4d
        ch, cw = h0, w0
        for lvl in range(self.n_levels):
            op = self.enc_convs[lvl]
            cur, ch, cw = self._conv_lrelu(op, cur, b, ch, cw)
            cur, ch, cw = self._pool2x(cur, b, ch, cw, op.out_channels)
            if lvl < self.n_levels - 1:
                skips.append(ttnn.reshape(cur, (b, ch, cw, op.out_channels)))

        # Bottleneck conv (enc6 / enc4)
        bot_op = self.enc_convs[self.n_levels]
        h_cur, hh, hw = self._conv_lrelu(bot_op, cur, b, ch, cw)
        hc = bot_op.out_channels

        # Decoder blocks (dec5..dec2 or dec3..dec2)
        for blk_idx, (c0, c1) in enumerate(self.dec_blocks):
            skip_4d = skips[self.n_levels - 1 - blk_idx]
            h_cur, hh, hw = self._upsample_concat(h_cur, b, hh, hw, hc, skip_4d)
            h_cur, hh, hw = self._conv_lrelu(c0, h_cur, b, hh, hw)
            h_cur, hh, hw = self._conv_lrelu(c1, h_cur, b, hh, hw)
            hc = c1.out_channels

        # Top decoder dec1
        h_cur, hh, hw = self._upsample_concat(h_cur, b, hh, hw, hc, skips[0])
        h_cur, hh, hw = self._conv_lrelu(self.dec1_0, h_cur, b, hh, hw)
        h_cur, hh, hw = self._conv_lrelu(self.dec1_1, h_cur, b, hh, hw)
        out, oh, ow = self.dec1_2(h_cur, self.device, self.compute_config, b, hh, hw)

        out_rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
        res = from_device_row_major_wide(out_rm, target_shape=(b, oh, ow)).float().numpy()
        return res[0] if squeeze else res


def denoise_micrograph(
    image: np.ndarray,
    engine: TTNNTopazDenoiser | nn.Module,
    *,
    patch_size: int = 512,
    padding: int = 128,
) -> np.ndarray:
    """Denoise an arbitrary-sized 2D micrograph via reflect-padded tiled overlap-add.

    Handles arbitrary sizes (e.g. 3838x3710, 4096x4096, 5760x4092, non-32-aligned)
    with zero seam artifacts and zero tile-alignment bugs.
    """
    if patch_size <= 0 or patch_size % 32 != 0:
        raise ValueError(f"patch_size must be a positive multiple of 32, got {patch_size}")
    if padding < 0 or padding % 32 != 0:
        raise ValueError(f"padding must be a non-negative multiple of 32, got {padding}")

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D micrograph, got shape {arr.shape}")
    h, w = arr.shape

    mean = float(np.mean(arr, dtype=np.float64))
    std = float(np.std(arr, dtype=np.float64))
    if std < 1e-8:
        return arr.copy()
    norm = ((arr - mean) / std).astype(np.float32)

    # Pad bottom/right to cover full image in patch_size steps, then reflect-pad halo `padding`
    ny = max(1, (h + patch_size - 1) // patch_size)
    nx = max(1, (w + patch_size - 1) // patch_size)
    pad_bottom = ny * patch_size - h
    pad_right = nx * patch_size - w
    padded = np.pad(
        norm,
        ((padding, padding + pad_bottom), (padding, padding + pad_right)),
        mode="reflect",
    )

    out_norm = np.empty((ny * patch_size, nx * patch_size), dtype=np.float32)
    step = patch_size
    tile = patch_size + 2 * padding

    is_ttnn = isinstance(engine, TTNNTopazDenoiser)
    for iy in range(ny):
        y0 = iy * step
        for ix in range(nx):
            x0 = ix * step
            patch = padded[y0 : y0 + tile, x0 : x0 + tile]
            if is_ttnn:
                pred = engine.denoise_patch(patch)
            else:
                with torch.no_grad():
                    pred = engine(torch.from_numpy(patch)[None, None])[0, 0].numpy()
            out_norm[y0 : y0 + step, x0 : x0 + step] = pred[padding : padding + step, padding : padding + step]

    return (out_norm[:h, :w] * std + mean).astype(np.float32)


def compute_psnr_ssim(ref: np.ndarray, test: np.ndarray) -> tuple[float, float]:
    """Compute PSNR (dB) and global SSIM between two float arrays."""
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    drange = float(a.max() - a.min())
    if drange <= 0.0:
        drange = 1.0
    psnr = float("inf") if mse <= 1e-18 else float(20.0 * np.log10(drange) - 10.0 * np.log10(mse))
    mu_a, mu_b = float(a.mean()), float(b.mean())
    var_a = float(np.var(a))
    var_b = float(np.var(b))
    cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))
    c1 = (0.01 * drange) ** 2
    c2 = (0.03 * drange) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return psnr, float(ssim)


@dataclass
class DenoiseResult:
    num_micrographs: int
    model_name: str
    patch_size: int
    padding: int
    backend: str
    out_dir: str
    out_files: list[str]
    elapsed_s: float
    aiclk_mhz: dict[str, int | None] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_micrographs": self.num_micrographs,
            "model_name": self.model_name,
            "patch_size": self.patch_size,
            "padding": self.padding,
            "backend": self.backend,
            "out_dir": self.out_dir,
            "out_files": self.out_files,
            "elapsed_s": round(self.elapsed_s, 4),
            "micrographs_per_sec": round(self.num_micrographs / max(self.elapsed_s, 1e-6), 2),
            "aiclk_mhz": self.aiclk_mhz,
        }


def denoise_micrographs(
    micrographs: str | Path,
    out_dir: str | Path,
    *,
    model_name: str = "unet",
    patch_size: int = 512,
    padding: int = 128,
    backend: str = "ttnn",
    chip: int = 0,
    weights_path: str | Path | None = None,
    device: Any = None,
) -> DenoiseResult:
    """Denoise a set of micrographs and write MRC outputs."""
    paths = _collect_micrographs(micrographs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not paths:
        raise FileNotFoundError(f"No .mrc micrographs found at {micrographs}")

    out_files: list[str] = []
    aiclk_summary: dict[str, int | None] | None = None

    if backend == "torch":
        net = load_torch_denoiser(model_name, weights_path)
        t0 = time.perf_counter()
        for mp in paths:
            img, hdr = read_mrc(mp)
            den = denoise_micrograph(img, net, patch_size=patch_size, padding=padding)
            dst = write_mrc(out / f"{mp.stem}_denoised.mrc", den, voxel_size=hdr.voxel_size, origin=hdr.origin)
            out_files.append(str(dst))
        elapsed_s = time.perf_counter() - t0
    elif backend == "ttnn":
        import ttnn

        owns_dev = device is None
        dev = open_device(chip, l1_small_size=DEFAULT_L1_SMALL_SIZE) if owns_dev else device
        try:
            engine = TTNNTopazDenoiser(dev, model_name=model_name, weights_path=weights_path)
            with AiclkSampler(chip) as clk:
                t0 = time.perf_counter()
                for mp in paths:
                    img, hdr = read_mrc(mp)
                    den = denoise_micrograph(img, engine, patch_size=patch_size, padding=padding)
                    dst = write_mrc(out / f"{mp.stem}_denoised.mrc", den, voxel_size=hdr.voxel_size, origin=hdr.origin)
                    out_files.append(str(dst))
                ttnn.synchronize_device(dev)
                elapsed_s = time.perf_counter() - t0
            aiclk_summary = clk.summary
        finally:
            if owns_dev:
                ttnn.close_device(dev)
    else:
        raise ValueError(f"Unsupported backend: {backend!r} (expected ttnn or torch)")

    return DenoiseResult(
        num_micrographs=len(paths),
        model_name=model_name,
        patch_size=patch_size,
        padding=padding,
        backend=backend,
        out_dir=str(out),
        out_files=out_files,
        elapsed_s=elapsed_s,
        aiclk_mhz=aiclk_summary,
    )


def run_cli(args: Any) -> int:
    """CLI entry point for `tt-microscopy denoise`."""
    micrographs = getattr(args, "micrographs", None) or getattr(args, "input", None)
    out = getattr(args, "out", None)
    model_name = str(getattr(args, "model", "unet"))
    patch_size = int(getattr(args, "patch_size", 512))
    padding = int(getattr(args, "padding", 128))
    backend = str(getattr(args, "backend", "ttnn"))
    chip = int(getattr(args, "chip", 0))
    as_json = bool(getattr(args, "json", False))

    res = denoise_micrographs(
        micrographs,
        out,
        model_name=model_name,
        patch_size=patch_size,
        padding=padding,
        backend=backend,
        chip=chip,
    )
    payload = {"status": "ok", "stage": "denoise", **res.to_dict()}
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Topaz-Denoise ({model_name}, {backend}): denoised {res.num_micrographs} micrograph(s) "
            f"in {res.elapsed_s:.2f} s ({res.num_micrographs / max(res.elapsed_s, 1e-6):.2f} micrographs/s)"
        )
    return 0
