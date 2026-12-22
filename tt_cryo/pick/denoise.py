"""Topaz-Denoise 2D U-Net micrograph denoising on Tenstorrent Blackhole.

Commercial-safe standalone inference port of Topaz-Denoise (`unet` / `unet-small`,
GPL-3.0 upstream weights from tbepler/topaz; Bepler et al., Nat Commun 2020,
doi:10.1038/s41467-020-18952-1). Uses tiled overlap-add with reflect-padded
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

from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.pick._fast_host import (
    denoise_prep_tile_s2d_bf16_fast,
    denoise_prep_tile_s2d_bf16_from_f16_fast,
    denoise_unpack_p2s_chfirst_write_f32_fast,
    std_mean_f16_fast,
    std_mean_f32_fast,
)
from tt_cryo.pick._common import (
    DEFAULT_L1_SMALL_SIZE,
    DEFAULT_TRACE_REGION_SIZE,
    bf16_torch_to_float32,
    float32_to_bf16_torch,
    AiclkSampler,
    TTNNConv2dOp,
    ensure_weight,
    has_multi_cq,
    make_compute_config,
    open_device,
)
from tt_cryo.pick.topaz import _collect_micrographs
from tt_cryo.primitives.device import (
    program_cache_for,
    from_device_row_major_wide,
    to_device_row_major_wide,
    wide_row_major_shape,
)

TOPAZ_COMMIT_SHA = "021faba2b70834decf3e1c77bd2092b46e751cc5"

DENOISE_MODELS: dict[str, tuple[str, str, str]] = {
    "unet": (
        f"https://raw.githubusercontent.com/tbepler/topaz/{TOPAZ_COMMIT_SHA}/topaz/pretrained/denoise/unet_L2_v0.2.2.sav",
        "unet",
        "02709ad0bfe382f221b7ed9d4f9c14981689c2e0222e004036f925a002819c3e",
    ),
    "unet-small": (
        f"https://raw.githubusercontent.com/tbepler/topaz/{TOPAZ_COMMIT_SHA}/topaz/pretrained/denoise/unet_small_L1_v0.2.2.sav",
        "unet-small",
        "bae9b9f81de2d115cc3d6b41854de2e23178962487a8d2c9e6744cc2348ce352",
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
    url, _, sha256 = DENOISE_MODELS[model_name]
    fname = Path(url).name
    path = (
        Path(weights_path)
        if weights_path is not None
        else ensure_weight(url, f"topaz/{fname}", sha256=sha256)
    )
    sd = torch.load(path, map_location="cpu", weights_only=True)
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


def fold_upsample2x_conv5x5(weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Algebraically fold 2x nearest upsample + same-padded 5x5 conv into a 3x3 sub-pixel conv.

    Maps `(Cout, Cin, 5, 5)` + `(Cout,)` -> `(4*Cout, Cin, 3, 3)` + `(4*Cout,)` with
    output channels ordered `(2_py, 2_px, Cout)` so a single 4D permute `(0, 2, 1, 3)`
    recovers the exact `(B, 2*H, 2*W, Cout)` feature map everywhere including borders.
    """
    cout, cin, kh, kw = weight.shape
    if kh != 5 or kw != 5:
        raise ValueError(f"Expected 5x5 kernel, got {(kh, kw)}")
    w3 = torch.zeros((4, cout, cin, 3, 3), dtype=weight.dtype)
    for py in range(2):
        for px in range(2):
            p_idx = py * 2 + px
            for ky in range(5):
                dy = (py + ky - 2) // 2
                for kx in range(5):
                    dx = (px + kx - 2) // 2
                    w3[p_idx, :, :, dy + 1, dx + 1] += weight[:, :, ky, kx]
    return w3.reshape(4 * cout, cin, 3, 3).contiguous(), bias.repeat(4).contiguous()


def fold_conv5x5_polyphase2x2(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Algebraically fold a same-padded 5x5 conv into a 2x2 polyphase 3x3 conv at half resolution.

    Maps `(Cout, Cin, 5, 5)` -> `(4*Cout, 4*Cin, 3, 3)` with input/output channel groups
    ordered `(2_py, 2_px, C)`, exact everywhere including borders.
    """
    cout, cin, kh, kw = weight.shape
    if kh != 5 or kw != 5:
        raise ValueError(f"Expected 5x5 kernel, got {(kh, kw)}")
    w3 = torch.zeros((4, cout, 4, cin, 3, 3), dtype=weight.dtype)
    for py in range(2):
        for px in range(2):
            p = py * 2 + px
            for ky in range(5):
                dy, qy = divmod(py + ky - 2, 2)
                for kx in range(5):
                    dx, qx = divmod(px + kx - 2, 2)
                    q = qy * 2 + qx
                    w3[p, :, q, :, dy + 1, dx + 1] += weight[:, :, ky, kx]
    w_out = w3.reshape(4 * cout, 4 * cin, 3, 3).contiguous()
    b_out = bias.repeat(4).contiguous() if bias is not None else None
    return w_out, b_out


def fold_enc1_11x11_polyphase2x2(
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int]]]:
    """Fold same-padded 11x11 conv (`1 -> C`) into four 2x2 polyphase 6x6 convs (`4 -> C`).

    Combined with elementwise max across the 4 phases, this is algebraically identical to
    `max_pool2d(leaky_relu(conv11x11(x)), 2)` everywhere including borders, without ever
    materializing a full-resolution activation tensor.
    """
    cout, cin, kh, kw = weight.shape
    if cin != 1 or kh != 11 or kw != 11:
        raise ValueError(f"Expected (Cout, 1, 11, 11) kernel, got {tuple(weight.shape)}")
    phases: list[tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int]]] = []
    for py in range(2):
        for px in range(2):
            sy0 = 3 if py == 0 else 2
            sx0 = 3 if px == 0 else 2
            w6 = torch.zeros((cout, 4, 6, 6), dtype=weight.dtype)
            for ky in range(11):
                dy, qy = divmod(py + ky - 5, 2)
                for kx in range(11):
                    dx, qx = divmod(px + kx - 5, 2)
                    w6[:, qy * 2 + qx, dy + sy0, dx + sx0] += weight[:, 0, ky, kx]
            # ttnn.conv2d 4-tuple padding is (pad_top, pad_bottom, pad_left, pad_right)
            pad4 = (sy0, 5 - sy0, sx0, 5 - sx0)
            phases.append((w6.contiguous(), bias.contiguous(), pad4))
    return phases


def _f32_to_bf16_u16_rne(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def _pack_s2d_2x2_bf16_np(arr: np.ndarray, b: int, h0: int, w0: int) -> torch.Tensor:
    bf16_u16 = _f32_to_bf16_u16_rne(arr).reshape(b, h0, w0)
    u32 = bf16_u16.view(np.uint32)
    hs, ws = h0 // 2, w0 // 2
    s2d_u32 = np.empty((b, hs, ws, 2), dtype=np.uint32)
    s2d_u32[:, :, :, 0] = u32[:, 0::2, :]
    s2d_u32[:, :, :, 1] = u32[:, 1::2, :]
    return torch.from_numpy(s2d_u32.view(np.uint16).reshape(b, hs, ws, 4)).view(torch.bfloat16)


def _pack_s2d_2x2_bf16(t_bf16: torch.Tensor, b: int, h0: int, w0: int) -> torch.Tensor:
    return (
        t_bf16.reshape(b, h0 // 2, 2, w0 // 2, 2)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, h0 // 2, w0 // 2, 4)
        .contiguous()
    )


def _unpack_p2s_2x2_f32(t_bf16: torch.Tensor, b: int, h0: int, w0: int) -> np.ndarray:
    t_out = (
        t_bf16.reshape(b, h0 // 2, w0 // 2, 2, 2)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, h0, w0)
        .contiguous()
    )
    return bf16_torch_to_float32(t_out)


def _unpack_p2s_2x2_chfirst_f32(t_bf16: torch.Tensor, b: int, h0: int, w0: int) -> np.ndarray:
    u16 = t_bf16.view(torch.uint16).numpy().reshape(b, 2, 2, h0 // 2, w0 // 2)
    out_u16 = np.empty((b, h0, w0), dtype=np.uint16)
    out_u16[:, 0::2, 0::2] = u16[:, 0, 0]
    out_u16[:, 0::2, 1::2] = u16[:, 0, 1]
    out_u16[:, 1::2, 0::2] = u16[:, 1, 0]
    out_u16[:, 1::2, 1::2] = u16[:, 1, 1]
    out_u32 = out_u16.astype(np.uint32) << np.uint32(16)
    return out_u32.view(np.float32)


def _reflect_indices(n: int, pad_before: int, pad_after: int) -> np.ndarray:
    """1D index map matching np.pad(..., (pad_before, pad_after), mode="reflect") exactly."""
    idx = np.arange(-pad_before, n + pad_after, dtype=np.int64)
    if n <= 1:
        return np.zeros_like(idx)
    period = 2 * (n - 1)
    idx = np.abs(idx) % period
    return np.where(idx >= n, period - idx, idx)


_DEC1_CAT_X0_KDIR = Path(__file__).resolve().parent / "kernels" / "dec1_cat_x0"
_DRAM_STRIP_TO_SHARDED_KDIR = Path(__file__).resolve().parent / "kernels" / "dram_tile_strip_to_sharded"
_UPSAMPLE2X_STRIP_TO_SHARDED_KDIR = Path(__file__).resolve().parent / "kernels" / "upsample2x_strip_to_sharded"
_CROP_SHARDED_TO_DRAM_KDIR = Path(__file__).resolve().parent / "kernels" / "crop_sharded_to_dram_tile"
_ENC2_MAXPOOL2X2_CROP_KDIR = Path(__file__).resolve().parent / "kernels" / "enc2_maxpool2x2_crop"
_MAXPOOL2X2_SHARDED_ANYW_KDIR = Path(__file__).resolve().parent / "kernels" / "maxpool2x2_sharded_anyw"
_UPSAMPLE2X_ANYW_KDIR = Path(__file__).resolve().parent / "kernels" / "upsample2x_anyw"
_ENC1_MAX4_CROP_KDIR = Path(__file__).resolve().parent / "kernels" / "enc1_max4_crop"
_SLICE_X0_STRIP_KDIR = Path(__file__).resolve().parent / "kernels" / "slice_x0_strip"
_MAXPOOL2X2_TILE_KDIR = Path(__file__).resolve().parent / "kernels" / "maxpool2x2_tile"
_UPSAMPLE2X_TILE_KDIR = Path(__file__).resolve().parent / "kernels" / "upsample2x_tile"
_DEC1_OUT_KDIR = Path(__file__).resolve().parent / "kernels" / "dec1_crop_untilize_chfirst"


def _dec1_crop_untilize_chfirst_op(
    out_s: Any, out_rm: Any, dev: Any, hh: int, hw: int, t0: int, t1: int, out_y0: int
) -> Any:
    """Fused s2i + crop + scatter + transpose + untilize: out_s L1 sharded TILE -> out_rm DRAM RM (1,1,4,hh*hw)."""
    import ttnn

    ss = out_s.memory_config().shard_spec
    shard_h = int(ss.shape[0])
    tr_per_core = shard_h // 32
    cg_per_row = hw // 32
    total_tr = int(out_s.shape[2]) // 32
    tr_valid_start = t0 * cg_per_row
    tr_valid_end = t1 * cg_per_row
    out_tr_base = out_y0 * cg_per_row
    out_row_bytes = hh * hw * 2

    row_major = ss.orientation == ttnn.ShardOrientation.ROW_MAJOR
    coords = ttnn.corerange_to_cores(ss.grid, row_wise=row_major)
    r_args = []
    cur = 0
    for c in coords:
        cnt = min(tr_per_core, max(0, total_tr - cur))
        r_args.append((c, [cur, cnt]))
        cur += cnt

    cb_buf0, cb_buf1 = 0, 1
    cbs = [
        ttnn.CBDescriptor(
            total_size=256,
            core_ranges=ss.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_buf0, data_format=ttnn.bfloat16, page_size=256)],
        ),
        ttnn.CBDescriptor(
            total_size=256,
            core_ranges=ss.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_buf1, data_format=ttnn.bfloat16, page_size=256)],
        ),
    ]
    r_ct = list(ttnn.TensorAccessorArgs(out_rm).get_compile_time_args()) + [cb_buf0, cb_buf1]
    k_read = ttnn.KernelDescriptor(
        kernel_source=str(_DEC1_OUT_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ss.grid,
        compile_time_args=r_ct,
        common_runtime_args=[out_s.buffer_address(), out_rm.buffer_address(), out_row_bytes, tr_valid_start, tr_valid_end, out_tr_base],
        runtime_args=r_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_read], semaphores=[], cbs=cbs)
    return ttnn.generic_op([out_s, out_rm], prog)


def _slice_x0_strip_op(x0_wide: Any, dev: Any, hw0: int, yi0: int, yi1: int) -> Any:
    """Direct-to-L1 HEIGHT_SHARDED strip slice: x0_wide (1, 1, hh0, hw0*4) [yi0:yi1] -> (1, 1, sh_e*hw0, 4) L1."""
    import ttnn

    sh_e = yi1 - yi0
    total_px = sh_e * hw0
    row_bytes = hw0 * 8
    grid = dev.compute_with_storage_grid_size()
    nx, ny = int(grid.x), int(grid.y)
    n_cores = nx * ny
    shard_h = ((total_px + n_cores - 1) // n_cores + 31) // 32 * 32
    n_used = (total_px + shard_h - 1) // shard_h
    full_rows, rem_cols = n_used // nx, n_used % nx
    ranges = []
    if full_rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, full_rows - 1)))
    if rem_cols > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem_cols - 1, full_rows)))
    core_set = ttnn.CoreRangeSet(ranges)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_set, (shard_h, 4), ttnn.ShardOrientation.ROW_MAJOR),
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, total_px, 4]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        dev,
        mc,
    )
    r_args = [
        (ttnn.CoreCoord(cid % nx, cid // nx), [cid * shard_h, min(shard_h, max(0, total_px - cid * shard_h))])
        for cid in range(n_used)
    ]
    cb_tmp = 0
    cbs = [
        ttnn.CBDescriptor(
            total_size=row_bytes,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_tmp, data_format=ttnn.bfloat16, page_size=row_bytes)],
        ),
    ]
    r_ct = list(ttnn.TensorAccessorArgs(x0_wide).get_compile_time_args()) + [cb_tmp]
    k_read = ttnn.KernelDescriptor(
        kernel_source=str(_SLICE_X0_STRIP_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=r_ct,
        common_runtime_args=[x0_wide.buffer_address(), out.buffer_address(), hw0, yi0],
        runtime_args=r_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_read], semaphores=[], cbs=cbs)
    ttnn.generic_op([x0_wide, out], prog)
    return out


def _maxpool2x2_tile_op(x_tile: Any, dev: Any, h: int, w: int, c: int) -> Any:
    """SFPU-accelerated exact bf16 2x2 max-pool: TILE (1,1,h*w,c) -> TILE (1,1,(h/2)*(w/2),c)."""
    import ttnn

    oh, ow = h // 2, w // 2
    wt = w // 32
    ct_num = (c + 31) // 32
    n_otr = (oh * ow) // 32
    out = ttnn.empty(
        (1, 1, oh * ow, c),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    g = dev.compute_with_storage_grid_size()
    nx, ny = int(g.x), int(g.y)
    n_cores = nx * ny
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    base_n, rem_n = n_otr // n_cores, n_otr % n_cores
    rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cid = cy * nx + cx
            cnt = base_n + (1 if cid < rem_n else 0)
            rt_r[cx][cy] = [cur, cnt]
            rt_c[cx][cy] = [cnt * ct_num]
            rt_w[cx][cy] = [cur, cnt]
            cur += cnt
    cbs = [
        ttnn.CBDescriptor(
            total_size=8 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=4 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=4 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    k_r = ttnn.KernelDescriptor(
        kernel_source=str(_MAXPOOL2X2_TILE_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(x_tile).get_compile_time_args()) + [0, 1, ct_num],
        common_runtime_args=[x_tile.buffer_address(), wt],
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_c = ttnn.KernelDescriptor(
        kernel_source=str(_ENC1_MAX4_CROP_KDIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[0, 2],
        common_runtime_args=[],
        runtime_args=rt_c,
        config=ttnn.ComputeConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=str(_MAXPOOL2X2_TILE_KDIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=list(ttnn.TensorAccessorArgs(out).get_compile_time_args()) + [2, ct_num],
        common_runtime_args=[out.buffer_address()],
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([x_tile, out], ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs))
    return out


def _upsample2x_tile_op(x_tile: Any, dev: Any, h: int, w: int, c: int) -> Any:
    """220-RISC exact 2x nearest upsample: TILE (1,1,h*w,c) -> TILE (1,1,(2*h)*(2*w),c)."""
    import ttnn

    oh, ow = h * 2, w * 2
    wh = w // 16
    ct_num = (c + 31) // 32
    n_itr = (h * w) // 32
    out = ttnn.empty(
        (1, 1, oh * ow, c),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    g = dev.compute_with_storage_grid_size()
    nx, ny = int(g.x), int(g.y)
    n_riscs = nx * ny * 2
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    base_n, rem_n = n_itr // n_riscs, n_itr % n_riscs
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cid = cy * nx + cx
            nr = base_n + (1 if 2 * cid < rem_n else 0)
            nw = base_n + (1 if 2 * cid + 1 < rem_n else 0)
            rt_r[cx][cy] = [cur, nr]
            cur += nr
            rt_w[cx][cy] = [cur, nw]
            cur += nw
    cbs = [
        ttnn.CBDescriptor(
            total_size=ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=2 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=2 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    acc = (
        list(ttnn.TensorAccessorArgs(x_tile).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    )
    cargs = [x_tile.buffer_address(), out.buffer_address(), wh]
    ksrc = str(_UPSAMPLE2X_TILE_KDIR / "reader.cpp")
    k_r = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [0, 1, ct_num],
        common_runtime_args=cargs,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [2, 3, ct_num],
        common_runtime_args=cargs,
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([x_tile, out], ttnn.ProgramDescriptor(kernels=[k_r, k_w], semaphores=[], cbs=cbs))
    return out


def _enc1_max4_crop_op(
    zs: Any, out_cur: Any, dev: Any, hw0: int, pad_c: int, t0_e: int, t1_e: int, y0_e: int
) -> Any:
    """Fused s2i + 4-way polyphase channel max + halo crop + strip scatter into DRAM TILE cur."""
    import ttnn

    ss = zs.memory_config().shard_spec
    shard_h = int(ss.shape[0])
    tr_per_core = shard_h // 32
    nc_out = pad_c // 32
    cg_per_row = hw0 // 32
    total_tr = int(zs.shape[2]) // 32
    tr_valid_start = t0_e * cg_per_row
    tr_valid_end = t1_e * cg_per_row
    out_tr_base = y0_e * cg_per_row

    row_major = ss.orientation == ttnn.ShardOrientation.ROW_MAJOR
    coords = ttnn.corerange_to_cores(ss.grid, row_wise=row_major)
    r_args, c_args, w_args = [], [], []
    cur = 0
    for c in coords:
        cnt = min(tr_per_core, max(0, total_tr - cur))
        v_lo = max(cur, tr_valid_start)
        v_hi = min(cur + cnt, tr_valid_end)
        v_tiles = max(0, v_hi - v_lo) * nc_out
        r_args.append((c, [cur, cnt]))
        c_args.append((c, [v_tiles]))
        w_args.append((c, [cur, cnt]))
        cur += cnt

    cb_in, cb_out = 0, 16
    cbs = [
        ttnn.CBDescriptor(
            total_size=8 * 2048,
            core_ranges=ss.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=4 * 2048,
            core_ranges=ss.grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    w_ct = list(ttnn.TensorAccessorArgs(out_cur).get_compile_time_args()) + [cb_out, nc_out]
    k_read = ttnn.KernelDescriptor(
        kernel_source=str(_ENC1_MAX4_CROP_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ss.grid,
        compile_time_args=[cb_in, nc_out],
        common_runtime_args=[zs.buffer_address(), tr_valid_start, tr_valid_end],
        runtime_args=r_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_comp = ttnn.KernelDescriptor(
        kernel_source=str(_ENC1_MAX4_CROP_KDIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ss.grid,
        compile_time_args=[cb_in, cb_out],
        runtime_args=c_args,
        config=ttnn.ComputeConfigDescriptor(),
    )
    k_write = ttnn.KernelDescriptor(
        kernel_source=str(_ENC1_MAX4_CROP_KDIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ss.grid,
        compile_time_args=w_ct,
        common_runtime_args=[out_cur.buffer_address(), tr_valid_start, tr_valid_end, out_tr_base],
        runtime_args=w_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_read, k_comp, k_write], semaphores=[], cbs=cbs)
    return ttnn.generic_op([zs, out_cur], prog)


def _dec1_cat_x0_op(h_cur: Any, x0_wide: Any, dev: Any, hh: int, hw: int, yi0: int, yi1: int) -> Any:
    """Fused slice(h_cur) + slice/pad/tilize(x0) + concat([h_s, x0_s_32], dim=3) directly into L1 HEIGHT_SHARDED."""
    import ttnn

    sh = yi1 - yi0
    h_c = int(h_cur.shape[3])
    nc_h = h_c // 32
    cg_per_row = hw // 32
    total_tr = sh * cg_per_row

    grid = dev.compute_with_storage_grid_size()
    nx, ny = int(grid.x), int(grid.y)
    n_cores = nx * ny
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    per_core = (total_tr + n_cores - 1) // n_cores

    out_spec = ttnn.TensorSpec(
        ttnn.Shape([1, 1, sh * hw, h_c + 32]),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        shard_spec=ttnn.ShardSpec(all_cores, (per_core * 32, h_c + 32), ttnn.ShardOrientation.ROW_MAJOR),
        buffer_type=ttnn.BufferType.L1,
    )
    out = ttnn.allocate_tensor_on_device(out_spec, dev)

    r_args, c_args, w_args = [], [], []
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cnt = min(per_core, max(0, total_tr - cur))
            coord = ttnn.CoreCoord(cx, cy)
            r_args.append((coord, [cur, cnt]))
            c_args.append((coord, [cnt]))
            w_args.append((coord, [cnt]))
            cur += cnt

    cb_x0_rm, cb_scratch, cb_x0_tile = 1, 2, 16
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_x0_rm, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=256,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_scratch, data_format=ttnn.bfloat16, page_size=256)],
        ),
        ttnn.CBDescriptor(
            total_size=2 * 1088,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_x0_tile, data_format=ttnn.bfloat8_b, page_size=1088)],
        ),
    ]
    r_ct = (
        list(ttnn.TensorAccessorArgs(h_cur).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(x0_wide).get_compile_time_args())
        + [cb_x0_rm, cb_scratch, nc_h]
    )
    k_read = ttnn.KernelDescriptor(
        kernel_source=str(_DEC1_CAT_X0_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=r_ct,
        common_runtime_args=[h_cur.buffer_address(), x0_wide.buffer_address(), out.buffer_address(), hw * 8, cg_per_row, yi0],
        runtime_args=r_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_comp = ttnn.KernelDescriptor(
        kernel_source=str(_DEC1_CAT_X0_KDIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[cb_x0_rm, cb_x0_tile],
        runtime_args=c_args,
        config=ttnn.ComputeConfigDescriptor(),
    )
    k_write = ttnn.KernelDescriptor(
        kernel_source=str(_DEC1_CAT_X0_KDIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[cb_x0_tile, nc_h],
        common_runtime_args=[out.buffer_address()],
        runtime_args=w_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k_read, k_comp, k_write], semaphores=[], cbs=cbs)
    return ttnn.generic_op([h_cur, x0_wide, out], prog)


def _dram_tile_strip_to_sharded_op(x_dram: Any, dev: Any, w: int, yi0: int, yi1: int) -> Any:
    """220-RISC DMA slice of DRAM TILE_LAYOUT row-strip [yi0..yi1) directly into L1 HEIGHT_SHARDED."""
    import ttnn

    sh = yi1 - yi0
    c = int(x_dram.shape[3])
    c_pad = ((c + 31) // 32) * 32
    ct_num = c_pad // 32
    is_bfp8 = x_dram.dtype == ttnn.bfloat8_b
    tile_bytes = 1088 if is_bfp8 else 2048
    wt = w // 32
    total_tr = sh * wt

    grid = dev.compute_with_storage_grid_size()
    nx, ny = int(grid.x), int(grid.y)
    n_cores = nx * ny
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    per_core = (total_tr + n_cores - 1) // n_cores

    out_spec = ttnn.TensorSpec(
        ttnn.Shape([1, 1, sh * w, c]),
        dtype=x_dram.dtype,
        layout=ttnn.TILE_LAYOUT,
        memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        shard_spec=ttnn.ShardSpec(all_cores, (per_core * 32, c_pad), ttnn.ShardOrientation.ROW_MAJOR),
        buffer_type=ttnn.BufferType.L1,
    )
    out = ttnn.allocate_tensor_on_device(out_spec, dev)

    rt_r, rt_w = [], []
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cnt = min(per_core, max(0, total_tr - cur))
            h1 = cnt // 2
            h2 = cnt - h1
            coord = ttnn.CoreCoord(cx, cy)
            rt_r.append((coord, [0, cur, h1]))
            rt_w.append((coord, [h1, cur + h1, h2]))
            cur += cnt

    ct_args = list(ttnn.TensorAccessorArgs(x_dram).get_compile_time_args()) + [ct_num, tile_bytes]
    cargs = [x_dram.buffer_address(), out.buffer_address(), yi0 * wt]
    ksrc = str(_DRAM_STRIP_TO_SHARDED_KDIR / "reader.cpp")
    k_r = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=ct_args,
        common_runtime_args=cargs,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=ct_args,
        common_runtime_args=cargs,
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([x_dram, out], ttnn.ProgramDescriptor(kernels=[k_r, k_w], semaphores=[], cbs=[]))
    return out


def _upsample2x_strip_to_sharded_op(x_tile: Any, dev: Any, h: int, w: int, c: int, yi0: int, yi1: int) -> Any:
    """220-RISC exact 2x nearest upsample of strip [yi0..yi1) directly into L1 HEIGHT_SHARDED TILE_LAYOUT."""
    import ttnn

    sh = yi1 - yi0
    uw = w * 2
    wh = w // 16
    c_pad = ((c + 31) // 32) * 32
    ct_num = c_pad // 32
    total_tr = sh * wh

    grid = dev.compute_with_storage_grid_size()
    nx, ny = int(grid.x), int(grid.y)
    n_cores = nx * ny
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    per_core = (total_tr + n_cores - 1) // n_cores

    out_spec = ttnn.TensorSpec(
        ttnn.Shape([1, 1, sh * uw, c]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        shard_spec=ttnn.ShardSpec(all_cores, (per_core * 32, c_pad), ttnn.ShardOrientation.ROW_MAJOR),
        buffer_type=ttnn.BufferType.L1,
    )
    out = ttnn.allocate_tensor_on_device(out_spec, dev)

    rt_r, rt_w = [], []
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cnt = min(per_core, max(0, total_tr - cur))
            h1 = cnt // 2
            h2 = cnt - h1
            coord = ttnn.CoreCoord(cx, cy)
            rt_r.append((coord, [0, cur, h1]))
            rt_w.append((coord, [h1, cur + h1, h2]))
            cur += cnt

    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=2 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    acc = list(ttnn.TensorAccessorArgs(x_tile).get_compile_time_args())
    cargs = [x_tile.buffer_address(), out.buffer_address(), wh, yi0]
    ksrc = str(_UPSAMPLE2X_STRIP_TO_SHARDED_KDIR / "reader.cpp")
    k_r = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [0, ct_num],
        common_runtime_args=cargs,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [1, ct_num],
        common_runtime_args=cargs,
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([x_tile, out], ttnn.ProgramDescriptor(kernels=[k_r, k_w], semaphores=[], cbs=cbs))
    return out


def _crop_sharded_to_dram_tile_op(
    x_sharded: Any, out_dram: Any, dev: Any, w: int, t0: int, t1: int, out_y0: int
) -> Any:
    """220-RISC halo-crop from L1 HEIGHT_SHARDED TILE_LAYOUT directly into DRAM TILE_LAYOUT."""
    import ttnn

    ss = x_sharded.memory_config().shard_spec
    tr_per_core = int(ss.shape[0]) // 32
    c_pad = ((int(x_sharded.shape[3]) + 31) // 32) * 32
    ct_num = c_pad // 32
    is_bfp8 = x_sharded.dtype == ttnn.bfloat8_b
    tile_bytes = 1088 if is_bfp8 else 2048
    wt = w // 32
    total_tr = int(x_sharded.shape[2]) // 32
    tr_valid_start = t0 * wt
    tr_valid_end = t1 * wt
    out_tr_base = out_y0 * wt

    row_major = ss.orientation == ttnn.ShardOrientation.ROW_MAJOR
    coords = ttnn.corerange_to_cores(ss.grid, row_wise=row_major)
    rt_r, rt_w = [], []
    cur = 0
    for c in coords:
        cnt = min(tr_per_core, max(0, total_tr - cur))
        v_lo = max(cur, tr_valid_start)
        v_hi = min(cur + cnt, tr_valid_end)
        v_cnt = max(0, v_hi - v_lo)
        l_off = v_lo - cur
        h1 = v_cnt // 2
        h2 = v_cnt - h1
        rt_r.append((c, [l_off, v_lo, h1]))
        rt_w.append((c, [l_off + h1, v_lo + h1, h2]))
        cur += cnt

    ct_args = list(ttnn.TensorAccessorArgs(out_dram).get_compile_time_args()) + [ct_num, tile_bytes]
    cargs = [x_sharded.buffer_address(), out_dram.buffer_address(), tr_valid_start, out_tr_base]
    ksrc = str(_CROP_SHARDED_TO_DRAM_KDIR / "writer.cpp")
    k_r = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ss.grid,
        compile_time_args=ct_args,
        common_runtime_args=cargs,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ss.grid,
        compile_time_args=ct_args,
        common_runtime_args=cargs,
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.generic_op([x_sharded, out_dram], ttnn.ProgramDescriptor(kernels=[k_r, k_w], semaphores=[], cbs=[]))


def _enc2_maxpool2x2_crop_op(
    y_sharded: Any, out_dram: Any, dev: Any, w: int, t0: int, t1: int, out_y0: int
) -> Any:
    """Fused L1 HEIGHT_SHARDED -> SFPU 2x2 max-pool -> halo-cropped DRAM TILE_LAYOUT."""
    import ttnn

    ss = y_sharded.memory_config().shard_spec
    tr_per_core = int(ss.shape[0]) // 32
    c_pad = ((int(y_sharded.shape[3]) + 31) // 32) * 32
    ct_num = c_pad // 32
    wt = w // 32

    # t0, t1, out_y0 are multiples of 4 -> exact pooled tile-row alignment even for odd wt.
    local_otr0 = ((t0 // 2) * wt) // 2
    n_otr_total = (((t1 - t0) // 2) * wt) // 2
    out_otr0 = ((out_y0 // 2) * wt) // 2

    grid = dev.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    n_cores = gx * gy
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    noc_xs = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0)).x) for cx in range(gx)]
    noc_ys = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, cy)).y) for cy in range(gy)]

    rt_r, rt_c, rt_w = [], [], []
    base_per = n_otr_total // n_cores
    rem = n_otr_total % n_cores
    cur = 0
    for idx in range(n_cores):
        cnt = base_per + (1 if idx < rem else 0)
        coord = ttnn.CoreCoord(idx % gx, idx // gx)
        rt_r.append((coord, [local_otr0 + cur, cnt]))
        rt_c.append((coord, [cnt * ct_num]))
        rt_w.append((coord, [out_otr0 + cur, cnt]))
        cur += cnt

    cb_in, cb_tmp, cb_out = 0, 1, 16
    cbs = [
        ttnn.CBDescriptor(
            total_size=8 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=8 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_tmp, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=8 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    w_acc = list(ttnn.TensorAccessorArgs(out_dram).get_compile_time_args())
    k_r = ttnn.KernelDescriptor(
        kernel_source=str(_ENC2_MAXPOOL2X2_CROP_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[cb_in, cb_tmp, ct_num],
        common_runtime_args=[y_sharded.buffer_address(), wt, tr_per_core, gx] + noc_xs + noc_ys,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_c = ttnn.KernelDescriptor(
        kernel_source=str(_ENC1_MAX4_CROP_KDIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[cb_in, cb_out],
        runtime_args=rt_c,
        config=ttnn.ComputeConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=str(_ENC2_MAXPOOL2X2_CROP_KDIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=w_acc + [cb_out, ct_num],
        common_runtime_args=[out_dram.buffer_address()],
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.generic_op([y_sharded, out_dram], ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs))



def _maxpool2x2_sharded_anyw_op(y_sharded: Any, dev: Any, h: int, w: int, c: int) -> Any:
    """General even-W L1 HEIGHT_SHARDED TILE -> SFPU 2x2 max-pool -> DRAM TILE."""
    import ttnn

    oh, ow = h // 2, w // 2
    out_px = oh * ow
    n_otr = (out_px + 31) // 32
    ss = y_sharded.memory_config().shard_spec
    tr_per_core = int(ss.shape[0]) // 32
    c_pad = ((c + 31) // 32) * 32
    ct_num = c_pad // 32

    out = ttnn.empty(
        (1, 1, out_px, c),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    grid = dev.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    n_cores = gx * gy
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    noc_xs = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0)).x) for cx in range(gx)]
    noc_ys = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, cy)).y) for cy in range(gy)]

    rt_r, rt_c, rt_w = [], [], []
    base_per, rem = n_otr // n_cores, n_otr % n_cores
    cur = 0
    for idx in range(n_cores):
        cnt = base_per + (1 if idx < rem else 0)
        coord = ttnn.CoreCoord(idx % gx, idx // gx)
        rt_r.append((coord, [cur, cnt]))
        rt_c.append((coord, [cnt * ct_num]))
        rt_w.append((coord, [cur, cnt]))
        cur += cnt

    cb_in, cb_tmp, cb_out = 0, 1, 16
    cbs = [
        ttnn.CBDescriptor(
            total_size=8 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_in, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=2 * ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_tmp, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=4 * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    w_acc = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    k_r = ttnn.KernelDescriptor(
        kernel_source=str(_MAXPOOL2X2_SHARDED_ANYW_KDIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[cb_in, cb_tmp, ct_num],
        common_runtime_args=[y_sharded.buffer_address(), w, ow, out_px, tr_per_core, gx] + noc_xs + noc_ys,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_c = ttnn.KernelDescriptor(
        kernel_source=str(_ENC1_MAX4_CROP_KDIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[cb_in, cb_out],
        runtime_args=rt_c,
        config=ttnn.ComputeConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=str(_ENC2_MAXPOOL2X2_CROP_KDIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=w_acc + [cb_out, ct_num],
        common_runtime_args=[out.buffer_address()],
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([y_sharded, out], ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs))
    return out


def _upsample2x_anyw_op(x_tile: Any, dev: Any, h: int, w: int, c: int) -> Any:
    """220-RISC general 2x nearest upsample: DRAM TILE (1,1,h*w,c) -> DRAM TILE (1,1,(2*h)*(2*w),c)."""
    import ttnn

    oh, ow = h * 2, w * 2
    out_px = oh * ow
    n_otr = (out_px + 31) // 32
    ct_num = (c + 31) // 32
    out = ttnn.empty(
        (1, 1, out_px, c),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    g = dev.compute_with_storage_grid_size()
    nx, ny = int(g.x), int(g.y)
    n_riscs = nx * ny * 2
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
    base_n, rem_n = n_otr // n_riscs, n_otr % n_riscs
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cid = cy * nx + cx
            nr = base_n + (1 if 2 * cid < rem_n else 0)
            nw = base_n + (1 if 2 * cid + 1 < rem_n else 0)
            rt_r[cx][cy] = [cur, nr]
            cur += nr
            rt_w[cx][cy] = [cur, nw]
            cur += nw
    cbs = [
        ttnn.CBDescriptor(
            total_size=ct_num * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
        )
        for i in (0, 1, 2, 3)
    ]
    acc = (
        list(ttnn.TensorAccessorArgs(x_tile).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    )
    cargs = [x_tile.buffer_address(), out.buffer_address(), w, ow, out_px]
    ksrc = str(_UPSAMPLE2X_ANYW_KDIR / "reader.cpp")
    k_r = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [0, 1, ct_num],
        common_runtime_args=cargs,
        runtime_args=rt_r,
        config=ttnn.ReaderConfigDescriptor(),
    )
    k_w = ttnn.KernelDescriptor(
        kernel_source=ksrc,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [2, 3, ct_num],
        common_runtime_args=cargs,
        runtime_args=rt_w,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([x_tile, out], ttnn.ProgramDescriptor(kernels=[k_r, k_w], semaphores=[], cbs=cbs))
    return out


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
        self._trace_enabled: bool = True
        self._traces: dict[tuple[int, int, int], tuple[int, Any, Any, tuple[int, int] | None, int, int]] = {}
        self._traces_2cq: dict[tuple[int, int, int], tuple[Any, ...]] = {}
        self.compute_config = make_compute_config(device, math_fidelity="HiFi2", fp32_dest_acc_en=False)
        self.lofi_compute_config = make_compute_config(device, math_fidelity="LoFi", fp32_dest_acc_en=False)
        self.fp32_compute_config = make_compute_config(device, math_fidelity="HiFi2", fp32_dest_acc_en=True)
        sd = state_dict if state_dict is not None else load_denoise_state_dict(model_name, weights_path)

        self.is_small = model_name == "unet-small"
        self.n_levels = 3 if self.is_small else 5

        self._full_poly = (
            int(sd["enc1.0.weight"].shape[-1]) == 11
            and int(sd["dec1.0.weight"].shape[-1]) == 5
        )
        self.enc1_poly: list[TTNNConv2dOp] = []
        self.enc1_poly_fused: TTNNConv2dOp | None = None
        self._enc1_cout: int = int(sd["enc1.0.weight"].shape[0])
        self._enc1_pad_c: int = ((self._enc1_cout + 31) // 32) * 32
        if self._full_poly:
            phases = fold_enc1_11x11_polyphase2x2(
                sd["enc1.0.weight"].detach().float(), sd["enc1.0.bias"].detach().float()
            )
            pad_c = self._enc1_pad_c
            w7_all = torch.zeros((4 * pad_c, 4, 7, 7), dtype=torch.float32)
            b7_all = torch.zeros((4 * pad_c,), dtype=torch.float32)
            for idx_p, (w6, b6, pad4) in enumerate(phases):
                pt, _pb, pl, _pr = pad4
                off = idx_p * pad_c
                w7_all[off : off + self._enc1_cout, :, 3 - pt : 9 - pt, 3 - pl : 9 - pl] = w6
                b7_all[off : off + self._enc1_cout] = b6
            self.enc1_poly_fused = TTNNConv2dOp.from_torch(
                w7_all.contiguous(),
                b7_all.contiguous(),
                stride=1,
                padding=3,
                activation="leaky_relu",
                weights_dtype="bfloat8_b",
                dram_slice_pixels=185_000,
                act_block_h_override=128,
            )
            self.enc1_poly_l1 = TTNNConv2dOp.from_torch(
                w7_all.contiguous(),
                b7_all.contiguous(),
                stride=1,
                padding=3,
                activation="leaky_relu",
                weights_dtype="bfloat8_b",
                output_dtype="bfloat16",
                l1_full=True,
                shard_layout="height",
                deallocate_activation=True,
                act_block_h_override=256,
            )

        # Encoder convs (enc1..enc{n_levels+1}): fuse LeakyReLU(0.1) and emit ROW_MAJOR
        # directly so max_pool2d / upsample need zero layout conversions.
        self.enc_convs: list[TTNNConv2dOp] = []
        for idx in range(1, self.n_levels + 2):
            w = sd[f"enc{idx}.0.weight"]
            b = sd[f"enc{idx}.0.bias"]
            if self._full_poly and idx == 2 and int(w.shape[1]) == self._enc1_cout and self._enc1_pad_c != self._enc1_cout:
                w_pad = torch.zeros((w.shape[0], self._enc1_pad_c, w.shape[2], w.shape[3]), dtype=w.dtype)
                w_pad[:, : self._enc1_cout] = w
                w = w_pad
            k = int(w.shape[-1])
            sl_px = 185_000 if idx in (1, 2) else 0
            is_mid_enc = idx >= 3
            self.enc_convs.append(
                TTNNConv2dOp.from_torch(
                    w,
                    b,
                    stride=1,
                    padding=k // 2,
                    activation="leaky_relu",
                    output_layout=None if (2 <= idx <= self.n_levels + 1 and _MAXPOOL2X2_TILE_KDIR.is_dir()) else "row_major",
                    weights_dtype="bfloat8_b",
                    l1_full=is_mid_enc,
                    shard_layout="height" if is_mid_enc else None,
                    dram_slice_pixels=sl_px,
                    act_block_h_override=128 if idx in (2, 3) else (64 if is_mid_enc else 0),
                    force_split_reader=is_mid_enc,
                )
            )

        # Decoder conv blocks (dec{n_levels}..dec2): algebraically split c0 along the
        # concatenated input channels (up + skip) into c0_up(up) + c0_skip(skip) so we
        # eliminate every expensive ROW_MAJOR ttnn.concat on the decoder path.
        self.dec_blocks: list[tuple[TTNNConv2dOp, TTNNConv2dOp, TTNNConv2dOp]] = []
        for blk_i, idx in enumerate(range(self.n_levels, 1, -1)):
            w0 = sd[f"dec{idx}.0.weight"]
            b0 = sd[f"dec{idx}.0.bias"]
            skip_c = int(self.enc_convs[self.n_levels - 2 - blk_i].out_channels)
            up_c = int(w0.shape[1]) - skip_c
            is_dec2 = idx == 2
            is_deep = idx >= 3
            c0_up = TTNNConv2dOp.from_torch(
                w0[:, :up_c].contiguous(),
                b0,
                stride=1,
                padding=1,
                weights_dtype="bfloat8_b",
                output_dtype="bfloat8_b" if is_dec2 else "bfloat16",
                l1_full=is_deep,
                shard_layout="height" if is_deep else None,
                dram_slice_pixels=185_000 if is_dec2 else 0,
                dram_min_slices=0,
                act_block_h_override=128 if (is_dec2 or is_deep) else 0,
                force_split_reader=is_deep,
            )
            w_sk = w0[:, up_c:].contiguous()
            if self._full_poly and is_dec2 and int(w_sk.shape[1]) == self._enc1_cout and self._enc1_pad_c != self._enc1_cout:
                w_sk_pad = torch.zeros((w_sk.shape[0], self._enc1_pad_c, w_sk.shape[2], w_sk.shape[3]), dtype=w_sk.dtype)
                w_sk_pad[:, : self._enc1_cout] = w_sk
                w_sk = w_sk_pad
            c0_sk = TTNNConv2dOp.from_torch(
                w_sk,
                None,
                stride=1,
                padding=1,
                weights_dtype="bfloat8_b",
                output_dtype="bfloat8_b" if is_dec2 else "bfloat16",
                l1_full=is_deep,
                shard_layout="height" if is_deep else None,
                dram_slice_pixels=185_000 if is_dec2 else 0,
                dram_min_slices=0,
                act_block_h_override=96 if is_dec2 else (128 if is_deep else 0),
                force_split_reader=is_deep,
            )
            dec2_poly_fused = is_dec2 and self._full_poly and (int(sd["dec1.0.weight"].shape[1]) - 1) % 32 == 0
            c1 = TTNNConv2dOp.from_torch(
                sd[f"dec{idx}.2.weight"],
                sd[f"dec{idx}.2.bias"],
                stride=1,
                padding=1,
                activation="leaky_relu",
                output_layout=None if (dec2_poly_fused or (is_deep and _UPSAMPLE2X_TILE_KDIR.is_dir())) else "row_major",
                weights_dtype="bfloat8_b",
                output_dtype="bfloat8_b" if (is_dec2 and dec2_poly_fused) else "bfloat16",
                l1_full=is_deep,
                shard_layout="height" if is_deep else None,
                deallocate_activation=is_deep,
                dram_slice_pixels=185_000 if dec2_poly_fused else (70_000 if is_dec2 else 0),
                act_block_h_override=128 if (is_deep or dec2_poly_fused) else 0,
                force_split_reader=is_deep,
            )
            self.dec_blocks.append((c0_up, c0_sk, c1))

        # Top decoder block dec1: when top_k == 5, fold the entire 3-layer 5x5 dec1
        # block algebraically into 2x2 polyphase 3x3 convs at half resolution (H/2 x W/2),
        # eliminating upsample2x and all full-resolution high-channel activations.
        w_d10 = sd["dec1.0.weight"]
        b_d10 = sd["dec1.0.bias"]
        top_k = int(w_d10.shape[-1])
        top_pad = top_k // 2
        c_up = int(w_d10.shape[1]) - 1
        self._dec1_0_cout = int(w_d10.shape[0])
        self._dec1_poly = top_k == 5
        if self._dec1_poly:
            w_up_f, b_up_f = fold_upsample2x_conv5x5(w_d10[:, :c_up].detach().float(), b_d10.detach().float())
            w_x0_f, _ = fold_conv5x5_polyphase2x2(w_d10[:, c_up:].detach().float(), None)
            w_d11_f, b_d11_f = fold_conv5x5_polyphase2x2(
                sd["dec1.2.weight"].detach().float(), sd["dec1.2.bias"].detach().float()
            )
            w_d12_f, b_d12_f = fold_conv5x5_polyphase2x2(
                sd["dec1.4.weight"].detach().float(), sd["dec1.4.bias"].detach().float()
            )
            # Fuse dec1_0 along concatenated TILE input [h(c_up), pad32(x0)] and split output
            # into two 128-ch halves with fused LeakyReLU(0.1) in bfloat8_b, eliminating dec1_0_x0,
            # dec1_0_add_lrelu, and dec1_1_slice. dec1_2 remains bfloat16 with fp32_dest_acc_en.
            self._dec1_0_poly_c = int(w_up_f.shape[0])
            half_c = self._dec1_0_poly_c // 2
            self._dec1_fused_cat = (c_up % 32 == 0)
            if self._dec1_fused_cat:
                import ttnn as _ttnn

                eye4x32 = torch.zeros((4, 32), dtype=torch.bfloat16)
                for _i in range(4):
                    eye4x32[_i, _i] = 1.0
                self._x0_pad_mat = _ttnn.from_torch(
                    eye4x32,
                    dtype=_ttnn.bfloat16,
                    layout=_ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=_ttnn.DRAM_MEMORY_CONFIG,
                )
                w_cat = torch.zeros((self._dec1_0_poly_c, c_up + 32, 3, 3), dtype=torch.float32)
                w_cat[:, :c_up] = w_up_f
                w_cat[:, c_up : c_up + 4] = w_x0_f
                self.dec1_0_a = TTNNConv2dOp.from_torch(
                    w_cat[:half_c].contiguous(),
                    b_up_f[:half_c].contiguous(),
                    stride=1,
                    padding=1,
                    activation="leaky_relu",
                    weights_dtype="bfloat8_b",
                    output_dtype="bfloat16",
                    dram_slice_pixels=140_000,
                    act_block_h_override=96,
                )
                self.dec1_0_b = TTNNConv2dOp.from_torch(
                    w_cat[half_c:].contiguous(),
                    b_up_f[half_c:].contiguous(),
                    stride=1,
                    padding=1,
                    activation="leaky_relu",
                    weights_dtype="bfloat8_b",
                    output_dtype="bfloat16",
                    dram_slice_pixels=140_000,
                    act_block_h_override=96,
                )
            else:
                self._x0_pad_mat = None
                self.dec1_0_up = TTNNConv2dOp.from_torch(
                    w_up_f,
                    b_up_f,
                    stride=1,
                    padding=1,
                    weights_dtype="bfloat8_b",
                    dram_slice_pixels=48_000,
                )
                self.dec1_0_x0 = TTNNConv2dOp.from_torch(
                    w_x0_f,
                    None,
                    stride=1,
                    padding=1,
                    weights_dtype="bfloat8_b",
                    dram_slice_pixels=68_000,
                )
            self.dec1_1_a = TTNNConv2dOp.from_torch(
                w_d11_f[:, :half_c].contiguous(),
                b_d11_f,
                stride=1,
                padding=1,
                weights_dtype="bfloat8_b",
                output_dtype="bfloat16",
                dram_slice_pixels=140_000 if self._dec1_fused_cat else 48_000,
                act_block_h_override=96 if self._dec1_fused_cat else 0,
            )
            self.dec1_1_b = TTNNConv2dOp.from_torch(
                w_d11_f[:, half_c:].contiguous(),
                None,
                stride=1,
                padding=1,
                weights_dtype="bfloat8_b",
                output_dtype="bfloat16",
                dram_slice_pixels=140_000 if self._dec1_fused_cat else 48_000,
                act_block_h_override=96 if self._dec1_fused_cat else 0,
            )
            self.dec1_2 = TTNNConv2dOp.from_torch(
                w_d12_f,
                b_d12_f,
                stride=1,
                padding=1,
                output_layout="tile",
                weights_dtype="bfloat16",
                dram_slice_pixels=185_000,
                act_block_h_override=96,
            )
        else:
            self.dec1_0_up = TTNNConv2dOp.from_torch(
                w_d10[:, :c_up].contiguous(),
                b_d10,
                stride=1,
                padding=top_pad,
                weights_dtype="bfloat8_b",
            )
            self.dec1_0_x0 = TTNNConv2dOp.from_torch(
                w_d10[:, c_up:].contiguous(),
                None,
                stride=1,
                padding=top_pad,
                weights_dtype="bfloat8_b",
                dram_slice_pixels=185_000,
                act_block_h_override=64,
            )
            self.dec1_1 = TTNNConv2dOp.from_torch(
                sd["dec1.2.weight"],
                sd["dec1.2.bias"],
                stride=1,
                padding=top_pad,
                activation="leaky_relu",
                weights_dtype="bfloat8_b",
                dram_slice_pixels=185_000,
                act_block_h_override=64,
            )
            self.dec1_2 = TTNNConv2dOp.from_torch(
                sd["dec1.4.weight"],
                sd["dec1.4.bias"],
                stride=1,
                padding=top_pad,
                output_layout="row_major",
                weights_dtype="bfloat16",
                dram_slice_pixels=275_000,
                act_block_h_override=64,
            )
    def release_traces(self) -> None:
        import ttnn

        for tid, *_ in self._traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()
        for tid0, tid1, *_ in self._traces_2cq.values():
            for tid in (tid0, tid1):
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
        self._traces_2cq.clear()

    def _get_dec1_l1_ops(self) -> tuple[Any, ...]:
        ops = getattr(self, "_dec1_l1_ops", None)
        if ops is not None:
            return ops

        def _l1(
            op: TTNNConv2dOp, *, dealloc: bool = False, abh: int = 192, out_dtype: str = "bfloat16"
        ) -> TTNNConv2dOp:
            return TTNNConv2dOp(
                weight_host=op.weight_host,
                bias_host=op.bias_host,
                in_channels=op.in_channels,
                out_channels=op.out_channels,
                kernel_size=op.kernel_size,
                stride=op.stride,
                padding=op.padding,
                dilation=op.dilation,
                activation=op.activation,
                leaky_relu_slope=op.leaky_relu_slope,
                output_layout=None,
                weights_dtype=op.weights_dtype,
                output_dtype=out_dtype,
                l1_full=True,
                shard_layout="height",
                deallocate_activation=dealloc,
                act_block_h_override=abh,
                enable_weights_double_buffer=True,
            )

        ops = (
            _l1(self.dec1_0_a, dealloc=False, abh=224, out_dtype="bfloat8_b"),
            _l1(self.dec1_0_b, dealloc=True, abh=96, out_dtype="bfloat8_b"),
            _l1(self.dec1_1_a, dealloc=True, abh=224),
            _l1(self.dec1_1_b, dealloc=True, abh=96),
            _l1(self.dec1_2, dealloc=True, abh=224),
        )
        self._dec1_l1_ops = ops
        return ops

    def _get_enc2_l1_op(self) -> TTNNConv2dOp:
        op = getattr(self, "_enc2_l1_op", None)
        if op is not None:
            return op
        base = self.enc_convs[1]
        op = TTNNConv2dOp(
            weight_host=base.weight_host,
            bias_host=base.bias_host,
            in_channels=base.in_channels,
            out_channels=base.out_channels,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            activation=base.activation,
            leaky_relu_slope=base.leaky_relu_slope,
            output_layout=None,
            weights_dtype=base.weights_dtype,
            output_dtype="bfloat16",
            l1_full=True,
            shard_layout="height",
            deallocate_activation=True,
            act_block_h_override=256,
            enable_weights_double_buffer=True,
            enable_act_double_buffer=True,
        )
        self._enc2_l1_op = op
        return op

    def _get_dec2_l1_ops(self) -> tuple[TTNNConv2dOp, TTNNConv2dOp, TTNNConv2dOp]:
        ops = getattr(self, "_dec2_l1_ops", None)
        if ops is not None:
            return ops
        c0_up_d, c0_sk_d, c1_d = self.dec_blocks[-1]

        def _l1(op: TTNNConv2dOp, *, dealloc: bool = False) -> TTNNConv2dOp:
            return TTNNConv2dOp(
                weight_host=op.weight_host,
                bias_host=op.bias_host,
                in_channels=op.in_channels,
                out_channels=op.out_channels,
                kernel_size=op.kernel_size,
                stride=op.stride,
                padding=op.padding,
                dilation=op.dilation,
                activation=op.activation,
                leaky_relu_slope=op.leaky_relu_slope,
                output_layout=None,
                weights_dtype=op.weights_dtype,
                output_dtype="bfloat8_b",
                l1_full=True,
                shard_layout="height",
                deallocate_activation=dealloc,
                act_block_h_override=256,
                enable_weights_double_buffer=True,
                enable_act_double_buffer=False,
            )

        ops = (_l1(c0_up_d, dealloc=True), _l1(c0_sk_d, dealloc=True), _l1(c1_d, dealloc=True))
        self._dec2_l1_ops = ops
        return ops

    def _pool2x(self, x_rm: Any, b: int, h: int, w: int, c: int) -> tuple[Any, int, int]:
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

        if (
            b == 1
            and h % 2 == 0
            and w % 2 == 0
            and hasattr(x_rm, "is_sharded")
            and x_rm.is_sharded()
            and x_rm.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            and hasattr(ttnn, "TILE_LAYOUT")
            and getattr(x_rm, "layout", None) == ttnn.TILE_LAYOUT
            and getattr(x_rm, "dtype", None) == getattr(ttnn, "bfloat16", None)
            and _MAXPOOL2X2_SHARDED_ANYW_KDIR.is_dir()
            and _ENC1_MAX4_CROP_KDIR.is_dir()
            and _ENC2_MAXPOOL2X2_CROP_KDIR.is_dir()
        ):
            p = _maxpool2x2_sharded_anyw_op(x_rm, self.device, h, w, c)
            ttnn.deallocate(x_rm)
            return p, h // 2, w // 2
        if hasattr(x_rm, "is_sharded") and x_rm.is_sharded():
            x_d = ttnn.sharded_to_interleaved(x_rm, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(x_rm)
            x_rm = x_d
        if (
            b == 1
            and w % 32 == 0
            and h % 2 == 0
            and ((h // 2) * (w // 2)) % 32 == 0
            and hasattr(ttnn, "TILE_LAYOUT")
            and getattr(x_rm, "layout", None) == ttnn.TILE_LAYOUT
            and getattr(x_rm, "dtype", None) == getattr(ttnn, "bfloat16", None)
            and _MAXPOOL2X2_TILE_KDIR.is_dir()
            and _ENC1_MAX4_CROP_KDIR.is_dir()
        ):
            p = _maxpool2x2_tile_op(x_rm, self.device, h, w, c)
            return p, h // 2, w // 2
        if getattr(x_rm, "layout", None) != ttnn.ROW_MAJOR_LAYOUT:
            x_rm = ttnn.to_layout(x_rm, ttnn.ROW_MAJOR_LAYOUT)
        x_shape = getattr(x_rm, "shape", None)
        x_flat = x_rm if (x_shape is not None and tuple(x_shape) == (1, 1, b * h * w, c)) else ttnn.reshape(x_rm, (1, 1, b * h * w, c))
        p = ttnn.max_pool2d(
            input_tensor=x_flat,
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
        return p, h // 2, w // 2

    def _run_graph(self, x0_4d: Any, b: int, h0: int, w0: int, out_dst: Any = None) -> tuple[Any, int, int]:
        import ttnn

        lrelu = ttnn.UnaryWithParam(ttnn.UnaryOpType.LEAKY_RELU, 0.1)

        # If caller kept the wide 2D ROW_MAJOR buffer (hh0, hw0*4) to skip the
        # costly 2D->4D->2D reshape round-trips, create a 0-copy (1, 1, hh0, hw0*4) view
        # once and only materialize 4D (1, hh0, hw0, 4) if a fallback path needs it.
        x0_wide_view: Any = None
        if (
            self._full_poly
            and b == 1
            and len(x0_4d.shape) == 2
            and int(x0_4d.shape[0]) == h0 // 2
            and int(x0_4d.shape[1]) == (w0 // 2) * 4
        ):
            x0_wide_view = ttnn.reshape(x0_4d, (1, 1, h0 // 2, (w0 // 2) * 4))
            x0_4d_lazy: list[Any] = [None]

            def _get_x0_4d() -> Any:
                if x0_4d_lazy[0] is None:
                    x0_4d_lazy[0] = ttnn.reshape(x0_4d, (1, h0 // 2, w0 // 2, 4))
                return x0_4d_lazy[0]
        else:
            def _get_x0_4d() -> Any:
                return x0_4d

        # Encoder (every conv emits ROW_MAJOR with fused LeakyReLU(0.1))
        skips: list[Any] = [x0_4d]
        if self._full_poly and self.enc1_poly_fused is not None:
            hh0, hw0 = h0 // 2, w0 // 2
            n_px = b * hh0 * hw0
            pad_c = self._enc1_pad_c
            if b == 1 and hw0 % 32 == 0 and hh0 >= 128 and n_px > 80_000 and getattr(self, "enc1_poly_l1", None) is not None:
                max_sh = 248
                e1_strips: list[tuple[int, int, int, int, int]] = []
                y0_e = 0
                while y0_e < hh0:
                    if y0_e == 0:
                        yi0, yi1 = 0, min(hh0, max_sh)
                        y1_e = hh0 if yi1 == hh0 else (yi1 - 3)
                    else:
                        yi0 = max(0, y0_e - 3)
                        yi1 = yi0 + max_sh
                        if yi1 >= hh0:
                            yi1 = hh0
                            yi0 = max(0, hh0 - max_sh)
                            y1_e = hh0
                        else:
                            y1_e = yi1 - 3
                    e1_strips.append((yi0, yi1, y0_e - yi0, y1_e - yi0, y0_e))
                    y0_e = y1_e
                use_max4_kernel = (pad_c % 32 == 0) and _ENC1_MAX4_CROP_KDIR.is_dir()
                if use_max4_kernel:
                    cur = ttnn.empty(
                        (1, 1, hh0 * hw0, pad_c),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    if _SLICE_X0_STRIP_KDIR.is_dir():
                        x0_wide_e1 = x0_wide_view if x0_wide_view is not None else ttnn.reshape(x0_4d, (1, 1, hh0, hw0 * 4))
                    else:
                        x0_wide_e1 = None
                    for yi0, yi1, t0_e, t1_e, out_y0 in e1_strips:
                        sh_e = yi1 - yi0
                        if x0_wide_e1 is not None:
                            xs = _slice_x0_strip_op(x0_wide_e1, self.device, hw0, yi0, yi1)
                        else:
                            xs = ttnn.slice(_get_x0_4d(), [0, yi0, 0, 0], [1, yi1, hw0, 4], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        zs, _, _ = self.enc1_poly_l1(xs, self.device, self.lofi_compute_config, 1, sh_e, hw0)
                        _enc1_max4_crop_op(zs, cur, self.device, hw0, pad_c, t0_e, t1_e, out_y0)
                        ttnn.deallocate(zs)
                else:
                    e1_parts: list[Any] = []
                    for yi0, yi1, t0_e, t1_e, _ in e1_strips:
                        sh_e = yi1 - yi0
                        xs = ttnn.slice(_get_x0_4d(), [0, yi0, 0, 0], [1, yi1, hw0, 4], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        zs, _, _ = self.enc1_poly_l1(xs, self.device, self.lofi_compute_config, 1, sh_e, hw0)
                        z_l1 = ttnn.sharded_to_interleaved(zs, ttnn.L1_MEMORY_CONFIG)
                        ttnn.deallocate(zs)
                        z01, z23 = ttnn.split(z_l1, 2 * pad_c, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
                        ttnn.deallocate(z_l1)
                        m02 = ttnn.maximum(z01, z23, memory_config=ttnn.L1_MEMORY_CONFIG)
                        ttnn.deallocate(z01)
                        ttnn.deallocate(z23)
                        p0, p1 = ttnn.split(m02, pad_c, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
                        ttnn.deallocate(m02)
                        ms = ttnn.maximum(p0, p1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.deallocate(p0)
                        ttnn.deallocate(p1)
                        if t0_e > 0 or t1_e < sh_e:
                            mc_ = ttnn.slice(ms, [0, 0, t0_e * hw0, 0], [1, 1, t1_e * hw0, pad_c], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                            ttnn.deallocate(ms)
                            e1_parts.append(mc_)
                        else:
                            e1_parts.append(ms)
                    cur = ttnn.concat(e1_parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for p_ in e1_parts:
                        ttnn.deallocate(p_)
            else:
                z, _, _ = self.enc1_poly_fused(_get_x0_4d(), self.device, self.lofi_compute_config, b, hh0, hw0)
                z01, z23 = ttnn.split(z, 2 * pad_c, dim=3)
                ttnn.deallocate(z)
                m02 = ttnn.maximum(z01, z23)
                ttnn.deallocate(z01)
                ttnn.deallocate(z23)
                p0, p1 = ttnn.split(m02, pad_c, dim=3)
                ttnn.deallocate(m02)
                cur = ttnn.maximum(p0, p1)
                ttnn.deallocate(p0)
                ttnn.deallocate(p1)
            ch, cw = hh0, hw0
            skips.append(cur)
            start_lvl = 1
        else:
            cur = x0_4d
            ch, cw = h0, w0
            start_lvl = 0
        for lvl in range(start_lvl, self.n_levels):
            op = self.enc_convs[lvl]
            if (
                lvl == 1
                and b == 1
                and cw % 32 == 0
                and ch % 4 == 0
                and ch >= 132
                and ch * cw > 80_000
                and getattr(cur, "layout", None) == ttnn.TILE_LAYOUT
                and _DRAM_STRIP_TO_SHARDED_KDIR.is_dir()
                and _ENC2_MAXPOOL2X2_CROP_KDIR.is_dir()
            ):
                enc2_l1 = self._get_enc2_l1_op()
                max_sh_e2 = 188
                e2_strips: list[tuple[int, int, int, int, int]] = []
                y0_e2 = 0
                while y0_e2 < ch:
                    if y0_e2 == 0:
                        yi0, yi1 = 0, min(ch, max_sh_e2)
                        y1_e2 = ch if yi1 == ch else ((yi1 - 2) & ~3)
                    else:
                        yi0 = max(0, (y0_e2 - 2) & ~3)
                        yi1 = yi0 + max_sh_e2
                        if yi1 >= ch:
                            yi1 = ch
                            yi0 = max(0, (ch - max_sh_e2) & ~3)
                            y1_e2 = ch
                        else:
                            y1_e2 = (yi1 - 2) & ~3
                    e2_strips.append((yi0, yi1, y0_e2 - yi0, y1_e2 - yi0, y0_e2))
                    y0_e2 = y1_e2
                out_e2 = ttnn.empty(
                    (1, 1, (ch // 2) * (cw // 2), op.out_channels),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for yi0, yi1, t0_e2, t1_e2, out_y0_e2 in e2_strips:
                    sh_e2 = yi1 - yi0
                    xs_e2 = _dram_tile_strip_to_sharded_op(cur, self.device, cw, yi0, yi1)
                    ys_e2, _, _ = enc2_l1(xs_e2, self.device, self.compute_config, 1, sh_e2, cw)
                    _enc2_maxpool2x2_crop_op(ys_e2, out_e2, self.device, cw, t0_e2, t1_e2, out_y0_e2)
                    ttnn.deallocate(ys_e2)
                cur, ch, cw = out_e2, ch // 2, cw // 2
            else:
                cur, ch, cw = op(cur, self.device, self.compute_config, b, ch, cw)
                cur, ch, cw = self._pool2x(cur, b, ch, cw, op.out_channels)
            if lvl < self.n_levels - 1:
                skips.append(cur if getattr(cur, "layout", None) == ttnn.TILE_LAYOUT else ttnn.reshape(cur, (b, ch, cw, op.out_channels)))

        # Bottleneck conv (enc6 / enc4) -> ROW_MAJOR + fused LeakyReLU
        bot_op = self.enc_convs[self.n_levels]
        h_cur, hh, hw = bot_op(cur, self.device, self.compute_config, b, ch, cw)
        hc = bot_op.out_channels

        # Decoder blocks (dec5..dec2 or dec3..dec2): split c0 eliminates ROW_MAJOR concat
        for blk_idx, (c0_up, c0_sk, c1) in enumerate(self.dec_blocks):
            skip_4d = skips[self.n_levels - 1 - blk_idx]
            is_dec2_blk = blk_idx == len(self.dec_blocks) - 1
            cc_blk = self.lofi_compute_config if is_dec2_blk else self.compute_config
            if h_cur.is_sharded():
                h_d = ttnn.sharded_to_interleaved(h_cur, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(h_cur)
                h_cur = h_d
            if (
                is_dec2_blk
                and b == 1
                and hw % 16 == 0
                and (hh * 2) >= 132
                and (hh * 2) * (hw * 2) > 80_000
                and getattr(h_cur, "layout", None) == ttnn.TILE_LAYOUT
                and getattr(h_cur, "dtype", None) == ttnn.bfloat16
                and getattr(skip_4d, "layout", None) == ttnn.TILE_LAYOUT
                and c1.output_dtype == "bfloat8_b"
                and _UPSAMPLE2X_STRIP_TO_SHARDED_KDIR.is_dir()
                and _DRAM_STRIP_TO_SHARDED_KDIR.is_dir()
                and _CROP_SHARDED_TO_DRAM_KDIR.is_dir()
            ):
                uh, uw = hh * 2, hw * 2
                c0_up_l1, c0_sk_l1, c1_l1 = self._get_dec2_l1_ops()
                max_sh_d2 = 188
                d2_strips: list[tuple[int, int, int, int, int]] = []
                y0_d2 = 0
                while y0_d2 < uh:
                    if y0_d2 == 0:
                        yi0, yi1 = 0, min(uh, max_sh_d2)
                        y1_d2 = uh if yi1 == uh else ((yi1 - 2) & ~1)
                    else:
                        yi0 = max(0, (y0_d2 - 2) & ~1)
                        yi1 = yi0 + max_sh_d2
                        if yi1 >= uh:
                            yi1 = uh
                            yi0 = max(0, (uh - max_sh_d2) & ~1)
                            y1_d2 = uh
                        else:
                            y1_d2 = (yi1 - 2) & ~1
                    d2_strips.append((yi0, yi1, y0_d2 - yi0, y1_d2 - yi0, y0_d2))
                    y0_d2 = y1_d2
                out_d2 = ttnn.empty(
                    (1, 1, uh * uw, c1.out_channels),
                    dtype=ttnn.bfloat8_b,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for yi0, yi1, t0_d2, t1_d2, out_y0_d2 in d2_strips:
                    sh_d2 = yi1 - yi0
                    up_s = _upsample2x_strip_to_sharded_op(h_cur, self.device, hh, hw, hc, yi0, yi1)
                    y_up, _, _ = c0_up_l1(up_s, self.device, cc_blk, 1, sh_d2, uw)
                    sk_s = _dram_tile_strip_to_sharded_op(skip_4d, self.device, uw, yi0, yi1)
                    y_sk, _, _ = c0_sk_l1(sk_s, self.device, cc_blk, 1, sh_d2, uw)
                    h_s = ttnn.add(y_up, y_sk, activations=[lrelu], memory_config=y_up.memory_config())
                    ttnn.deallocate(y_up)
                    ttnn.deallocate(y_sk)
                    out_s, _, _ = c1_l1(h_s, self.device, cc_blk, 1, sh_d2, uw)
                    _crop_sharded_to_dram_tile_op(out_s, out_d2, self.device, uw, t0_d2, t1_d2, out_y0_d2)
                    ttnn.deallocate(out_s)
                ttnn.deallocate(h_cur)
                h_cur, hh, hw, hc = out_d2, uh, uw, c1.out_channels
                continue
            if (
                b == 1
                and hw % 16 == 0
                and (hh * hw) % 32 == 0
                and getattr(h_cur, "layout", None) == ttnn.TILE_LAYOUT
                and getattr(h_cur, "dtype", None) == ttnn.bfloat16
                and _UPSAMPLE2X_TILE_KDIR.is_dir()
            ):
                up = _upsample2x_tile_op(h_cur, self.device, hh, hw, hc)
                ttnn.deallocate(h_cur)
                uh, uw = hh * 2, hw * 2
            elif (
                b == 1
                and getattr(h_cur, "layout", None) == ttnn.TILE_LAYOUT
                and getattr(h_cur, "dtype", None) == ttnn.bfloat16
                and _UPSAMPLE2X_ANYW_KDIR.is_dir()
            ):
                up = _upsample2x_anyw_op(h_cur, self.device, hh, hw, hc)
                ttnn.deallocate(h_cur)
                uh, uw = hh * 2, hw * 2
            else:
                if getattr(h_cur, "layout", None) != ttnn.ROW_MAJOR_LAYOUT:
                    h_cur = ttnn.to_layout(h_cur, ttnn.ROW_MAJOR_LAYOUT)
                h_4d = ttnn.reshape(h_cur, (b, hh, hw, hc))
                up = ttnn.upsample(h_4d, scale_factor=2, mode="nearest")
                uh, uw = hh * 2, hw * 2
            y_up, oh, ow = c0_up(up, self.device, cc_blk, b, uh, uw)
            y_sk, _, _ = c0_sk(skip_4d, self.device, cc_blk, b, uh, uw)
            if y_up.is_sharded() and y_sk.is_sharded() and y_up.memory_config() == y_sk.memory_config():
                h_cur = ttnn.add(y_up, y_sk, activations=[lrelu], memory_config=y_up.memory_config())
            else:
                if y_up.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                    y_up_dram = ttnn.to_memory_config(y_up, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(y_up)
                    y_up = y_up_dram
                if y_sk.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
                    y_sk_dram = ttnn.to_memory_config(y_sk, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(y_sk)
                    y_sk = y_sk_dram
                h_cur = ttnn.add(y_up, y_sk, activations=[lrelu])
            ttnn.deallocate(y_up)
            ttnn.deallocate(y_sk)
            h_cur, hh, hw = c1(h_cur, self.device, cc_blk, b, oh, ow)
            hc = c1.out_channels

        # Top decoder dec1
        uh, uw = hh * 2, hw * 2
        if self._full_poly:
            # Entire 3-layer 5x5 dec1 runs algebraically in 2x2 polyphase at half resolution (hh x hw);
            # host packs x0 -> (b, hh, hw, 4) and unpacks y_poly (1, 1, b*hh*hw, 4) -> (b, uh, uw).
            n_px_d1 = b * hh * hw
            if self._dec1_fused_cat and b == 1 and hw % 32 == 0 and hh >= 128 and n_px_d1 > 80_000:
                use_cat_kernel = (
                    h_cur.dtype == ttnn.bfloat8_b
                    and int(h_cur.shape[3]) % 32 == 0
                    and _DEC1_CAT_X0_KDIR.is_dir()
                )
                if use_cat_kernel:
                    x0_wide = x0_wide_view if x0_wide_view is not None else ttnn.reshape(x0_4d, (1, 1, hh, hw * 4))
                    cat_in = None
                    cat_c = 0
                else:
                    x0_flat = ttnn.reshape(_get_x0_4d(), (1, 1, n_px_d1, 4))
                    x0_t = ttnn.to_layout(x0_flat, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    x0_32 = ttnn.matmul(
                        x0_t, self._x0_pad_mat,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        dtype=h_cur.dtype,
                    )
                    ttnn.deallocate(x0_t)
                    cat_in = ttnn.concat([h_cur, x0_32], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(h_cur)
                    ttnn.deallocate(x0_32)
                    cat_c = int(cat_in.shape[3])
                d0a_l1, d0b_l1, d1a_l1, d1b_l1, d2_l1 = self._get_dec1_l1_ops()
                # Uniform 84-row L1 strips (halo=3 rows for 3x 3x3 convs in dec1).
                max_sh = max(32, min(98, (74_000 // hw)))
                strips: list[tuple[int, int, int, int, int]] = []
                y0 = 0
                while y0 < hh:
                    if y0 == 0:
                        yi0 = 0
                        yi1 = min(hh, max_sh)
                        y1 = hh if yi1 == hh else (yi1 - 3)
                    else:
                        yi0 = max(0, y0 - 3)
                        yi1 = yi0 + max_sh
                        if yi1 >= hh:
                            yi1 = hh
                            yi0 = max(0, hh - max_sh)
                            y1 = hh
                        else:
                            y1 = yi1 - 3
                    strips.append((yi0, yi1, y0 - yi0, y1 - yi0, y0))
                    y0 = y1
                use_out_kernel = _DEC1_OUT_KDIR.is_dir()
                out_rm_direct = (
                    out_dst
                    if (use_out_kernel and out_dst is not None)
                    else (
                        ttnn.empty(
                            (1, 1, 4, n_px_d1),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=self.device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        if use_out_kernel
                        else None
                    )
                )
                out_parts: list[Any] = []
                for yi0, yi1, t0, t1, out_y0 in strips:
                    sh_s = yi1 - yi0
                    if use_cat_kernel:
                        cat_s = _dec1_cat_x0_op(h_cur, x0_wide, self.device, hh, hw, yi0, yi1)
                    else:
                        cat_s = ttnn.slice(cat_in, [0, 0, yi0 * hw, 0], [1, 1, yi1 * hw, cat_c], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ha, _, _ = d0a_l1(cat_s, self.device, self.lofi_compute_config, 1, sh_s, hw)
                    y1a, _, _ = d1a_l1(ha, self.device, self.compute_config, 1, sh_s, hw)
                    hb, _, _ = d0b_l1(cat_s, self.device, self.lofi_compute_config, 1, sh_s, hw)
                    y1b, _, _ = d1b_l1(hb, self.device, self.compute_config, 1, sh_s, hw)
                    h_d1 = ttnn.add(y1a, y1b, activations=[lrelu], memory_config=y1a.memory_config())
                    ttnn.deallocate(y1a)
                    ttnn.deallocate(y1b)
                    out_s, _, _ = d2_l1(h_d1, self.device, self.fp32_compute_config, 1, sh_s, hw)
                    if out_rm_direct is not None:
                        _dec1_crop_untilize_chfirst_op(out_s, out_rm_direct, self.device, hh, hw, t0, t1, out_y0)
                        ttnn.deallocate(out_s)
                    else:
                        out_sd = ttnn.sharded_to_interleaved(out_s, ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.deallocate(out_s)
                        if t0 > 0 or t1 < sh_s:
                            out_c = ttnn.slice(out_sd, [0, 0, t0 * hw, 0], [1, 1, t1 * hw, 4], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                            ttnn.deallocate(out_sd)
                            out_parts.append(out_c)
                        else:
                            out_parts.append(out_sd)
                if use_cat_kernel:
                    ttnn.deallocate(h_cur)
                else:
                    ttnn.deallocate(cat_in)
                if out_rm_direct is not None:
                    return out_rm_direct, uh, uw
                out_t = ttnn.concat(out_parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for p_ in out_parts:
                    ttnn.deallocate(p_)
                out_tr = ttnn.transpose(out_t, -2, -1)
                ttnn.deallocate(out_t)
                out_rm = ttnn.to_layout(out_tr, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(out_tr)
                return out_rm, uh, uw
            if self._dec1_fused_cat:
                x0_flat = ttnn.reshape(_get_x0_4d(), (1, 1, n_px_d1, 4))
                x0_t = ttnn.to_layout(x0_flat, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                x0_32 = ttnn.matmul(
                    x0_t, self._x0_pad_mat,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=h_cur.dtype,
                )
                ttnn.deallocate(x0_t)
                cat_in = ttnn.concat([h_cur, x0_32], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(h_cur)
                ttnn.deallocate(x0_32)
                h_a, _, _ = self.dec1_0_a(cat_in, self.device, self.compute_config, b, hh, hw)
                h_b, _, _ = self.dec1_0_b(cat_in, self.device, self.compute_config, b, hh, hw)
                ttnn.deallocate(cat_in)
            else:
                if getattr(h_cur, "layout", None) != ttnn.ROW_MAJOR_LAYOUT:
                    h_cur = ttnn.to_layout(h_cur, ttnn.ROW_MAJOR_LAYOUT)
                h_4d = ttnn.reshape(h_cur, (b, hh, hw, hc))
                y_up, _, _ = self.dec1_0_up(h_4d, self.device, self.compute_config, b, hh, hw)
                y_x0, _, _ = self.dec1_0_x0(_get_x0_4d(), self.device, self.compute_config, b, hh, hw)
                h0_256 = ttnn.add(y_up, y_x0, activations=[lrelu])
                ttnn.deallocate(y_up)
                ttnn.deallocate(y_x0)
                half_c = self._dec1_0_poly_c // 2
                h_a = ttnn.slice(h0_256, [0, 0, 0, 0], [1, 1, n_px_d1, half_c])
                h_b = ttnn.slice(h0_256, [0, 0, 0, half_c], [1, 1, n_px_d1, 2 * half_c])
                ttnn.deallocate(h0_256)
            y1_a, _, _ = self.dec1_1_a(h_a, self.device, self.compute_config, b, hh, hw)
            ttnn.deallocate(h_a)
            y1_b, _, _ = self.dec1_1_b(h_b, self.device, self.compute_config, b, hh, hw)
            ttnn.deallocate(h_b)
            h_cur = ttnn.add(y1_a, y1_b, activations=[lrelu])
            ttnn.deallocate(y1_a)
            ttnn.deallocate(y1_b)
            out_t, _, _ = self.dec1_2(h_cur, self.device, self.fp32_compute_config, b, hh, hw)
            ttnn.deallocate(h_cur)
            if b == 1:
                out_tr = ttnn.transpose(out_t, -2, -1)
                ttnn.deallocate(out_t)
                out_rm = ttnn.to_layout(out_tr, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(out_tr)
            else:
                out_rm = ttnn.to_layout(out_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(out_t)
            oh, ow = uh, uw
        else:
            if getattr(h_cur, "layout", None) != ttnn.ROW_MAJOR_LAYOUT:
                h_cur = ttnn.to_layout(h_cur, ttnn.ROW_MAJOR_LAYOUT)
            h_4d = ttnn.reshape(h_cur, (b, hh, hw, hc))
            up = ttnn.upsample(h_4d, scale_factor=2, mode="nearest")
            y_up, oh, ow = self.dec1_0_up(up, self.device, self.compute_config, b, uh, uw)
            y_x0, _, _ = self.dec1_0_x0(x0_4d, self.device, self.compute_config, b, uh, uw)
            h_cur = ttnn.add(y_up, y_x0, activations=[lrelu])
            ttnn.deallocate(y_up)
            ttnn.deallocate(y_x0)
            h_cur, hh, hw = self.dec1_1(h_cur, self.device, self.compute_config, b, oh, ow)
            out_rm, oh, ow = self.dec1_2(h_cur, self.device, self.compute_config, b, hh, hw)
        return out_rm, oh, ow

    def _input_shape(self, b: int, h0: int, w0: int) -> tuple[int, int, int, int]:
        return (b, h0 // 2, w0 // 2, 4) if self._full_poly else (b, h0, w0, 1)

    def _prep_input_tensor(self, arr: np.ndarray, b: int, h0: int, w0: int, wide: tuple[int, int] | None) -> torch.Tensor:
        if self._full_poly:
            t_host = _pack_s2d_2x2_bf16_np(arr, b, h0, w0)
        else:
            t_host = float32_to_bf16_torch(arr)
        return t_host.reshape(wide) if wide is not None else t_host.reshape(self._input_shape(b, h0, w0))

    def _unpack_output_tensor(self, out_bf16: torch.Tensor, b: int, oh: int, ow: int) -> np.ndarray:
        if self._full_poly:
            if b == 1:
                return _unpack_p2s_2x2_chfirst_f32(out_bf16, b, oh, ow)
            return _unpack_p2s_2x2_f32(out_bf16, b, oh, ow)
        return bf16_torch_to_float32(out_bf16).reshape(b, oh, ow)

    def _ensure_trace(self, t_in: torch.Tensor, b: int, h0: int, w0: int, wide: tuple[int, int] | None) -> tuple[Any, np.ndarray | None]:
        import ttnn

        key = (b, h0, w0)
        entry = self._traces.get(key)
        if entry is not None:
            return entry, None
        if self._traces:
            self.release_traces()

        in_shape = self._input_shape(b, h0, w0)
        keep_wide = (
            self._full_poly
            and b == 1
            and wide is not None
            and wide == (h0 // 2, (w0 // 2) * 4)
        )
        xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        x_dev = ttnn.allocate_tensor_on_device(xh.spec, self.device)
        ttnn.copy_host_to_device_tensor(xh, x_dev)
        x0_4d = x_dev if keep_wide else (ttnn.reshape(x_dev, in_shape) if wide is not None else x_dev)
        out_rm, oh, ow = self._run_graph(x0_4d, b, h0, w0)
        out_shape = (b, oh // 2, ow // 2, 4) if self._full_poly else (b, oh, ow, 1)
        out_wide = None if (self._full_poly and b == 1) else wide_row_major_shape(out_shape)
        out_w = ttnn.reshape(out_rm, out_wide) if out_wide is not None else out_rm
        ttnn.synchronize_device(self.device)
        res = self._unpack_output_tensor(ttnn.to_torch(out_w), b, oh, ow)
        try:
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            x0_4d_t = x_dev if keep_wide else (ttnn.reshape(x_dev, in_shape) if wide is not None else x_dev)
            out_rm_t, oh_t, ow_t = self._run_graph(x0_4d_t, b, h0, w0)
            out_w_t = ttnn.reshape(out_rm_t, out_wide) if out_wide is not None else out_rm_t
            ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            entry = (tid, x_dev, out_w_t, out_wide, oh_t, ow_t)
            self._traces[key] = entry
        except RuntimeError:
            self._trace_enabled = False
            entry = None
        return entry, res

    def _ensure_2cq_traces(
        self, t_in: torch.Tensor, b: int, h0: int, w0: int, wide: tuple[int, int] | None
    ) -> tuple[tuple[Any, ...] | None, np.ndarray | None]:
        import ttnn

        key = (b, h0, w0)
        entry = self._traces_2cq.get(key)
        if entry is not None:
            return entry, None
        if self._traces or self._traces_2cq:
            self.release_traces()

        in_shape = self._input_shape(b, h0, w0)
        keep_wide = (
            self._full_poly
            and b == 1
            and wide is not None
            and wide == (h0 // 2, (w0 // 2) * 4)
        )
        xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        x_dev0 = ttnn.allocate_tensor_on_device(xh.spec, self.device)
        x_dev1 = ttnn.allocate_tensor_on_device(xh.spec, self.device)
        ttnn.copy_host_to_device_tensor(xh, x_dev0)
        x0_4d = x_dev0 if keep_wide else (ttnn.reshape(x_dev0, in_shape) if wide is not None else x_dev0)
        out_rm, oh, ow = self._run_graph(x0_4d, b, h0, w0)
        out_shape = (b, oh // 2, ow // 2, 4) if self._full_poly else (b, oh, ow, 1)
        out_wide = None if (self._full_poly and b == 1) else wide_row_major_shape(out_shape)
        out_w = ttnn.reshape(out_rm, out_wide) if out_wide is not None else out_rm
        ttnn.synchronize_device(self.device)
        res = self._unpack_output_tensor(ttnn.to_torch(out_w), b, oh, ow)
        out_spec = out_rm.spec
        ttnn.deallocate(out_rm)

        # Pre-allocate both 2-CQ output buffers BEFORE capturing either trace so tid0
        # temporaries can never alias out_dev1 in DRAM during concurrent CQ0/CQ1 execution.
        out_dev0 = ttnn.allocate_tensor_on_device(out_spec, self.device)
        out_dev1 = ttnn.allocate_tensor_on_device(out_spec, self.device)

        # Warm up slot 1 so any program-cache entries for its buffer addresses are compiled before capture.
        ttnn.copy_host_to_device_tensor(xh, x_dev1)
        x1_4d = x_dev1 if keep_wide else (ttnn.reshape(x_dev1, in_shape) if wide is not None else x_dev1)
        out_rm1, _, _ = self._run_graph(x1_4d, b, h0, w0, out_dst=out_dev1)
        ttnn.synchronize_device(self.device)
        if out_rm1 is not out_dev1:
            ttnn.deallocate(out_rm1)

        try:
            tid0 = ttnn.begin_trace_capture(self.device, cq_id=0)
            x0_t = x_dev0 if keep_wide else (ttnn.reshape(x_dev0, in_shape) if wide is not None else x_dev0)
            out_rm0_t, oh_t, ow_t = self._run_graph(x0_t, b, h0, w0, out_dst=out_dev0)
            if out_rm0_t is not out_dev0:
                ttnn.copy(out_rm0_t, out_dev0)
                ttnn.deallocate(out_rm0_t)
            out_w0_t = ttnn.reshape(out_dev0, out_wide) if out_wide is not None else out_dev0
            ttnn.end_trace_capture(self.device, tid0, cq_id=0)

            tid1 = ttnn.begin_trace_capture(self.device, cq_id=0)
            x1_t = x_dev1 if keep_wide else (ttnn.reshape(x_dev1, in_shape) if wide is not None else x_dev1)
            out_rm1_t, _, _ = self._run_graph(x1_t, b, h0, w0, out_dst=out_dev1)
            if out_rm1_t is not out_dev1:
                ttnn.copy(out_rm1_t, out_dev1)
                ttnn.deallocate(out_rm1_t)
            out_w1_t = ttnn.reshape(out_dev1, out_wide) if out_wide is not None else out_dev1
            ttnn.end_trace_capture(self.device, tid1, cq_id=0)
            ttnn.synchronize_device(self.device)
            entry = (tid0, tid1, x_dev0, x_dev1, out_w0_t, out_w1_t, oh_t, ow_t)
            self._traces_2cq[key] = entry
        except RuntimeError:
            for t_ in (out_dev0, out_dev1):
                try:
                    ttnn.deallocate(t_)
                except Exception:
                    pass
            entry = None
        return entry, res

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

        in_shape = self._input_shape(b, h0, w0)
        wide = wide_row_major_shape(in_shape)
        t_in = self._prep_input_tensor(arr, b, h0, w0, wide)

        if self._trace_enabled:
            entry, first_res = self._ensure_trace(t_in, b, h0, w0, wide)
            if first_res is not None:
                return first_res[0] if squeeze else first_res
            if entry is not None:
                tid, x_dev, out_w, _, oh, ow = entry
                xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                ttnn.copy_host_to_device_tensor(xh, x_dev)
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                res = self._unpack_output_tensor(ttnn.to_torch(out_w), b, oh, ow)
                return res[0] if squeeze else res

        x0_4d = to_device_row_major_wide(
            t_in,
            self.device,
            target_shape=in_shape,
        )
        out_rm, oh, ow = self._run_graph(x0_4d, b, h0, w0)
        if self._full_poly and b == 1:
            res = self._unpack_output_tensor(ttnn.to_torch(out_rm), b, oh, ow)
        else:
            out_shape = (b, oh // 2, ow // 2, 4) if self._full_poly else (b, oh, ow)
            res = self._unpack_output_tensor(from_device_row_major_wide(out_rm, target_shape=out_shape), b, oh, ow)
        return res[0] if squeeze else res

    def denoise_tiles_pipelined(
        self,
        src_img: np.ndarray,
        coords: list[tuple[int, int]],
        tile: int,
        step: int,
        padding: int,
        out_arr: np.ndarray,
        *,
        mean: float = 0.0,
        std: float = 1.0,
        iy_map: np.ndarray | None = None,
        ix_map: np.ndarray | None = None,
    ) -> None:
        """Execute all tiles with host reflect/norm/prep + unpack/denorm overlapped against trace replay."""
        import ttnn

        if not coords:
            return
        inv_std = np.float32(1.0 / std)
        mean_f = np.float32(mean)
        std_f = np.float32(std)
        do_affine = (mean != 0.0) or (std != 1.0)
        src_h, src_w = src_img.shape
        out_h, out_w = out_arr.shape

        def _norm_patch(y0: int, x0: int) -> np.ndarray:
            if iy_map is None or ix_map is None:
                patch = src_img[y0 : y0 + tile, x0 : x0 + tile]
            else:
                sy0, sy1 = y0 - padding, y0 - padding + tile
                sx0, sx1 = x0 - padding, x0 - padding + tile
                if sy0 >= 0 and sy1 <= src_h and sx0 >= 0 and sx1 <= src_w:
                    patch = src_img[sy0:sy1, sx0:sx1]
                elif sx0 >= 0 and sx1 <= src_w:
                    patch = src_img[iy_map[y0 : y0 + tile], sx0:sx1]
                elif sy0 >= 0 and sy1 <= src_h:
                    patch = np.take(src_img[sy0:sy1], ix_map[x0 : x0 + tile], axis=1)
                else:
                    patch = np.take(src_img[iy_map[y0 : y0 + tile]], ix_map[x0 : x0 + tile], axis=1)
            if patch.dtype != np.float32:
                patch = patch.astype(np.float32)
            if do_affine:
                return (patch - mean_f) * inv_std
            return patch

        def _write_tile(y0: int, x0: int, pred: np.ndarray) -> None:
            bh = min(step, out_h - y0)
            bw = min(step, out_w - x0)
            crop = pred[padding : padding + bh, padding : padding + bw]
            if do_affine:
                out_arr[y0 : y0 + bh, x0 : x0 + bw] = crop * std_f + mean_f
            else:
                out_arr[y0 : y0 + bh, x0 : x0 + bw] = crop

        if not self._trace_enabled:
            for y0, x0 in coords:
                pred = self.denoise_patch(_norm_patch(y0, x0))
                _write_tile(y0, x0, pred)
            return

        wide = wide_row_major_shape(self._input_shape(1, tile, tile))
        src_is_f16 = (src_img.dtype == np.float16 and src_img.flags["C_CONTIGUOUS"])
        src_contig = src_img if src_is_f16 else np.ascontiguousarray(src_img, dtype=np.float32)
        iy_c = np.ascontiguousarray(iy_map, dtype=np.int64) if iy_map is not None else None
        ix_c = np.ascontiguousarray(ix_map, dtype=np.int64) if ix_map is not None else None
        out_contig = out_arr if out_arr.flags["C_CONTIGUOUS"] else None
        prep_cache = getattr(self, "_prep_buf_cache", None)
        if prep_cache is None:
            prep_cache = {}
            self._prep_buf_cache = prep_cache
        _prep_bufs: list[np.ndarray] | None = None
        if self._full_poly:
            _prep_bufs = prep_cache.get(tile)
            if _prep_bufs is None or not isinstance(_prep_bufs, list):
                _prep_bufs = [
                    np.empty((1, tile // 2, tile // 2, 4), dtype=np.uint16),
                    np.empty((1, tile // 2, tile // 2, 4), dtype=np.uint16),
                ]
                prep_cache[tile] = _prep_bufs

        def _prep_host(y0: int, x0: int, slot: int = 0) -> Any:
            if _prep_bufs is not None:
                buf = _prep_bufs[slot & 1]
                _prep_fn = denoise_prep_tile_s2d_bf16_from_f16_fast if src_is_f16 else denoise_prep_tile_s2d_bf16_fast
                if _prep_fn(
                    src_contig, iy_c, ix_c, y0, x0, padding, tile,
                    float(mean_f), float(inv_std), do_affine, buf,
                ):
                    t_bf16 = torch.from_numpy(buf).view(torch.bfloat16)
                    t_in = t_bf16.reshape(wide) if wide is not None else t_bf16
                    return ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            t_in = self._prep_input_tensor(_norm_patch(y0, x0), 1, tile, tile, wide)
            return ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        def _unpack_and_write(y0: int, x0: int, out_bf16: torch.Tensor, oh: int, ow: int) -> None:
            if self._full_poly and out_contig is not None:
                bh = min(step, out_h - y0)
                bw = min(step, out_w - x0)
                u16_np = out_bf16.view(torch.uint16).numpy()
                in_u16 = u16_np if u16_np.flags["C_CONTIGUOUS"] else np.ascontiguousarray(u16_np)
                if denoise_unpack_p2s_chfirst_write_f32_fast(
                    in_u16, oh // 2, ow // 2, padding, bh, bw,
                    out_contig, y0, x0, float(std_f), float(mean_f), do_affine,
                ):
                    return
            pred = self._unpack_output_tensor(out_bf16, 1, oh, ow)[0]
            _write_tile(y0, x0, pred)

        # 2-CQ ping-pong path: overlap tile i+1 H2D (CQ1) + tile i-1 D2H/unpack (CQ1) with tile i trace (CQ0).
        if has_multi_cq(self.device) and len(coords) >= 2:
            start_idx = 0
            entry2 = self._traces_2cq.get((1, tile, tile))
            if entry2 is None:
                y0, x0 = coords[0]
                t_in0 = self._prep_input_tensor(_norm_patch(y0, x0), 1, tile, tile, wide)
                entry2, res0 = self._ensure_2cq_traces(t_in0, 1, tile, tile, wide)
                if res0 is not None:
                    _write_tile(y0, x0, res0[0])
                    start_idx = 1
            if entry2 is not None:
                rem = coords[start_idx:]
                if not rem:
                    return
                tid0, tid1, x_dev0, x_dev1, out_dev0, out_dev1, oh, ow = entry2
                tids = (tid0, tid1)
                x_devs = (x_dev0, x_dev1)
                out_devs = (out_dev0, out_dev1)
                out_shape_t = tuple(out_dev0.shape)
                out_cache = getattr(self, "_out_host_cache", None)
                if out_cache is None:
                    out_cache = {}
                    self._out_host_cache = out_cache
                ho_key = (out_shape_t, "2cq")
                host_outs_2 = out_cache.get(ho_key)
                if host_outs_2 is None:
                    host_outs_2 = [
                        ttnn.from_torch(
                            torch.empty(out_shape_t, dtype=torch.bfloat16),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                        ),
                        ttnn.from_torch(
                            torch.empty(out_shape_t, dtype=torch.bfloat16),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                        ),
                    ]
                    out_cache[ho_key] = host_outs_2

                ev_comp: list[Any] = [None, None]
                ev_d2h: list[Any] = [None, None]
                pending_xy: list[tuple[int, int] | None] = [None, None]
                kept_xh: list[Any] = [None, None]

                y0, x0 = rem[0]
                kept_xh[0] = _prep_host(y0, x0, 0)
                ttnn.copy_host_to_device_tensor(kept_xh[0], x_devs[0], cq_id=1)
                ev_h2d = ttnn.record_event(self.device, 1)
                ttnn.wait_for_event(0, ev_h2d)
                ttnn.execute_trace(self.device, tids[0], cq_id=0, blocking=False)
                ev_comp[0] = ttnn.record_event(self.device, 0)
                pending_xy[0] = (y0, x0)

                for i in range(1, len(rem)):
                    s = i & 1
                    ps = s ^ 1
                    if ev_d2h[s] is not None:
                        ttnn.event_synchronize(ev_d2h[s])
                        py, px = pending_xy[s]  # type: ignore[misc]
                        _unpack_and_write(py, px, ttnn.to_torch(host_outs_2[s]), oh, ow)
                        ev_d2h[s] = None

                    yi, xi = rem[i]
                    kept_xh[s] = _prep_host(yi, xi, s)
                    ttnn.copy_host_to_device_tensor(kept_xh[s], x_devs[s], cq_id=1)
                    ev_h2d = ttnn.record_event(self.device, 1)
                    ttnn.wait_for_event(0, ev_h2d)
                    ttnn.execute_trace(self.device, tids[s], cq_id=0, blocking=False)
                    ev_comp[s] = ttnn.record_event(self.device, 0)

                    # Enqueue D2H for tile i-1 on CQ1 AFTER H2D(i) so it overlaps with trace(i) on CQ0.
                    ttnn.wait_for_event(1, ev_comp[ps])
                    ttnn.copy_device_to_host_tensor(out_devs[ps], host_outs_2[ps], cq_id=1, blocking=False)
                    ev_d2h[ps] = ttnn.record_event(self.device, 1)
                    pending_xy[s] = (yi, xi)

                # Drain final 1-2 in-flight tiles.
                last_s = (len(rem) - 1) & 1
                prev_s = last_s ^ 1
                if ev_d2h[prev_s] is not None:
                    ttnn.event_synchronize(ev_d2h[prev_s])
                    py, px = pending_xy[prev_s]  # type: ignore[misc]
                    _unpack_and_write(py, px, ttnn.to_torch(host_outs_2[prev_s]), oh, ow)
                ttnn.wait_for_event(1, ev_comp[last_s])
                ttnn.copy_device_to_host_tensor(out_devs[last_s], host_outs_2[last_s], cq_id=1, blocking=False)
                ev_last = ttnn.record_event(self.device, 1)
                ttnn.event_synchronize(ev_last)
                py, px = pending_xy[last_s]  # type: ignore[misc]
                _unpack_and_write(py, px, ttnn.to_torch(host_outs_2[last_s]), oh, ow)
                return

        start_idx = 0
        entry = self._traces.get((1, tile, tile))
        if entry is None:
            y0, x0 = coords[0]
            t_in0 = self._prep_input_tensor(_norm_patch(y0, x0), 1, tile, tile, wide)
            entry, res0 = self._ensure_trace(t_in0, 1, tile, tile, wide)
            if res0 is not None:
                _write_tile(y0, x0, res0[0])
                start_idx = 1
            if entry is None:
                for y0, x0 in coords[start_idx:]:
                    pred = self.denoise_patch(_norm_patch(y0, x0))
                    _write_tile(y0, x0, pred)
                return

        if start_idx >= len(coords):
            return

        tid, x_dev, out_dev, _, oh, ow = entry
        n_rem = len(coords) - start_idx
        out_shape_t = tuple(out_dev.shape)
        out_buf_key = (out_shape_t, n_rem)
        out_cache = getattr(self, "_out_host_cache", None)
        if out_cache is None:
            out_cache = {}
            self._out_host_cache = out_cache
        host_outs = out_cache.get(out_buf_key)
        if host_outs is None:
            host_outs = [
                ttnn.from_torch(
                    torch.empty(out_shape_t, dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                for _ in range(n_rem)
            ]
            out_cache[out_buf_key] = host_outs

        # Enqueue all remaining tiles back-to-back with non-blocking D2H and per-tile
        # completion events so host unpack of tile i overlaps with device compute of tiles i+1..N.
        _kept_xhs: list[Any] = []
        events: list[Any] = []
        for slot_i, idx in enumerate(range(start_idx, len(coords))):
            y0, x0 = coords[idx]
            xh = _prep_host(y0, x0)
            _kept_xhs.append(xh)
            ttnn.copy_host_to_device_tensor(xh, x_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.copy_device_to_host_tensor(out_dev, host_outs[slot_i], blocking=False)
            events.append(ttnn.record_event(self.device, 0))

        for slot_i, idx in enumerate(range(start_idx, len(coords))):
            ttnn.event_synchronize(events[slot_i])
            _kept_xhs[slot_i] = None
            y0, x0 = coords[idx]
            _unpack_and_write(y0, x0, ttnn.to_torch(host_outs[slot_i]), oh, ow)
        _kept_xhs.clear()


def denoise_micrograph(
    image: np.ndarray,
    engine: TTNNTopazDenoiser | nn.Module,
    *,
    patch_size: int = 1280,
    padding: int = 96,
) -> np.ndarray:
    """Denoise an arbitrary-sized 2D micrograph via reflect-padded tiled overlap-add.

    Handles arbitrary sizes (e.g. 3838x3710, 4096x4096, 5760x4092, non-32-aligned)
    with zero seam artifacts and zero tile-alignment bugs.
    """
    if patch_size <= 0 or patch_size % 32 != 0:
        raise ValueError(f"patch_size must be a positive multiple of 32, got {patch_size}")
    if padding < 0 or padding % 32 != 0:
        raise ValueError(f"padding must be a non-negative multiple of 32, got {padding}")
    if isinstance(engine, TTNNTopazDenoiser):
        program_cache_for(engine.device, "denoise", (patch_size, padding, str(np.asarray(image).dtype)),
                          engine.release_traces)

    is_f16_ttnn = (
        isinstance(engine, TTNNTopazDenoiser)
        and isinstance(image, np.ndarray)
        and image.ndim == 2
        and image.dtype == np.float16
        and image.flags["C_CONTIGUOUS"]
    )
    if is_f16_ttnn:
        sm = std_mean_f16_fast(image)
        if sm is not None:
            std, mean = sm
            arr_c = image
            arr = image
        else:
            arr_c = torch.from_numpy(image).to(torch.float32).numpy()
            arr = arr_c
            sm = std_mean_f32_fast(arr_c)
            if sm is not None:
                std, mean = sm
            else:
                t_arr = torch.from_numpy(arr_c)
                std_t, mean_t = torch.std_mean(t_arr, unbiased=False)
                mean = float(mean_t.item())
                std = float(std_t.item())
    elif isinstance(image, np.ndarray) and image.ndim == 2 and image.dtype == np.float16 and image.flags["C_CONTIGUOUS"]:
        arr_c = torch.from_numpy(image).to(torch.float32).numpy()
        arr = arr_c
        sm = std_mean_f32_fast(arr_c)
        if sm is not None:
            std, mean = sm
        else:
            t_arr = torch.from_numpy(arr_c)
            std_t, mean_t = torch.std_mean(t_arr, unbiased=False)
            mean = float(mean_t.item())
            std = float(std_t.item())
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D micrograph, got shape {arr.shape}")
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        sm = std_mean_f32_fast(arr_c)
        if sm is not None:
            std, mean = sm
        else:
            t_arr = torch.from_numpy(arr_c)
            std_t, mean_t = torch.std_mean(t_arr, unbiased=False)
            mean = float(mean_t.item())
            std = float(std_t.item())
    h, w = arr_c.shape
    if std < 1e-8:
        return np.asarray(arr, dtype=np.float32).copy()
    # Pad bottom/right to cover full image in patch_size steps, then reflect-pad halo `padding`
    ny = max(1, (h + patch_size - 1) // patch_size)
    nx = max(1, (w + patch_size - 1) // patch_size)
    pad_bottom = ny * patch_size - h
    pad_right = nx * patch_size - w
    step = patch_size
    tile = patch_size + 2 * padding
    coords = [(iy * step, ix * step) for iy in range(ny) for ix in range(nx)]

    if isinstance(engine, TTNNTopazDenoiser):
        iy_map = _reflect_indices(h, padding, padding + pad_bottom)
        ix_map = _reflect_indices(w, padding, padding + pad_right)
        out_arr = np.empty((h, w), dtype=np.float32)
        engine.denoise_tiles_pipelined(
            arr_c, coords, tile, step, padding, out_arr,
            mean=mean, std=std, iy_map=iy_map, ix_map=ix_map,
        )
        return out_arr

    norm = ((torch.from_numpy(arr_c) - mean) * (1.0 / std)).numpy()
    padded = np.pad(
        norm,
        ((padding, padding + pad_bottom), (padding, padding + pad_right)),
        mode="reflect",
    )
    out_norm = np.empty((ny * patch_size, nx * patch_size), dtype=np.float32)
    for y0, x0 in coords:
        patch = padded[y0 : y0 + tile, x0 : x0 + tile]
        with torch.no_grad():
            pred = engine(torch.from_numpy(patch)[None, None])[0, 0].numpy()
        out_norm[y0 : y0 + step, x0 : x0 + step] = pred[padding : padding + step, padding : padding + step]

    return (torch.from_numpy(out_norm[:h, :w]) * std + mean).numpy()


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
    patch_size: int = 1280,
    padding: int = 96,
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
        dev = open_device(chip, l1_small_size=DEFAULT_L1_SMALL_SIZE, trace_region_size=DEFAULT_TRACE_REGION_SIZE) if owns_dev else device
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
    """CLI entry point for `tt-cryo denoise`."""
    micrographs = getattr(args, "micrographs", None) or getattr(args, "input", None)
    out = getattr(args, "out", None)
    model_name = str(getattr(args, "model", "unet"))
    patch_size = int(getattr(args, "patch_size", 1024))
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
    from tt_cryo.ax import EXIT_OK, emit_output

    payload = {"status": "ok", "stage": "denoise", **res.to_dict()}
    emit_output(
        "denoise",
        payload,
        as_json=as_json,
        text_lines=[
            f"Topaz-Denoise ({model_name}, {backend}): denoised {res.num_micrographs} micrograph(s) "
            f"in {res.elapsed_s:.2f} s ({res.num_micrographs / max(res.elapsed_s, 1e-6):.2f} micrographs/s)"
        ],
        exit_code=EXIT_OK,
        args=args,
    )
    return EXIT_OK
