"""RELION-5 Blush 3D U-Net map regularization on Tenstorrent Blackhole.

Ports the MIT-licensed ``3dem/relion-blush`` 3D U-Net denoiser (Kimanius et al.,
Nature Methods 2024) to ``ttnn`` using ``ttnn.experimental.conv3d`` with
tile-safe 32-channel alignment, on-device InstanceNorm3d + SiLU, on-device
MaxPool3d, and exact separable trilinear upsampling.

Supports:
  - Standalone 3D MRC volume denoising (``tt-cryo blush --in-map ... --out-map ...``)
  - Drop-in RELION-5 external regularization hook
    (``RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="tt-cryo blush"``)
  - Arbitrary 3D box sizes including non-32-aligned dimensions via symmetric
    padding, cosine-weighted overlap-add tiling, and exact slicing back.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import struct
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.io.star import read_star
from tt_cryo.primitives.device import aiclk, guard_concat, open_device, pin
from tt_cryo.refine.blush_kernels import ensure_stage23_kernels

_DEVICE_MULTI_CQ: dict[int, bool] = {}


def default_num_command_queues() -> int:
    """Return configured command queue count (TT_CRYO_NUM_CQS, default 2; 1 forces 1-CQ fallback)."""
    raw = os.environ.get("TT_CRYO_NUM_CQS", "2").strip()
    try:
        val = int(raw)
        return 1 if val <= 1 else 2
    except ValueError:
        return 2


def open_device_2cq(
    chip: int = 0,
    *,
    l1_small_size: int = 65536,
    trace_region_size: int = 128_000_000,
    num_command_queues: int | None = None,
) -> Any:
    """Open a single Blackhole chip configured for Blush (2-CQ by default; honors TT_CRYO_NUM_CQS=1)."""
    pin(chip)
    import ttnn

    guard_concat(ttnn)
    ncq = default_num_command_queues() if num_command_queues is None else int(num_command_queues)
    kw: dict[str, Any] = {}
    if l1_small_size > 0:
        kw["l1_small_size"] = int(l1_small_size)
    if trace_region_size > 0:
        kw["trace_region_size"] = int(trace_region_size)
    if ncq > 0:
        kw["num_command_queues"] = ncq
    dev = ttnn.open_device(device_id=0, **kw)
    _DEVICE_MULTI_CQ[id(dev)] = ncq >= 2
    return dev


def has_multi_cq(device: Any) -> bool:
    """Return True if `device` has >= 2 hardware command queues and TT_CRYO_NUM_CQS != 1."""
    if default_num_command_queues() < 2:
        return False
    key = id(device)
    cached = _DEVICE_MULTI_CQ.get(key)
    if cached is not None:
        return cached
    fn = getattr(device, "num_hw_cqs", None)
    if callable(fn):
        try:
            res = int(fn()) >= 2
            _DEVICE_MULTI_CQ[key] = res
            return res
        except Exception:
            pass
    try:
        import ttnn

        ev = ttnn.record_event(device, 1)
        ttnn.event_synchronize(ev)
        res = True
    except Exception:
        res = False
    _DEVICE_MULTI_CQ[key] = res
    return res

BLUSH_BLOCK_SIZE = 64
BLUSH_DEPTH = 5
BLUSH_WIDTH = 16
BLUSH_VOXEL_SIZE = 1.5
CHANNEL_ALIGN = 32

BLUSH_MODELS: dict[str, dict[str, str]] = {
    "v1.0": {
        "url": "https://zenodo.org/records/10072731/files/blush_v1.0.ckpt.gz",
        "sha256": "6e42a7d80231418bb77170619eeedf67b59be84078972a25a39fc3b82cd9c34e",
    },
    "amy-v1.0": {
        "url": "https://zenodo.org/records/17938327/files/blush_amy-v1.0.ckpt.gz",
        "sha256": "bcae2807f1f3dd778c64bcb88ca9efa49eb72f024488e505e36edadc76791cb5",
    },
    "amy-v1.0-lsd": {
        "url": "https://zenodo.org/records/17938327/files/blush_amy-v1.0-lsd.ckpt.gz",
        "sha256": "af0c9282af1debba00556edcd6b84fd2d7653030750239c8d0a36175993b49ed",
    },
}


def default_cache_dir() -> Path:
    """Return the default cache directory for Blush weights."""
    env = os.environ.get("TT_CRYO_CACHE_DIR")
    if env:
        return Path(env) / "weights" / "blush"
    return Path.home() / ".cache" / "tt-cryo" / "weights" / "blush"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_blush_weights(
    model_name: str = "v1.0",
    cache_dir: str | Path | None = None,
    verbose: bool = False,
) -> Path:
    """Resolve a Blush checkpoint path, downloading and verifying SHA256 if needed."""
    candidate = Path(model_name)
    if candidate.is_file():
        return candidate

    if model_name not in BLUSH_MODELS:
        known = ", ".join(sorted(BLUSH_MODELS))
        raise ValueError(f"Unknown Blush model '{model_name}'. Known models: {known} (or pass a .ckpt path).")

    dest_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = dest_dir / f"{model_name}.ckpt"
    if ckpt_path.is_file() and ckpt_path.stat().st_size > 0:
        return ckpt_path

    meta = BLUSH_MODELS[model_name]
    gz_path = dest_dir / f"{model_name}.ckpt.gz.part"
    if verbose:
        print(f"Downloading Blush weights '{model_name}' from {meta['url']} ...", file=sys.stderr)
    try:
        urllib.request.urlretrieve(meta["url"], gz_path)
    except (urllib.error.URLError, OSError) as exc:
        gz_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download Blush '{model_name}' weights from {meta['url']}: {exc}. "
            f"For offline hosts, place the checkpoint at {ckpt_path}, pass --model-name /path/to/model.ckpt, "
            "or set TT_CRYO_CACHE_DIR."
        ) from exc
    digest = _sha256_file(gz_path)
    if digest != meta["sha256"]:
        gz_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for Blush '{model_name}': expected {meta['sha256']}, got {digest}"
        )

    tmp_ckpt = dest_dir / f"{model_name}.ckpt.part"
    with gzip.open(gz_path, "rb") as fin, tmp_ckpt.open("wb") as fout:
        shutil.copyfileobj(fin, fout)
    gz_path.unlink(missing_ok=True)
    tmp_ckpt.replace(ckpt_path)
    return ckpt_path


# ---------------------------------------------------------------------------
# Pure-PyTorch reference Blush 3D U-Net (matches 3dem/relion-blush v1.0)
# ---------------------------------------------------------------------------


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None) -> None:
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            OrderedDict(
                [
                    ("conv1", nn.Conv3d(in_channels, mid_channels, kernel_size=3, padding=1)),
                    ("norm1", nn.InstanceNorm3d(mid_channels, affine=True)),
                    ("act1", nn.SiLU(inplace=True)),
                    ("conv2", nn.Conv3d(mid_channels, out_channels, kernel_size=3, padding=1)),
                    ("norm2", nn.InstanceNorm3d(out_channels, affine=True)),
                    ("act2", nn.SiLU(inplace=True)),
                ]
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class _Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.conv = _DoubleConv(in_channels, out_channels, mid_channels=in_channels // 2)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class BlushUNetTorch(nn.Module):
    """Exact static PyTorch implementation of RELION-5 Blush 3D U-Net (MIT)."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        depth: int = BLUSH_DEPTH,
        width: int = BLUSH_WIDTH,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.width = width
        self.block_size = BLUSH_BLOCK_SIZE
        self.voxel_size = BLUSH_VOXEL_SIZE
        self.no_mask = False

        factor = 2
        self.inc = _DoubleConv(in_channels, width)
        self.down_pool = nn.MaxPool3d(2)

        down: list[nn.Module] = []
        for i in range(depth - 1):
            n = 2**i
            down.append(_DoubleConv(width * n, width * n * 2))
        down.append(_DoubleConv(width * 2 ** (depth - 1), width * (2**depth) // factor))
        self.down = nn.ModuleList(down)

        up: list[nn.Module] = []
        for i in range(depth - 1):
            n = 2 ** (depth - 1 - i)
            up.append(_Up(width * n * 2, width * n // factor))
        up.append(_Up(width * 2, width))
        self.up = nn.ModuleList(up)

        self.outc = nn.Conv3d(width, out_channels, kernel_size=1)

    def forward(self, grid: torch.Tensor, local_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.std(grid, (-1, -2, -3), keepdim=True)
        mean = torch.mean(grid, (-1, -2, -3), keepdim=True)
        grid_standard = (grid - mean) / (std + 1e-12)
        x = torch.cat([grid_standard.unsqueeze(1), local_std.unsqueeze(1)], dim=1)

        h = self.inc(x)
        skips: list[torch.Tensor] = []
        for i in range(self.depth):
            skips.append(h)
            h = self.down_pool(h)
            h = self.down[i](h)

        for i, skip in enumerate(reversed(skips)):
            h = self.up[i](h, skip)

        h = self.outc(h)
        output = (grid_standard - h[:, 0]) * (std + 1e-12) + mean
        mask_logit = h[:, 1]
        return output, mask_logit


def load_blush_torch_model(
    model_name: str = "v1.0",
    cache_dir: str | Path | None = None,
    device: str = "cpu",
    verbose: bool = False,
) -> tuple[BlushUNetTorch, Path]:
    """Load official Blush weights into ``BlushUNetTorch`` without executing checkpoint code."""
    ckpt_path = ensure_blush_weights(model_name, cache_dir=cache_dir, verbose=verbose)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = BlushUNetTorch().eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.voxel_size = float(checkpoint.get("voxel_size", BLUSH_VOXEL_SIZE))
    model.block_size = int(checkpoint.get("block_size", BLUSH_BLOCK_SIZE))
    model.no_mask = bool(checkpoint.get("no_mask", False))
    model.to(device)
    return model, ckpt_path


# ---------------------------------------------------------------------------
# Tenstorrent Blackhole ttnn backend for Blush 3D U-Net
# ---------------------------------------------------------------------------


def align_channels(c: int, multiple: int = CHANNEL_ALIGN) -> int:
    """Round channel count up to a tile-safe multiple of 32."""
    return ((int(c) + multiple - 1) // multiple) * multiple


def _trilinear_1d_matrix(length: int) -> torch.Tensor:
    """Build exact 1D linear upsampling matrix (2*L, L) for scale_factor=2, align_corners=True."""
    out_len = 2 * length
    mat = torch.zeros((out_len, length), dtype=torch.float32)
    denom = float(out_len - 1)
    for j in range(out_len):
        pos = j * (length - 1) / denom
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, length - 1)
        w1 = pos - i0
        w0 = 1.0 - w1
        mat[j, i0] += w0
        mat[j, i1] += w1
    return mat


def _conv3d_block_dims(c_in_pad: int, c_out_pad: int, d: int, h: int, w: int) -> tuple[int, int, int, int, int]:
    """Choose L1-safe, throughput-tuned Conv3dConfig blocking for Blackhole."""
    c_in_blk = min(c_in_pad, 32)
    c_out_blk = min(c_out_pad, 64)
    if d >= 64:
        return 4, 4, 16, c_in_blk, c_out_blk
    if d >= 32:
        return 4, 4, 16, c_in_blk, c_out_blk
    if d >= 16:
        return 1, min(h, 8), min(w, 16), c_in_blk, c_out_blk
    if d >= 8:
        return 4, min(h, 4), min(w, 8), c_in_blk, c_out_blk
    return min(d, 4), min(h, 4), min(w, 4), c_in_blk, c_out_blk



_DSA_KERNEL_VERSION = "v2"

_DSA_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t S = get_common_arg_val<uint32_t>(1);
    const uint32_t TR = get_common_arg_val<uint32_t>(2);
    const uint32_t CT = get_common_arg_val<uint32_t>(3);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3;
    const uint32_t page_bytes = get_tile_size(cb_mid);
    const auto s_in = TensorAccessor(in_args, in_addr, page_bytes);
    const uint32_t row_tiles_in = 3 * CT;

    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < (page_bytes >> 2); ++i) zp[i] = 0;
    cb_push_back(cb_zero, 1);

    uint32_t row = first_tile / CT;
    uint32_t ct = first_tile - row * CT;
    uint32_t slice_idx = row / TR;
    uint32_t tr = row - slice_idx * TR;
    uint32_t d = slice_idx % S;

    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_reserve_back(cb_mid, blk);
        cb_reserve_back(cb_m1, blk);
        cb_reserve_back(cb_p1, blk);
        uint32_t w_mid = get_write_ptr(cb_mid);
        uint32_t w_m1 = get_write_ptr(cb_m1);
        uint32_t w_p1 = get_write_ptr(cb_p1);
        for (uint32_t i = 0; i < blk; ++i) {
            const uint32_t r_in = row * row_tiles_in;
            noc_async_read_tile(r_in + CT + ct, s_in, w_mid);
            if (d > 0) {
                noc_async_read_tile((row - TR) * row_tiles_in + ct, s_in, w_m1);
            }
            if (d + 1 < S) {
                noc_async_read_tile((row + TR) * row_tiles_in + 2 * CT + ct, s_in, w_p1);
            }
            w_mid += page_bytes;
            w_m1 += page_bytes;
            w_p1 += page_bytes;
            if (++ct == CT) {
                ct = 0;
                ++row;
                if (++tr == TR) {
                    tr = 0;
                    if (++d == S) d = 0;
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_mid, blk);
        cb_push_back(cb_m1, blk);
        cb_push_back(cb_p1, blk);
        rem -= blk;
    }
}
"""

_DSA_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    const uint32_t S = get_common_arg_val<uint32_t>(0);
    const uint32_t TR = get_common_arg_val<uint32_t>(1);
    const uint32_t CT = get_common_arg_val<uint32_t>(2);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3, cb_out = 16;
    binary_op_init_common(cb_mid, cb_m1, cb_out);
    cb_wait_front(cb_zero, 1);

    uint32_t row = first_tile / CT;
    uint32_t ct = first_tile - row * CT;
    uint32_t slice_idx = row / TR;
    uint32_t tr = row - slice_idx * TR;
    uint32_t d = slice_idx % S;

    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        const bool all_interior = (d > 0) && (d + 1 < S) && (tr * CT + ct + blk <= TR * CT);
        cb_wait_front(cb_mid, blk);
        cb_wait_front(cb_m1, blk);
        cb_wait_front(cb_p1, blk);
        cb_reserve_back(cb_out, blk);
        tile_regs_acquire();
        if (all_interior) {
            add_tiles_init(cb_mid, cb_m1, false);
            for (uint32_t i = 0; i < blk; ++i) {
                add_tiles(cb_mid, cb_m1, i, i, i);
            }
            add_tiles_init(cb_p1, cb_zero, true);
            for (uint32_t i = 0; i < blk; ++i) {
                add_tiles(cb_p1, cb_zero, i, 0, i);
            }
            for (uint32_t i = 0; i < blk; ++i) {
                if (++ct == CT) {
                    ct = 0;
                    if (++tr == TR) {
                        tr = 0;
                        if (++d == S) d = 0;
                    }
                }
            }
        } else {
            for (uint32_t i = 0; i < blk; ++i) {
                const bool has_m1 = (d > 0);
                const bool has_p1 = (d + 1 < S);
                if (has_m1 && has_p1) {
                    add_tiles_init(cb_mid, cb_m1, false);
                    add_tiles(cb_mid, cb_m1, i, i, i);
                    add_tiles_init(cb_p1, cb_zero, true);
                    add_tiles(cb_p1, cb_zero, i, 0, i);
                } else if (has_m1) {
                    add_tiles_init(cb_mid, cb_m1, false);
                    add_tiles(cb_mid, cb_m1, i, i, i);
                } else if (has_p1) {
                    add_tiles_init(cb_mid, cb_p1, false);
                    add_tiles(cb_mid, cb_p1, i, i, i);
                } else {
                    add_tiles_init(cb_mid, cb_zero, false);
                    add_tiles(cb_mid, cb_zero, i, 0, i);
                }
                if (++ct == CT) {
                    ct = 0;
                    if (++tr == TR) {
                        tr = 0;
                        if (++d == S) d = 0;
                    }
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < blk; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        cb_pop_front(cb_mid, blk);
        cb_pop_front(cb_m1, blk);
        cb_pop_front(cb_p1, blk);
        cb_push_back(cb_out, blk);
        rem -= blk;
    }
    cb_pop_front(cb_zero, 1);
}
"""

_DSA_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = 16;
    const uint32_t page_bytes = get_tile_size(cb_out);
    const auto s_out = TensorAccessor(out_args, out_addr, page_bytes);

    uint32_t idx = first_tile;
    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_wait_front(cb_out, blk);
        uint32_t r_ptr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_write_tile(idx + i, s_out, r_ptr);
            r_ptr += page_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, blk);
        idx += blk;
        rem -= blk;
    }
    noc_async_write_barrier();
}
"""


def _ensure_dsa_kernels() -> tuple[str, str, str]:
    kdir = Path.home() / ".cache" / "tt-cryo" / "kernels" / f"blush_dsa_{_DSA_KERNEL_VERSION}"
    kdir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for name, body in (
        ("reader.cpp", _DSA_READER_SRC),
        ("compute.cpp", _DSA_COMPUTE_SRC),
        ("writer.cpp", _DSA_WRITER_SRC),
    ):
        fp = kdir / name
        if not fp.exists() or fp.read_text() != body:
            fp.write_text(body)
        paths.append(str(fp))
    return paths[0], paths[1], paths[2]


_S64_FUSED_KERNEL_VERSION = "v11"

_DSA_STATS_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t S = get_common_arg_val<uint32_t>(1);
    const uint32_t TR = get_common_arg_val<uint32_t>(2);
    const uint32_t CT = get_common_arg_val<uint32_t>(3);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3, cb_ones = 4;
    const uint32_t page_bytes = get_tile_size(cb_mid);
    const auto s_in = TensorAccessor(in_args, in_addr, page_bytes);
    const uint32_t row_tiles_in = 3 * CT;

    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < (page_bytes >> 2); ++i) zp[i] = 0;
    cb_push_back(cb_zero, 1);

    cb_reserve_back(cb_ones, 1);
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < (page_bytes >> 2); ++i) op[i] = 0x3F803F80u;
    cb_push_back(cb_ones, 1);

    uint32_t row = first_tile / CT;
    uint32_t ct = first_tile - row * CT;
    uint32_t slice_idx = row / TR;
    uint32_t tr = row - slice_idx * TR;
    uint32_t d = slice_idx % S;

    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_reserve_back(cb_mid, blk);
        cb_reserve_back(cb_m1, blk);
        cb_reserve_back(cb_p1, blk);
        uint32_t w_mid = get_write_ptr(cb_mid);
        uint32_t w_m1 = get_write_ptr(cb_m1);
        uint32_t w_p1 = get_write_ptr(cb_p1);
        for (uint32_t i = 0; i < blk; ++i) {
            const uint32_t r_in = row * row_tiles_in;
            noc_async_read_tile(r_in + CT + ct, s_in, w_mid);
            if (d > 0) {
                noc_async_read_tile((row - TR) * row_tiles_in + ct, s_in, w_m1);
            }
            if (d + 1 < S) {
                noc_async_read_tile((row + TR) * row_tiles_in + 2 * CT + ct, s_in, w_p1);
            }
            w_mid += page_bytes;
            w_m1 += page_bytes;
            w_p1 += page_bytes;
            if (++ct == CT) {
                ct = 0;
                ++row;
                if (++tr == TR) {
                    tr = 0;
                    if (++d == S) d = 0;
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_mid, blk);
        cb_push_back(cb_m1, blk);
        cb_push_back(cb_p1, blk);
        rem -= blk;
    }
}
"""

_DSA_STATS_COMPUTE_SRC = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"

void kernel_main() {
    const uint32_t S = get_common_arg_val<uint32_t>(0);
    const uint32_t TR = get_common_arg_val<uint32_t>(1);
    const uint32_t CT = get_common_arg_val<uint32_t>(2);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3, cb_ones = 4;
    constexpr uint32_t cb_y_loc = 5, cb_y2_loc = 6;
    constexpr uint32_t cb_out = 16, cb_s1 = 17, cb_s2 = 18;

    binary_op_init_common(cb_mid, cb_m1, cb_out);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_ones, 1);

    uint32_t row = first_tile / CT;
    uint32_t ct = first_tile - row * CT;
    uint32_t slice_idx = row / TR;
    uint32_t tr = row - slice_idx * TR;
    uint32_t d = slice_idx % S;

    uint32_t done = 0;
    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        uint8_t has_m1[4], has_p1[4];
        bool all_both = true;
        for (uint32_t i = 0; i < blk; ++i) {
            has_m1[i] = (d > 0);
            has_p1[i] = (d + 1 < S);
            if (!has_m1[i] || !has_p1[i]) all_both = false;
            if (++ct == CT) {
                ct = 0;
                ++row;
                if (++tr == TR) {
                    tr = 0;
                    if (++d == S) d = 0;
                }
            }
        }

        cb_wait_front(cb_mid, blk);
        cb_wait_front(cb_m1, blk);
        cb_wait_front(cb_p1, blk);
        cb_reserve_back(cb_out, blk);
        cb_reserve_back(cb_y_loc, blk);
        cb_reserve_back(cb_y2_loc, blk);

        tile_regs_acquire();
        if (all_both) {
            add_tiles_init(cb_mid, cb_m1, false);
            for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_mid, cb_m1, i, i, i);
            add_tiles_init(cb_p1, cb_zero, true);
            for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_p1, cb_zero, i, 0, i);
        } else {
            for (uint32_t i = 0; i < blk; ++i) {
                if (has_m1[i]) {
                    add_tiles_init(cb_mid, cb_m1, false);
                    add_tiles(cb_mid, cb_m1, i, i, i);
                } else {
                    add_tiles_init(cb_mid, cb_zero, false);
                    add_tiles(cb_mid, cb_zero, i, 0, i);
                }
                if (has_p1[i]) {
                    add_tiles_init(cb_p1, cb_zero, true);
                    add_tiles(cb_p1, cb_zero, i, 0, i);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < blk; ++i) {
            pack_tile(i, cb_out);
            pack_tile(i, cb_y_loc);
        }
        tile_regs_release();

        cb_pop_front(cb_mid, blk);
        cb_pop_front(cb_m1, blk);
        cb_pop_front(cb_p1, blk);
        cb_push_back(cb_out, blk);
        cb_push_back(cb_y_loc, blk);

        cb_wait_front(cb_y_loc, done + blk);
        tile_regs_acquire();
        mul_tiles_init(cb_y_loc, cb_y_loc);
        for (uint32_t i = 0; i < blk; ++i) mul_tiles(cb_y_loc, cb_y_loc, done + i, done + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_y2_loc);
        tile_regs_release();
        cb_push_back(cb_y2_loc, blk);

        done += blk;
        rem -= blk;
    }

    cb_wait_front(cb_y_loc, num_tiles);
    cb_wait_front(cb_y2_loc, num_tiles);
    cb_reserve_back(cb_s1, 1);
    cb_reserve_back(cb_s2, 1);

    pack_reconfig_data_format(cb_out, cb_s1);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y_loc, cb_ones, cb_s1);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y_loc, cb_ones, t, 0, 0);
    }
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s1);
    tile_regs_release();
    cb_pop_front(cb_y_loc, num_tiles);
    cb_push_back(cb_s1, 1);

    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2_loc, cb_ones, cb_s2);
    for (uint32_t t = 0; t < num_tiles; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2_loc, cb_ones, t, 0, 0);
    }
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s2);
    tile_regs_release();
    cb_pop_front(cb_y2_loc, num_tiles);
    cb_push_back(cb_s2, 1);

    cb_pop_front(cb_ones, 1);
    cb_pop_front(cb_zero, 1);
}
"""

_DSA_STATS_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
static FORCE_INLINE void zero_non_row0_f32(uint32_t addr) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 16; i < 256; ++i) p[i] = 0;
    for (uint32_t i = 272; i < 1024; ++i) p[i] = 0;
}
void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto s1_args  = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto s2_args  = TensorAccessorArgs<s1_args.next_compile_time_args_offset()>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t s1_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t s2_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(1);
    const uint32_t core_idx   = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = 16, cb_s1 = 17, cb_s2 = 18;
    const uint32_t pb = get_tile_size(cb_out);
    const uint32_t pbs = get_tile_size(cb_s1);
    const auto s_out = TensorAccessor(out_args, out_addr, pb);
    const auto s_s1  = TensorAccessor(s1_args, s1_addr, pbs);
    const auto s_s2  = TensorAccessor(s2_args, s2_addr, pbs);

    uint32_t idx = first_tile;
    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_wait_front(cb_out, blk);
        uint32_t r = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_write_tile(idx + i, s_out, r);
            r += pb;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, blk);
        idx += blk;
        rem -= blk;
    }

    cb_wait_front(cb_s1, 1);
    uint32_t r1 = get_read_ptr(cb_s1);
    zero_non_row0_f32(r1);
    noc_async_write_tile(core_idx, s_s1, r1);

    cb_wait_front(cb_s2, 1);
    uint32_t r2 = get_read_ptr(cb_s2);
    zero_non_row0_f32(r2);
    noc_async_write_tile(core_idx, s_s2, r2);

    noc_async_write_barrier();
    cb_pop_front(cb_s1, 1);
    cb_pop_front(cb_s2, 1);
}
"""

_STATS_FIN_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
static FORCE_INLINE void fill_f32_tile(uint32_t cb_id, uint32_t bits) {
    cb_reserve_back(cb_id, 1);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_id));
    for (uint32_t i = 0; i < 1024; ++i) p[i] = bits;
    cb_push_back(cb_id, 1);
}
void kernel_main() {
    constexpr auto s1_args = TensorAccessorArgs<0>();
    constexpr auto s2_args = TensorAccessorArgs<s1_args.next_compile_time_args_offset()>();
    constexpr auto g_args  = TensorAccessorArgs<s2_args.next_compile_time_args_offset()>();
    constexpr auto b_args  = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const uint32_t s1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t s2_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t b_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t ncores  = get_common_arg_val<uint32_t>(4);
    const uint32_t inv_n_bits = get_common_arg_val<uint32_t>(5);
    const uint32_t eps_bits   = get_common_arg_val<uint32_t>(6);

    constexpr uint32_t cb_s1 = 0, cb_s2 = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5;
    const uint32_t pb = 4096;
    const auto ss1 = TensorAccessor(s1_args, s1_addr, pb);
    const auto ss2 = TensorAccessor(s2_args, s2_addr, pb);
    const auto sg  = TensorAccessor(g_args, g_addr, pb);
    const auto sb  = TensorAccessor(b_args, b_addr, pb);

    fill_f32_tile(cb_invn, inv_n_bits);
    fill_f32_tile(cb_eps, eps_bits);

    cb_reserve_back(cb_g, 1);
    cb_reserve_back(cb_b, 1);
    noc_async_read_tile(0, sg, get_write_ptr(cb_g));
    noc_async_read_tile(0, sb, get_write_ptr(cb_b));
    noc_async_read_barrier();
    cb_push_back(cb_g, 1);
    cb_push_back(cb_b, 1);

    for (uint32_t i = 0; i < ncores; ++i) {
        cb_reserve_back(cb_s1, 1);
        cb_reserve_back(cb_s2, 1);
        noc_async_read_tile(i, ss1, get_write_ptr(cb_s1));
        noc_async_read_tile(i, ss2, get_write_ptr(cb_s2));
        noc_async_read_barrier();
        cb_push_back(cb_s1, 1);
        cb_push_back(cb_s2, 1);
    }
}
"""

_STATS_FIN_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t ncores = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t cb_s1 = 0, cb_s2 = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5;
    constexpr uint32_t cb_scale = 16, cb_ebias = 17;

    init_sfpu(cb_s1, cb_scale);
    cb_wait_front(cb_invn, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_g, 1);
    cb_wait_front(cb_b, 1);

    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_s1);
    cb_wait_front(cb_s1, 1);
    cb_wait_front(cb_s2, 1);
    copy_tile(cb_s1, 0, 0);
    copy_tile(cb_s2, 0, 1);
    cb_pop_front(cb_s1, 1);
    cb_pop_front(cb_s2, 1);

    add_binary_tile_init();
    for (uint32_t i = 1; i < ncores; ++i) {
        cb_wait_front(cb_s1, 1);
        cb_wait_front(cb_s2, 1);
        copy_tile(cb_s1, 0, 2);
        add_binary_tile(0, 2, 0);
        copy_tile(cb_s2, 0, 2);
        add_binary_tile(1, 2, 1);
        cb_pop_front(cb_s1, 1);
        cb_pop_front(cb_s2, 1);
    }

    copy_tile(cb_invn, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    mul_binary_tile(0, 0, 2);
    sub_binary_tile_init();
    sub_binary_tile(1, 2, 1);
    copy_tile(cb_eps, 0, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    rsqrt_tile_init();
    rsqrt_tile(1);
    copy_tile(cb_g, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    mul_binary_tile(0, 1, 2);
    copy_tile(cb_b, 0, 3);
    sub_binary_tile_init();
    sub_binary_tile(3, 2, 2);

    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_scale, 1);
    cb_reserve_back(cb_ebias, 1);
    pack_tile(1, cb_scale);
    pack_tile(2, cb_ebias);
    tile_regs_release();

    cb_push_back(cb_scale, 1);
    cb_push_back(cb_ebias, 1);
    cb_pop_front(cb_invn, 1);
    cb_pop_front(cb_eps, 1);
    cb_pop_front(cb_g, 1);
    cb_pop_front(cb_b, 1);
}
"""

_STATS_FIN_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto sc_args = TensorAccessorArgs<0>();
    constexpr auto eb_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t eb_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_scale = 16, cb_ebias = 17;
    const uint32_t pb = get_tile_size(cb_scale);
    const auto s_sc = TensorAccessor(sc_args, sc_addr, pb);
    const auto s_eb = TensorAccessor(eb_args, eb_addr, pb);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_ebias, 1);
    noc_async_write_tile(0, s_sc, get_read_ptr(cb_scale));
    noc_async_write_tile(0, s_eb, get_read_ptr(cb_ebias));
    noc_async_write_barrier();
    cb_pop_front(cb_scale, 1);
    cb_pop_front(cb_ebias, 1);
}
"""

_AFF_SILU_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto s_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_y = 0, cb_s = 1, cb_b = 2, cb_zero = 3;
    const uint32_t pb = get_tile_size(cb_y);
    const auto sy = TensorAccessor(y_args, y_addr, pb);
    const auto ss = TensorAccessor(s_args, s_addr, pb);
    const auto sb = TensorAccessor(b_args, b_addr, pb);

    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < (pb >> 2); ++i) zp[i] = 0;
    cb_push_back(cb_zero, 1);

    cb_reserve_back(cb_s, 1);
    cb_reserve_back(cb_b, 1);
    noc_async_read_tile(0, ss, get_write_ptr(cb_s));
    noc_async_read_tile(0, sb, get_write_ptr(cb_b));
    noc_async_read_barrier();
    cb_push_back(cb_s, 1);
    cb_push_back(cb_b, 1);

    uint32_t idx = first_tile, rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 8 ? rem : 8;
        cb_reserve_back(cb_y, blk);
        uint32_t w = get_write_ptr(cb_y);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_read_tile(idx + i, sy, w);
            w += pb;
        }
        noc_async_read_barrier();
        cb_push_back(cb_y, blk);
        idx += blk;
        rem -= blk;
    }
}
"""

_AFF_SILU_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_y = 0, cb_s = 1, cb_b = 2, cb_zero = 3, cb_bf = 4, cb_out = 16;

    binary_op_init_common(cb_y, cb_s, cb_out);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_s, 1);
    cb_wait_front(cb_b, 1);

    cb_reserve_back(cb_bf, 1);
    tile_regs_acquire();
    add_bcast_rows_init_short(cb_zero, cb_b);
    add_tiles_bcast_rows(cb_zero, cb_b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_bf);
    tile_regs_release();
    cb_push_back(cb_bf, 1);
    cb_wait_front(cb_bf, 1);

    uint32_t rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 8 ? rem : 8;
        cb_wait_front(cb_y, blk);
        cb_reserve_back(cb_out, blk);
        tile_regs_acquire();
        mul_bcast_rows_init_short(cb_y, cb_s);
        for (uint32_t i = 0; i < blk; ++i) mul_tiles_bcast_rows(cb_y, cb_s, i, 0, i);
        add_tiles_init(cb_zero, cb_bf, true);
        for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_zero, cb_bf, 0, 0, i);
        silu_tile_init();
        for (uint32_t i = 0; i < blk; ++i) silu_tile(i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_out);
        tile_regs_release();
        cb_pop_front(cb_y, blk);
        cb_push_back(cb_out, blk);
        rem -= blk;
    }
    cb_pop_front(cb_bf, 1);
    cb_pop_front(cb_s, 1);
    cb_pop_front(cb_b, 1);
    cb_pop_front(cb_zero, 1);
}
"""

_AFF_SILU_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_out = 16;
    const uint32_t pb = get_tile_size(cb_out);
    const auto s_out = TensorAccessor(out_args, out_addr, pb);
    uint32_t idx = first_tile, rem = num_tiles;
    while (rem > 0) {
        const uint32_t blk = rem < 8 ? rem : 8;
        cb_wait_front(cb_out, blk);
        uint32_t r = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_write_tile(idx + i, s_out, r);
            r += pb;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, blk);
        idx += blk;
        rem -= blk;
    }
    noc_async_write_barrier();
}
"""



_MP3D_KERNEL_VERSION = "v2"

_MP3D_TILE_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr auto in_args = TensorAccessorArgs<0>();
    const auto s_in = TensorAccessor(in_args, in_addr, 2048);

    for (uint32_t i = 0; i < num_t; ++i) {
        const uint32_t t = start_t + i;
        const uint32_t od = t >> 5;
        const uint32_t oh = t & 31u;
        const uint32_t d0 = od << 1;
        const uint32_t d1 = d0 + 1u;
        const uint32_t h0 = oh << 1;
        const uint32_t h1 = h0 + 1u;
        const uint32_t b00 = (d0 << 7) + (h0 << 1);
        const uint32_t b01 = (d0 << 7) + (h1 << 1);
        const uint32_t b10 = (d1 << 7) + (h0 << 1);
        const uint32_t b11 = (d1 << 7) + (h1 << 1);

        for (uint32_t wh = 0; wh < 2u; ++wh) {
            cb_reserve_back(0, 4);
            const uint32_t l1 = get_write_ptr(0);
            noc_async_read_tile(b00 + wh, s_in, l1);
            noc_async_read_tile(b01 + wh, s_in, l1 + 2048u);
            noc_async_read_tile(b10 + wh, s_in, l1 + 4096u);
            noc_async_read_tile(b11 + wh, s_in, l1 + 6144u);
            noc_async_read_barrier();
            cb_push_back(0, 4);
        }
    }
}
"""

_MP3D_TILE_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/binary_max_min.h"

void kernel_main() {
    const uint32_t num_t = get_arg_val<uint32_t>(1);
    const uint32_t total_halves = num_t << 1;

    init_sfpu(0, 1);
    copy_tile_init(0);
    binary_max_tile_init();

    for (uint32_t i = 0; i < total_halves; ++i) {
        cb_wait_front(0, 4);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        copy_tile(0, 1, 1);
        binary_max_tile(0, 1, 0);
        copy_tile(0, 2, 1);
        binary_max_tile(0, 1, 0);
        copy_tile(0, 3, 1);
        binary_max_tile(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(0, 4);

        cb_reserve_back(1, 1);
        tile_regs_wait();
        pack_tile(0, 1);
        tile_regs_release();
        cb_push_back(1, 1);
    }
}
"""

_MP3D_TILE_WRITER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint16_t bf16_max_u16(uint16_t a, uint16_t b) {
    uint16_t oa = (a & 0x8000u) ? static_cast<uint16_t>(~a) : static_cast<uint16_t>(a | 0x8000u);
    uint16_t ob = (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b | 0x8000u);
    return (oa >= ob) ? a : b;
}

static inline void reduce_face_pairs(uint16_t* __restrict dst, const uint16_t* __restrict src) {
    for (uint32_t r = 0; r < 8u; ++r) {
        const uint16_t* s0 = src + (r << 5);
        const uint16_t* s1 = s0 + 16u;
        uint16_t* d = dst + (r << 4);
        #pragma GCC unroll 16
        for (uint32_t c = 0; c < 16u; ++c) {
            d[c] = bf16_max_u16(s0[c], s1[c]);
        }
    }
}

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto s_out = TensorAccessor(out_args, out_addr, 2048);

    const uint32_t out_base = get_write_ptr(2);
    for (uint32_t i = 0; i < num_t; ++i) {
        cb_wait_front(1, 2);
        if (i >= 2u) {
            noc_async_writes_flushed();
        }
        const uint32_t out_l1 = out_base + ((i & 1u) << 11);
        const uint16_t* m0 = reinterpret_cast<const uint16_t*>(get_read_ptr(1));
        const uint16_t* m1 = m0 + 1024u;
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_l1);

        reduce_face_pairs(dst, m0);
        reduce_face_pairs(dst + 128u, m0 + 512u);
        reduce_face_pairs(dst + 256u, m0 + 256u);
        reduce_face_pairs(dst + 384u, m0 + 768u);
        reduce_face_pairs(dst + 512u, m1);
        reduce_face_pairs(dst + 640u, m1 + 512u);
        reduce_face_pairs(dst + 768u, m1 + 256u);
        reduce_face_pairs(dst + 896u, m1 + 768u);

        cb_pop_front(1, 2);
        noc_async_write_tile(start_t + i, s_out, out_l1);
    }
    noc_async_write_barrier();
}
"""



_UP_ADD_KERNEL_VERSION = "v1"

_UP_ADD_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint8_t IDX0[64] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31};
static constexpr uint8_t IDX1[64] = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 31};

void kernel_main() {
    const uint32_t u_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t skip_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t start_p = get_arg_val<uint32_t>(0);
    const uint32_t num_p = get_arg_val<uint32_t>(1);

    constexpr auto u_args = TensorAccessorArgs<0>();
    constexpr auto in_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto skip_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const auto s_u = TensorAccessor(u_args, u_addr, 2048);
    const auto s_in = TensorAccessor(in_args, in_addr, 2048);
    const auto s_skip = TensorAccessor(skip_args, skip_addr, 2048);

    // Preload 2 tiles of U (64x32) once into cb 0
    cb_reserve_back(0, 2);
    const uint32_t u_l1 = get_write_ptr(0);
    noc_async_read_tile(0, s_u, u_l1);
    noc_async_read_tile(1, s_u, u_l1 + 2048u);
    noc_async_read_barrier();
    cb_push_back(0, 2);

    for (uint32_t i = 0; i < num_p; ++i) {
        const uint32_t p = start_p + i;
        const uint32_t od = p >> 6;
        const uint32_t oh = p & 63u;
        const uint32_t id0 = IDX0[od];
        const uint32_t id1 = IDX1[od];
        const uint32_t ih0 = IDX0[oh];
        const uint32_t ih1 = IDX1[oh];

        cb_reserve_back(1, 4);
        cb_reserve_back(2, 2);
        const uint32_t in_l1 = get_write_ptr(1);
        const uint32_t sk_l1 = get_write_ptr(2);
        noc_async_read_tile((id0 << 5) + ih0, s_in, in_l1);
        noc_async_read_tile((id0 << 5) + ih1, s_in, in_l1 + 2048u);
        noc_async_read_tile((id1 << 5) + ih0, s_in, in_l1 + 4096u);
        noc_async_read_tile((id1 << 5) + ih1, s_in, in_l1 + 6144u);
        noc_async_read_tile((p << 1), s_skip, sk_l1);
        noc_async_read_tile((p << 1) + 1u, s_skip, sk_l1 + 2048u);
        noc_async_read_barrier();
        cb_push_back(1, 4);
        cb_push_back(2, 2);
    }
}
"""

_UP_ADD_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"

static constexpr uint32_t W0_BITS[64] = {0x3f800000u, 0x3f020821u, 0x3c820821u, 0x3f061862u, 0x3d020821u, 0x3f0a28a3u, 0x3d430c31u, 0x3f0e38e4u, 0x3d820821u, 0x3f124925u, 0x3da28a29u, 0x3f165966u, 0x3dc30c31u, 0x3f1a69a7u, 0x3de38e39u, 0x3f1e79e8u, 0x3e020821u, 0x3f228a29u, 0x3e124925u, 0x3f269a6au, 0x3e228a29u, 0x3f2aaaabu, 0x3e32cb2du, 0x3f2ebaecu, 0x3e430c31u, 0x3f32cb2du, 0x3e534d35u, 0x3f36db6eu, 0x3e638e39u, 0x3f3aebafu, 0x3e73cf3du, 0x3f3efbf0u, 0x3e820821u, 0x3f430c31u, 0x3e8a28a3u, 0x3f471c72u, 0x3e924925u, 0x3f4b2cb3u, 0x3e9a69a7u, 0x3f4f3cf4u, 0x3ea28a29u, 0x3f534d35u, 0x3eaaaaabu, 0x3f575d76u, 0x3eb2cb2du, 0x3f5b6db7u, 0x3ebaebafu, 0x3f5f7df8u, 0x3ec30c31u, 0x3f638e39u, 0x3ecb2cb3u, 0x3f679e7au, 0x3ed34d35u, 0x3f6baebbu, 0x3edb6db7u, 0x3f6fbefcu, 0x3ee38e39u, 0x3f73cf3du, 0x3eebaebbu, 0x3f77df7eu, 0x3ef3cf3du, 0x3f7befbfu, 0x3efbefbfu, 0x3f800000u};
static constexpr uint32_t W1_BITS[64] = {0x00000000u, 0x3efbefbfu, 0x3f7befbfu, 0x3ef3cf3du, 0x3f77df7eu, 0x3eebaebbu, 0x3f73cf3du, 0x3ee38e39u, 0x3f6fbefcu, 0x3edb6db7u, 0x3f6baebbu, 0x3ed34d35u, 0x3f679e7au, 0x3ecb2cb3u, 0x3f638e39u, 0x3ec30c31u, 0x3f5f7df8u, 0x3ebaebafu, 0x3f5b6db7u, 0x3eb2cb2du, 0x3f575d76u, 0x3eaaaaabu, 0x3f534d35u, 0x3ea28a29u, 0x3f4f3cf4u, 0x3e9a69a7u, 0x3f4b2cb3u, 0x3e924925u, 0x3f471c72u, 0x3e8a28a3u, 0x3f430c31u, 0x3e820821u, 0x3f3efbf0u, 0x3e73cf3du, 0x3f3aebafu, 0x3e638e39u, 0x3f36db6eu, 0x3e534d35u, 0x3f32cb2du, 0x3e430c31u, 0x3f2ebaecu, 0x3e32cb2du, 0x3f2aaaabu, 0x3e228a29u, 0x3f269a6au, 0x3e124925u, 0x3f228a29u, 0x3e020821u, 0x3f1e79e8u, 0x3de38e39u, 0x3f1a69a7u, 0x3dc30c31u, 0x3f165966u, 0x3da28a29u, 0x3f124925u, 0x3d820821u, 0x3f0e38e4u, 0x3d430c31u, 0x3f0a28a3u, 0x3d020821u, 0x3f061862u, 0x3c820821u, 0x3f020821u, 0x00000000u};

void kernel_main() {
    const uint32_t start_p = get_arg_val<uint32_t>(0);
    const uint32_t num_p = get_arg_val<uint32_t>(1);

    mm_init(0, 3, 16);
    cb_wait_front(0, 2);

    for (uint32_t i = 0; i < num_p; ++i) {
        const uint32_t p = start_p + i;
        const uint32_t od = p >> 6;
        const uint32_t oh = p & 63u;
        const uint32_t wh0 = W0_BITS[oh];
        const uint32_t wh1 = W1_BITS[oh];
        const uint32_t wd0 = W0_BITS[od];
        const uint32_t wd1 = W1_BITS[od];

        // Phase 1: Bilinear (D, H) -> cb 3
        cb_wait_front(1, 4);
        copy_tile_to_dst_init_short(1);
        binop_with_scalar_tile_init();
        add_binary_tile_init();
        tile_regs_acquire();
        copy_tile(1, 0, 0);
        mul_unary_tile(0, wh0);
        copy_tile(1, 1, 1);
        mul_unary_tile(1, wh1);
        add_binary_tile(0, 1, 0);
        mul_unary_tile(0, wd0);

        copy_tile(1, 2, 1);
        mul_unary_tile(1, wh0);
        copy_tile(1, 3, 2);
        mul_unary_tile(2, wh1);
        add_binary_tile(1, 2, 1);
        mul_unary_tile(1, wd1);

        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        cb_pop_front(1, 4);

        cb_reserve_back(3, 1);
        tile_regs_wait();
        pack_tile(0, 3);
        tile_regs_release();
        cb_push_back(3, 1);

        // Phase 2: U0 @ m + skip0, U1 @ m + skip1 -> cb 16
        cb_wait_front(3, 1);
        cb_wait_front(2, 2);
        mm_init_short(0, 3);
        tile_regs_acquire();
        matmul_tiles(0, 3, 0, 0, 0);
        matmul_tiles(0, 3, 1, 0, 1);
        copy_tile_to_dst_init_short(2);
        add_binary_tile_init();
        copy_tile(2, 0, 2);
        copy_tile(2, 1, 3);
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        tile_regs_commit();
        cb_pop_front(3, 1);
        cb_pop_front(2, 2);

        cb_reserve_back(16, 2);
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 16);
        tile_regs_release();
        cb_push_back(16, 2);
    }
    cb_pop_front(0, 2);
}
"""

_UP_ADD_WRITER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_p = get_arg_val<uint32_t>(0);
    const uint32_t num_p = get_arg_val<uint32_t>(1);

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto s_out = TensorAccessor(out_args, out_addr, 2048);

    for (uint32_t i = 0; i < num_p; ++i) {
        const uint32_t p = start_p + i;
        cb_wait_front(16, 2);
        const uint32_t l1 = get_read_ptr(16);
        noc_async_write_tile((p << 1), s_out, l1);
        noc_async_write_tile((p << 1) + 1u, s_out, l1 + 2048u);
        noc_async_writes_flushed();
        cb_pop_front(16, 2);
    }
    noc_async_write_barrier();
}
"""



_TRI_UP_KERNEL_VERSION = "v1"

_TRI_UP_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint8_t IDX0_2[4] = {0, 0, 0, 1};
static constexpr uint8_t IDX1_2[4] = {1, 1, 1, 1};
static constexpr uint8_t IDX0_4[8] = {0, 0, 0, 1, 1, 2, 2, 3};
static constexpr uint8_t IDX1_4[8] = {1, 1, 1, 2, 2, 3, 3, 3};
static constexpr uint8_t IDX0_8[16] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
static constexpr uint8_t IDX1_8[16] = {1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7};
static constexpr uint8_t IDX0_16[32] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15};
static constexpr uint8_t IDX1_16[32] = {1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 15};

static inline uint32_t get_idx0(uint32_t s, uint32_t o) {
    if (s == 16) return IDX0_16[o];
    if (s == 8) return IDX0_8[o];
    if (s == 4) return IDX0_4[o];
    return IDX0_2[o];
}
static inline uint32_t get_idx1(uint32_t s, uint32_t o) {
    if (s == 16) return IDX1_16[o];
    if (s == 8) return IDX1_8[o];
    if (s == 4) return IDX1_4[o];
    return IDX1_2[o];
}

void kernel_main() {
    const uint32_t u_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t start_p = get_arg_val<uint32_t>(0);
    const uint32_t num_p = get_arg_val<uint32_t>(1);

    constexpr uint32_t S = get_compile_time_arg_val(0);
    constexpr uint32_t N_CT = get_compile_time_arg_val(1);
    constexpr uint32_t S2 = S * 2u;
    constexpr uint32_t ROW_BYTES = N_CT * 64u;
    constexpr uint32_t BLK_BYTES = N_CT * 2048u;

    constexpr auto u_args = TensorAccessorArgs<2>();
    constexpr auto in_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    const auto s_u = TensorAccessor(u_args, u_addr, 2048);
    const auto s_in = TensorAccessor(in_args, in_addr, ROW_BYTES);

    // Preload 1 tile of U_S (32x32) once into cb 0
    cb_reserve_back(0, 1);
    noc_async_read_tile(0, s_u, get_write_ptr(0));
    noc_async_read_barrier();
    cb_push_back(0, 1);

    // Zero all 8*N_CT tiles of cb 1 once so rows S..31 are always 0.0
    {
        const uint32_t base = get_write_ptr(1);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
        const uint32_t n_words = (8u * BLK_BYTES) >> 2;
        for (uint32_t w = 0; w < n_words; ++w) {
            z[w] = 0u;
        }
    }

    for (uint32_t i = 0; i < num_p; ++i) {
        const uint32_t p = start_p + i;
        const uint32_t b_idx = p / (S2 * S2);
        const uint32_t rem = p - b_idx * (S2 * S2);
        const uint32_t od = rem / S2;
        const uint32_t oh = rem - od * S2;
        const uint32_t id0 = get_idx0(S, od);
        const uint32_t id1 = get_idx1(S, od);
        const uint32_t ih0 = get_idx0(S, oh);
        const uint32_t ih1 = get_idx1(S, oh);
        const uint32_t b_base = b_idx * (S * S * S);

        const uint32_t base0 = b_base + (id0 * S + ih0) * S;
        const uint32_t base1 = b_base + (id0 * S + ih1) * S;
        const uint32_t base2 = b_base + (id1 * S + ih0) * S;
        const uint32_t base3 = b_base + (id1 * S + ih1) * S;

        cb_reserve_back(1, 4u * N_CT);
        const uint32_t l1_base = get_write_ptr(1);
        const uint32_t bases[4] = {base0, base1, base2, base3};
        for (uint32_t q = 0; q < 4u; ++q) {
            uint32_t dst = l1_base + q * BLK_BYTES;
            const uint32_t row0 = bases[q];
            for (uint32_t w = 0; w < S; ++w) {
                noc_async_read_page(row0 + w, s_in, dst);
                dst += ROW_BYTES;
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, 4u * N_CT);
    }
}
"""

_TRI_UP_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tilize.h"
#include "api/compute/untilize.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"

static constexpr uint32_t W0_2[4] = {0x3f800000u, 0x3f2aaaabu, 0x3eaaaaabu, 0x3f800000u};
static constexpr uint32_t W1_2[4] = {0x00000000u, 0x3eaaaaabu, 0x3f2aaaabu, 0x00000000u};
static constexpr uint32_t W0_4[8] = {0x3f800000u, 0x3f124925u, 0x3e124925u, 0x3f36db6eu, 0x3e924925u, 0x3f5b6db7u, 0x3edb6db7u, 0x3f800000u};
static constexpr uint32_t W1_4[8] = {0x00000000u, 0x3edb6db7u, 0x3f5b6db7u, 0x3e924925u, 0x3f36db6eu, 0x3e124925u, 0x3f124925u, 0x00000000u};
static constexpr uint32_t W0_8[16] = {0x3f800000u, 0x3f088889u, 0x3d888889u, 0x3f19999au, 0x3e088889u, 0x3f2aaaabu, 0x3e4ccccdu, 0x3f3bbbbcu, 0x3e888889u, 0x3f4ccccdu, 0x3eaaaaabu, 0x3f5ddddeu, 0x3ecccccdu, 0x3f6eeeefu, 0x3eeeeeefu, 0x3f800000u};
static constexpr uint32_t W1_8[16] = {0x00000000u, 0x3eeeeeefu, 0x3f6eeeefu, 0x3ecccccdu, 0x3f5ddddeu, 0x3eaaaaabu, 0x3f4ccccdu, 0x3e888889u, 0x3f3bbbbcu, 0x3e4ccccdu, 0x3f2aaaabu, 0x3e088889u, 0x3f19999au, 0x3d888889u, 0x3f088889u, 0x00000000u};
static constexpr uint32_t W0_16[32] = {0x3f800000u, 0x3f042108u, 0x3d042108u, 0x3f0c6319u, 0x3d842108u, 0x3f14a529u, 0x3dc6318cu, 0x3f1ce73au, 0x3e042108u, 0x3f25294au, 0x3e25294au, 0x3f2d6b5bu, 0x3e46318cu, 0x3f35ad6bu, 0x3e6739ceu, 0x3f3def7cu, 0x3e842108u, 0x3f46318cu, 0x3e94a529u, 0x3f4e739du, 0x3ea5294au, 0x3f56b5adu, 0x3eb5ad6bu, 0x3f5ef7beu, 0x3ec6318cu, 0x3f6739ceu, 0x3ed6b5adu, 0x3f6f7bdfu, 0x3ee739ceu, 0x3f77bdefu, 0x3ef7bdefu, 0x3f800000u};
static constexpr uint32_t W1_16[32] = {0x00000000u, 0x3ef7bdefu, 0x3f77bdefu, 0x3ee739ceu, 0x3f6f7bdfu, 0x3ed6b5adu, 0x3f6739ceu, 0x3ec6318cu, 0x3f5ef7beu, 0x3eb5ad6bu, 0x3f56b5adu, 0x3ea5294au, 0x3f4e739du, 0x3e94a529u, 0x3f46318cu, 0x3e842108u, 0x3f3def7cu, 0x3e6739ceu, 0x3f35ad6bu, 0x3e46318cu, 0x3f2d6b5bu, 0x3e25294au, 0x3f25294au, 0x3e042108u, 0x3f1ce73au, 0x3dc6318cu, 0x3f14a529u, 0x3d842108u, 0x3f0c6319u, 0x3d042108u, 0x3f042108u, 0x00000000u};

static inline uint32_t get_w0(uint32_t s, uint32_t o) {
    if (s == 16) return W0_16[o];
    if (s == 8) return W0_8[o];
    if (s == 4) return W0_4[o];
    return W0_2[o];
}
static inline uint32_t get_w1(uint32_t s, uint32_t o) {
    if (s == 16) return W1_16[o];
    if (s == 8) return W1_8[o];
    if (s == 4) return W1_4[o];
    return W1_2[o];
}

void kernel_main() {
    const uint32_t start_p = get_arg_val<uint32_t>(0);
    const uint32_t num_p = get_arg_val<uint32_t>(1);

    constexpr uint32_t S = get_compile_time_arg_val(0);
    constexpr uint32_t N_CT = get_compile_time_arg_val(1);
    constexpr uint32_t RET_TILE = get_compile_time_arg_val(2);
    constexpr uint32_t S2 = S * 2u;

    compute_kernel_hw_startup(1, 2);
    cb_wait_front(0, 1);

    for (uint32_t i = 0; i < num_p; ++i) {
        const uint32_t p = start_p + i;
        const uint32_t b_idx = p / (S2 * S2);
        const uint32_t rem = p - b_idx * (S2 * S2);
        const uint32_t od = rem / S2;
        const uint32_t oh = rem - od * S2;
        const uint32_t wh0 = get_w0(S, oh);
        const uint32_t wh1 = get_w1(S, oh);
        const uint32_t wd0 = get_w0(S, od);
        const uint32_t wd1 = get_w1(S, od);

        // Step 1: Tilize 4 blocks of N_CT tiles from cb 1 -> cb 2
        cb_wait_front(1, 4u * N_CT);
        cb_reserve_back(2, 4u * N_CT);
        tilize_init(1, N_CT, 2);
        for (uint32_t q = 0; q < 4u; ++q) {
            tilize_block(1, N_CT, 2);
            cb_pop_front(1, N_CT);
            cb_push_back(2, N_CT);
        }
        tilize_uninit(1, 2);

        // Step 2: Bilinear (D, H) across each column tile ct in 0..N_CT-1 -> cb 3
        cb_wait_front(2, 4u * N_CT);
        cb_reserve_back(3, N_CT);
        copy_tile_to_dst_init_short(2);
        binop_with_scalar_tile_init();
        add_binary_tile_init();
        for (uint32_t ct = 0; ct < N_CT; ++ct) {
            tile_regs_acquire();
            copy_tile(2, ct, 0);
            mul_unary_tile(0, wh0);
            copy_tile(2, N_CT + ct, 1);
            mul_unary_tile(1, wh1);
            add_binary_tile(0, 1, 0);
            mul_unary_tile(0, wd0);

            copy_tile(2, 2u * N_CT + ct, 1);
            mul_unary_tile(1, wh0);
            copy_tile(2, 3u * N_CT + ct, 2);
            mul_unary_tile(2, wh1);
            add_binary_tile(1, 2, 1);
            mul_unary_tile(1, wd1);

            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 3);
            tile_regs_release();
        }
        cb_pop_front(2, 4u * N_CT);
        cb_push_back(3, N_CT);

        // Step 3: U_S @ mid -> cb_mm_out (cb 16 if RET_TILE else cb 4)
        constexpr uint32_t mm_out_cb = RET_TILE ? 16u : 4u;
        cb_wait_front(3, N_CT);
        cb_reserve_back(mm_out_cb, N_CT);
        mm_init_short(0, 3);
        for (uint32_t ct = 0; ct < N_CT; ++ct) {
            tile_regs_acquire();
            matmul_tiles(0, 3, 0, ct, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, mm_out_cb);
            tile_regs_release();
        }
        cb_pop_front(3, N_CT);
        cb_push_back(mm_out_cb, N_CT);

        // Step 4: If ROW_MAJOR output, untilize cb 4 -> cb 16
        if constexpr (RET_TILE == 0) {
            cb_wait_front(4, N_CT);
            cb_reserve_back(16, N_CT);
            untilize_init(4);
            untilize_block(4, N_CT, 16);
            untilize_uninit(4);
            cb_pop_front(4, N_CT);
            cb_push_back(16, N_CT);
        }
    }
    cb_pop_front(0, 1);
}
"""

_TRI_UP_WRITER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_p = get_arg_val<uint32_t>(0);
    const uint32_t num_p = get_arg_val<uint32_t>(1);

    constexpr uint32_t S = get_compile_time_arg_val(0);
    constexpr uint32_t N_CT = get_compile_time_arg_val(1);
    constexpr uint32_t RET_TILE = get_compile_time_arg_val(2);
    constexpr uint32_t S2 = S * 2u;
    constexpr uint32_t ROW_BYTES = N_CT * 64u;

    constexpr auto out_args = TensorAccessorArgs<3>();
    const auto s_out = TensorAccessor(out_args, out_addr, RET_TILE ? 2048u : ROW_BYTES);

    for (uint32_t i = 0; i < num_p; ++i) {
        const uint32_t p = start_p + i;
        cb_wait_front(16, N_CT);
        const uint32_t l1 = get_read_ptr(16);
        if constexpr (RET_TILE != 0) {
            for (uint32_t ct = 0; ct < N_CT; ++ct) {
                noc_async_write_tile(p * N_CT + ct, s_out, l1 + ct * 2048u);
            }
        } else {
            const uint32_t row0 = p * S2;
            for (uint32_t w = 0; w < S2; ++w) {
                noc_async_write_page(row0 + w, s_out, l1 + w * ROW_BYTES);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(16, N_CT);
    }
    noc_async_write_barrier();
}
"""


def _ensure_tri_up_kernels() -> tuple[str, str, str]:
    base = Path.home() / ".cache" / "tt-cryo" / "kernels"
    kdir = base / f"blush_tri_up_{_TRI_UP_KERNEL_VERSION}"
    kdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in (
        ("reader.cpp", _TRI_UP_READER_SRC),
        ("compute.cpp", _TRI_UP_COMPUTE_SRC),
        ("writer.cpp", _TRI_UP_WRITER_SRC),
    ):
        fp = kdir / name
        if not fp.exists() or fp.read_text(encoding="utf-8") != content:
            fp.write_text(content, encoding="utf-8")
        paths.append(str(fp))
    return paths[0], paths[1], paths[2]


def _ensure_up_add_kernels() -> tuple[str, str, str]:
    base = Path.home() / ".cache" / "tt-cryo" / "kernels"
    kdir = base / f"blush_up_add_{_UP_ADD_KERNEL_VERSION}"
    kdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, body in zip(
        ("reader.cpp", "compute.cpp", "writer.cpp"),
        (_UP_ADD_READER_SRC, _UP_ADD_COMPUTE_SRC, _UP_ADD_WRITER_SRC),
    ):
        fp = kdir / name
        if not fp.exists() or fp.read_text() != body:
            fp.write_text(body)
        paths.append(str(fp))
    return paths[0], paths[1], paths[2]


def _ensure_mp3d_tile_kernels() -> tuple[str, str, str]:
    base = Path.home() / ".cache" / "tt-cryo" / "kernels"
    kdir = base / f"blush_mp3d_tile_{_MP3D_KERNEL_VERSION}"
    kdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, body in zip(
        ("reader.cpp", "compute.cpp", "writer.cpp"),
        (_MP3D_TILE_READER_SRC, _MP3D_TILE_COMPUTE_SRC, _MP3D_TILE_WRITER_SRC),
    ):
        fp = kdir / name
        if not fp.exists() or fp.read_text() != body:
            fp.write_text(body)
        paths.append(str(fp))
    return paths[0], paths[1], paths[2]


_S64_IO_KERNEL_VERSION = "v1"

_UNPACK_S64_IN_READER_SRC = r"""#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    constexpr auto in_args = TensorAccessorArgs<0>();
    const auto s_in = TensorAccessor(in_args, in_addr, 1024);
    constexpr uint32_t cb_tmp = 0;

    const uint32_t first_page = get_arg_val<uint32_t>(0);
    const uint32_t n_pages = get_arg_val<uint32_t>(1);

    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_addr);
    for (uint32_t i = 0; i < n_pages; ++i) {
        cb_reserve_back(cb_tmp, 1);
        const uint32_t scratch = get_write_ptr(cb_tmp);
        noc_async_read_page(first_page + i, s_in, scratch);
        noc_async_read_barrier();
        const volatile tt_l1_ptr uint32_t* src32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch);
        for (uint32_t r = 0; r < 256; ++r) {
            dst[r * 4] = src32[r];
        }
        dst += 256 * 4;
        cb_push_back(cb_tmp, 1);
        cb_pop_front(cb_tmp, 1);
    }
}
"""

_PACK_OUT_2CH_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args  = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    const uint32_t in_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t base_page = get_common_arg_val<uint32_t>(2);
    const uint32_t first_grp = get_arg_val<uint32_t>(0);
    const uint32_t num_grps  = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in  = 0;
    constexpr uint32_t cb_out = 1;
    const uint32_t tile_bytes = get_tile_size(cb_in);
    constexpr uint32_t page_bytes = 512;
    const auto s_in  = TensorAccessor(in_args, in_addr, tile_bytes);
    const auto s_out = TensorAccessor(out_args, out_addr, page_bytes);

    for (uint32_t g = 0; g < num_grps; ++g) {
        const uint32_t grp = first_grp + g;
        const uint32_t t0 = grp * 8;

        cb_reserve_back(cb_in, 8);
        uint32_t wp = get_write_ptr(cb_in);
        for (uint32_t ti = 0; ti < 8; ++ti) {
            noc_async_read_tile(t0 + ti, s_in, wp + ti * tile_bytes);
        }
        noc_async_read_barrier();

        cb_reserve_back(cb_out, 2);
        const uint32_t op0 = get_write_ptr(cb_out);
        const uint32_t op1 = op0 + page_bytes;
        volatile tt_l1_ptr uint16_t* dst0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(op0);
        volatile tt_l1_ptr uint16_t* dst1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(op1);

        for (uint32_t ti = 0; ti < 8; ++ti) {
            const volatile tt_l1_ptr uint16_t* tp =
                reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wp + ti * tile_bytes);
            const uint32_t base_v = ti * 32;
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t o0 = r * 16;
                dst0[base_v + r]      = tp[o0];
                dst1[base_v + r]      = tp[o0 + 1];
                dst0[base_v + 16 + r] = tp[512 + o0];
                dst1[base_v + 16 + r] = tp[512 + o0 + 1];
            }
        }
        cb_push_back(cb_in, 8);
        cb_pop_front(cb_in, 8);

        const uint32_t p0 = base_page + grp * 2;
        noc_async_write_page(p0, s_out, op0);
        noc_async_write_page(p0 + 1, s_out, op1);
        noc_async_writes_flushed();
        cb_push_back(cb_out, 2);
        cb_pop_front(cb_out, 2);
    }
    noc_async_write_barrier();
}
"""


def _ensure_s64_io_kernels() -> tuple[str, str]:
    base = Path.home() / ".cache" / "tt-cryo" / "kernels"
    out: list[str] = []
    for sub, body in (
        (f"blush_unpack_s64_in_{_S64_IO_KERNEL_VERSION}", _UNPACK_S64_IN_READER_SRC),
        (f"blush_pack_out_2ch_{_S64_IO_KERNEL_VERSION}", _PACK_OUT_2CH_READER_SRC),
    ):
        kdir = base / sub
        kdir.mkdir(parents=True, exist_ok=True)
        fp = kdir / "reader.cpp"
        if not fp.exists() or fp.read_text() != body:
            fp.write_text(body)
        out.append(str(fp))
    return out[0], out[1]


def _ensure_s64_fused_kernels() -> tuple[tuple[str, str, str], tuple[str, str, str], tuple[str, str, str]]:
    base = Path.home() / ".cache" / "tt-cryo" / "kernels"
    out = []
    for sub, srcs in (
        (f"blush_dsa_stats_{_S64_FUSED_KERNEL_VERSION}", (_DSA_STATS_READER_SRC, _DSA_STATS_COMPUTE_SRC, _DSA_STATS_WRITER_SRC)),
        (f"blush_stats_fin_{_S64_FUSED_KERNEL_VERSION}", (_STATS_FIN_READER_SRC, _STATS_FIN_COMPUTE_SRC, _STATS_FIN_WRITER_SRC)),
        (f"blush_aff_silu_{_S64_FUSED_KERNEL_VERSION}", (_AFF_SILU_READER_SRC, _AFF_SILU_COMPUTE_SRC, _AFF_SILU_WRITER_SRC)),
    ):
        kdir = base / sub
        kdir.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, body in zip(("reader.cpp", "compute.cpp", "writer.cpp"), srcs):
            fp = kdir / name
            if not fp.exists() or fp.read_text() != body:
                fp.write_text(body)
            paths.append(str(fp))
        out.append((paths[0], paths[1], paths[2]))
    return out[0], out[1], out[2]


@dataclass
class _TTConvNormAct:
    in_ch: int
    out_ch: int
    in_pad: int
    out_pad: int
    spatial: int
    t_blk: int
    c_in_blk: int
    c_out_blk: int
    h_blk: int
    w_blk: int
    weight: Any
    bias: Any
    gamma: Any
    beta: Any
    beta_b2: Any = None
    beta_b4: Any = None
    beta_b8: Any = None
    conv2d_w: Any = None
    conv2d_b: Any = None
    conv2d_cfg: Any = None
    conv2d_ckc: Any = None
    conv2d_in_ch: int = 0
    conv2d_chunk_d: int = 0
    conv2d_in_shard_spec: Any = None
    out_ch_offset: int = 0
    conv2d_packed16: bool = False
    conv2d_cfg_presharded: Any = None
    w_im2col: Any = None
    gamma_f32: Any = None
    beta_f32: Any = None


class BlushUNetTTNN:
    """Tenstorrent Blackhole (ttnn) implementation of RELION-5 Blush 3D U-Net."""

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        device: Any,
        block_size: int = BLUSH_BLOCK_SIZE,
        voxel_size: float = BLUSH_VOXEL_SIZE,
        depth: int = BLUSH_DEPTH,
        width: int = BLUSH_WIDTH,
    ) -> None:
        import ttnn

        self.ttnn = ttnn
        self.device = device
        self.block_size = int(block_size)
        self.voxel_size = float(voxel_size)
        self.depth = int(depth)
        self.width = int(width)
        self.grid = device.compute_with_storage_grid_size()
        self.ckc = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi3,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.ckc_hifi2 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.ckc_hifi2_bf16 = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self.ckc_lofi = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            fp32_dest_acc_en=False,
            packer_l1_acc=True,
        )
        self._cg = ttnn.CoreGrid(y=int(self.grid.y), x=int(self.grid.x))
        self._eye32 = ttnn.from_torch(
            torch.eye(CHANNEL_ALIGN, dtype=torch.bfloat16).reshape(1, 1, CHANNEL_ALIGN, CHANNEL_ALIGN).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

        self._allocations: list[Any] = [self._eye32]
        self._zero_slices: dict[tuple[int, int], Any] = {}
        self._use_max_pool2d = True
        self._use_add_skip_merge = (
            self.width < CHANNEL_ALIGN and 2 * self.width == CHANNEL_ALIGN and self.block_size >= 64
        )
        self._multi_cq: bool = has_multi_cq(device)
        self._traces: dict[int, tuple[Any, Any, Any]] = {}
        self._traces_2cq: dict[int, tuple[tuple[int, int], tuple[Any, Any], tuple[Any, Any]]] = {}
        self._trace_failed: set[int] = set()
        self._out_hosts: dict[int, tuple[torch.Tensor, Any]] = {}
        self._out_hosts_2cq: dict[int, list[tuple[torch.Tensor, Any]]] = {}
        self._unpack_in_path, self._pack_out_path = _ensure_s64_io_kernels()
        self._dsa_paths = _ensure_dsa_kernels()
        self._dsa_stats_paths, self._stats_fin_paths, self._aff_silu_paths = _ensure_s64_fused_kernels()
        self._mp3d_tile_paths = _ensure_mp3d_tile_kernels()
        self._up_add_paths = _ensure_up_add_kernels()
        self._tri_up_paths = _ensure_tri_up_kernels()
        self._s23_paths = ensure_stage23_kernels()
        self._ps_bat_cache: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._up_w_mats_small: dict[int, Any] = {}
        for _s_small in (2, 4, 8, 16):
            _u_small = torch.zeros((32, 32), dtype=torch.bfloat16)
            _u_small[: 2 * _s_small, :_s_small] = _trilinear_1d_matrix(_s_small).to(torch.bfloat16)
            _u_tt = ttnn.from_torch(
                _u_small.reshape(1, 1, 32, 32),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            self._up_w_mats_small[_s_small] = _u_tt
            self._allocations.append(_u_tt)
        u_mat = torch.zeros((64, 32), dtype=torch.float32)
        for _o in range(64):
            if _o == 0:
                u_mat[0, 0] = 1.0
            elif _o == 63:
                u_mat[63, 31] = 1.0
            else:
                _num = _o * 31
                _i0 = _num // 63
                _a = (_num % 63) / 63.0
                u_mat[_o, _i0] = 1.0 - _a
                u_mat[_o, _i0 + 1] = _a
        self._up_w_mat_32_64 = ttnn.from_torch(
            u_mat.reshape(1, 1, 64, 32).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        self._c0_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        self._f32_norm_cache: dict[int, tuple[Any, Any]] = {}
        try:
            device.enable_program_cache()
        except Exception:
            pass

        # Precompute 1D trilinear align_corners=True matrices for upsampling
        self._up_mats_t: dict[int, Any] = {}
        self._up_mat32_w: dict[int, Any] = {}
        self._up_a1_32: Any = None
        self._up_a2_32: Any = None
        spatial = self.block_size
        for _ in range(self.depth):
            spatial //= 2
            mat = _trilinear_1d_matrix(spatial)
            mat_t = mat.T.reshape(1, 1, spatial, 2 * spatial).contiguous()
            t_mat = ttnn.from_torch(mat_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
            self._up_mats_t[spatial] = t_mat
            self._allocations.append(t_mat)
            if spatial == 32:
                # 100% tile-aligned trilinear 32->64: W-axis matmul + exact align_corners=True H/D interp
                for bs in (1, 2):
                    mw = ttnn.from_torch(
                        mat.reshape(1, 1, 64, 32).repeat(1, bs * 1024, 1, 1).contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                    )
                    self._up_mat32_w[bs] = mw
                    self._allocations.append(mw)
                k_idx = torch.arange(31, dtype=torch.float32)
                a1 = ((31.0 - k_idx) / 63.0).reshape(1, 31, 1, 1).to(torch.bfloat16).contiguous()
                a2 = ((62.0 - k_idx) / 63.0).reshape(1, 31, 1, 1).to(torch.bfloat16).contiguous()
                self._up_a1_32 = ttnn.from_torch(a1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                self._up_a2_32 = ttnn.from_torch(a2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                self._allocations.extend([self._up_a1_32, self._up_a2_32])

        # Precompute valid-row masks for any spatial volume N_vox = s^3 not divisible by 32 (e.g. 2^3 = 8)
        self._vox_masks: dict[int, Any] = {}
        s = self.block_size
        for _ in range(self.depth + 1):
            nvox = s * s * s
            if nvox % 32 != 0:
                m = torch.ones((1, 1, nvox, 1), dtype=torch.float32)
                t_m = ttnn.from_torch(m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                self._vox_masks[nvox] = t_m
                self._allocations.append(t_m)
            s //= 2

        # Upload all DoubleConv blocks
        self.inc = self._load_double_conv(state_dict, "inc.double_conv", self.block_size)
        self.down: list[tuple[_TTConvNormAct, _TTConvNormAct]] = []
        s = self.block_size
        for i in range(self.depth):
            s //= 2
            self.down.append(self._load_double_conv(state_dict, f"down.{i}.double_conv", s))

        self.up: list[tuple[_TTConvNormAct, _TTConvNormAct]] = []
        for i in range(self.depth):
            s *= 2
            # Place up[depth-2].conv2 valid channels into [16:32] so the final s=64 skip merge
            # is a single TILE ttnn.add(skip, up_h) instead of 5D ROW_MAJOR slice+slice+concat.
            out2_offset = self.width if (self._use_add_skip_merge and i == self.depth - 2) else 0
            self.up.append(
                self._load_double_conv(state_dict, f"up.{i}.conv.double_conv", s, out2_ch_offset=out2_offset)
            )

        # Upload outc (1x1x1 conv: 16 -> 2) as padded (32, 32) linear weights in TILE_LAYOUT
        w_out = state_dict["outc.weight"].detach().float().reshape(2, self.width)  # (2, 16)
        b_out = state_dict["outc.bias"].detach().float()  # (2,)
        w_pad = torch.zeros((CHANNEL_ALIGN, CHANNEL_ALIGN), dtype=torch.float32)
        w_pad[:2, : self.width] = w_out
        b_pad = torch.zeros((1, CHANNEL_ALIGN), dtype=torch.float32)
        b_pad[0, :2] = b_out
        self._outc_w = ttnn.from_torch(w_pad.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        self._outc_b = ttnn.from_torch(b_pad.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        self._allocations.extend([self._outc_w, self._outc_b])

        self._outc_w_p16: Any = None
        self._outc_b_p16: Any = None
        self._s64_sh_info: dict[str, Any] | None = None
        if self.block_size == 64 and self.width == 16 and self._use_add_skip_merge:
            w_bd = torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16)
            w_bd[0, 0, 0:16, 0:2] = w_out.T.to(torch.bfloat16)
            w_bd[0, 0, 16:32, 16:18] = w_out.T.to(torch.bfloat16)
            b_bd = torch.zeros((1, 1, 1, 32), dtype=torch.bfloat16)
            b_bd[0, 0, 0, 0:2] = b_out.to(torch.bfloat16)
            b_bd[0, 0, 0, 16:18] = b_out.to(torch.bfloat16)
            self._outc_w_p16 = ttnn.from_torch(w_bd.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._outc_b_p16 = ttnn.from_torch(b_bd.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._allocations.extend([self._outc_w_p16, self._outc_b_p16])
            s64_layers = [self.inc[0], self.inc[1], self.up[self.depth - 1][0], self.up[self.depth - 1][1]]
            specs = [ly.conv2d_in_shard_spec for ly in s64_layers]
            if all(sp is not None for sp in specs) and all(ly.conv2d_packed16 for ly in s64_layers):
                s_grid, s_h, s_orient = specs[0]
                if all(sp[1] == s_h and sp[2] == s_orient for sp in specs) and (s_h % 64 == 0):
                    cores = ttnn.corerange_to_cores(s_grid, row_wise=True)
                    ncores = len(cores)
                    shard_rt = s_h // 32
                    p_per_core = shard_rt // 2
                    n_ptiles = (2 * ncores + 31) // 32
                    z_pt = torch.zeros((1, 1, 32, n_ptiles * 32), dtype=torch.float32)
                    ps1 = ttnn.from_torch(z_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ps2 = ttnn.from_torch(z_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    self._allocations.extend([ps1, ps2])
                    y_mcfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(s_grid, [p_per_core * 32, 32], s_orient))
                    act_mcfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(s_grid, [shard_rt * 32, 32], s_orient))
                    act16_mcfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(s_grid, [shard_rt * 32, 16], s_orient))
                    rt_dsa, rt_aff, rt_inc1, rt_up, rt_up4 = [], [], [], [], []
                    for cid, c in enumerate(cores):
                        r0 = cid * shard_rt
                        ps = cid * p_per_core
                        np_c = min(p_per_core, max(0, 4096 - ps))
                        rt_dsa.append((c, [r0, np_c, cid]))
                        rt_aff.append((c, [np_c]))
                        rt_inc1.append((c, [np_c, ps]))
                        rt_up.append((c, [ps, np_c]))
                        rt_up4.append((c, [np_c, ps]))
                    grid_all = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.grid.x - 1, self.grid.y - 1))})
                    all_cores = ttnn.corerange_to_cores(grid_all, row_wise=True)
                    nc_all = len(all_cores)
                    rt_mp = []
                    cur_t = 0
                    for cid, c in enumerate(all_cores):
                        cnt = 1024 // nc_all + (1 if cid < (1024 % nc_all) else 0)
                        rt_mp.append((c, [cur_t, cnt]))
                        cur_t += cnt
                    self._s64_sh_info = {
                        "grid": s_grid, "ncores": ncores, "shard_rt": shard_rt, "p_per_core": p_per_core,
                        "n_ptiles": n_ptiles, "ps1": ps1, "ps2": ps2, "y_mcfg": y_mcfg, "act_mcfg": act_mcfg, "act16_mcfg": act16_mcfg,
                        "rt_dsa": rt_dsa, "rt_aff": rt_aff, "rt_inc1": rt_inc1, "rt_up": rt_up, "rt_up4": rt_up4,
                        "grid_all": grid_all, "rt_mp": rt_mp,
                    }

    def _load_conv_norm_act(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        idx: int,
        spatial: int,
        out_ch_offset: int = 0,
    ) -> _TTConvNormAct:
        ttnn = self.ttnn
        w = state_dict[f"{prefix}.conv{idx}.weight"].detach().float()  # (Cout, Cin, 3, 3, 3)
        b = state_dict[f"{prefix}.conv{idx}.bias"].detach().float()  # (Cout,)
        g = state_dict[f"{prefix}.norm{idx}.weight"].detach().float()  # (Cout,)
        beta = state_dict[f"{prefix}.norm{idx}.bias"].detach().float()  # (Cout,)

        out_ch, in_ch = int(w.shape[0]), int(w.shape[1])
        in_pad = align_channels(in_ch)
        out_pad = align_channels(out_ch + out_ch_offset)

        if out_pad > out_ch or in_pad > in_ch or out_ch_offset > 0:
            w_p = torch.zeros((out_pad, in_pad, 3, 3, 3), dtype=torch.float32)
            w_p[out_ch_offset : out_ch_offset + out_ch, :in_ch] = w
            w = w_p
        if out_pad > out_ch or out_ch_offset > 0:
            b_p = torch.zeros((out_pad,), dtype=torch.float32)
            b_p[out_ch_offset : out_ch_offset + out_ch] = b
            b = b_p
            # Zero gamma/beta on padded channels ensures silu(0) == 0 cleanly
            g_p = torch.zeros((out_pad,), dtype=torch.float32)
            g_p[out_ch_offset : out_ch_offset + out_ch] = g
            g = g_p
            beta_p = torch.zeros((out_pad,), dtype=torch.float32)
            beta_p[out_ch_offset : out_ch_offset + out_ch] = beta
            beta = beta_p

        t_blk, h_blk, w_blk, c_in_blk, c_out_blk = _conv3d_block_dims(in_pad, out_pad, spatial, spatial, spatial)
        w_host = ttnn.from_torch(w.contiguous(), dtype=ttnn.bfloat16)
        w_tt = ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=w_host,
            C_in_block=c_in_blk,
            alignment=CHANNEL_ALIGN,
            device=self.device,
        )
        b_tt = ttnn.from_torch(
            b.reshape(1, out_pad).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        g_tt = ttnn.from_torch(
            g.reshape(1, 1, 1, out_pad).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        beta_tt = ttnn.from_torch(
            beta.reshape(1, 1, 1, out_pad).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        beta_b2_tt = ttnn.from_torch(
            beta.reshape(1, 1, 1, out_pad).repeat(2, 1, 1, 1).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        beta_b4_tt = ttnn.from_torch(
            beta.reshape(1, 1, 1, out_pad).repeat(4, 1, 1, 1).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        beta_b8_tt = ttnn.from_torch(
            beta.reshape(1, 1, 1, out_pad).repeat(8, 1, 1, 1).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        self._allocations.extend([w_tt, b_tt, g_tt, beta_tt, beta_b2_tt, beta_b4_tt, beta_b8_tt])

        gamma_f32_tt = ttnn.from_torch(
            g.reshape(1, 1, 1, out_pad).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        beta_f32_tt = ttnn.from_torch(
            beta.reshape(1, 1, 1, out_pad).contiguous(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._allocations.extend([gamma_f32_tt, beta_f32_tt])

        # Stage 2: im2col + bfloat8_b matmul weights for s in (2, 4)
        w_im2col = None
        if spatial in (2, 4) and self.block_size == 64:
            w_col = w.permute(2, 3, 4, 1, 0).reshape(27 * in_pad, out_pad).contiguous()
            w_im2col = ttnn.from_torch(
                w_col,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._allocations.append(w_im2col)

        # Prepare HEIGHT_SHARDED bfloat8_b conv2d for s in (64, 32, 16, 8)
        c2_w = c2_b = c2_cfg = c2_ckc = None
        c2_in_ch = 0
        c2_chunk_d = 0
        c2_packed16 = False
        c2_in_shard_spec = None
        if spatial in (64, 32, 16, 8) and ((spatial == 8 and out_pad <= 128) or (spatial != 8 and out_pad <= 64)) and self.block_size == 64:
            c2_in_ch = in_ch if (spatial == 64 and in_ch in (2, 16)) else in_pad
            c2_packed16 = (spatial in (32, 64) and out_ch <= 16 and out_pad == 32)
            c2_chunk_d = {64: 64, 32: 256, 16: 128, 8: 64}[spatial]
            w_src = w[:, :c2_in_ch, :, :, :]
            if c2_packed16:
                w_act = w_src[out_ch_offset : out_ch_offset + 16]
                w_2d = torch.zeros((64, c2_in_ch, 3, 3), dtype=torch.bfloat16)
                w_2d[0:16] = w_act[:, :, 1].to(torch.bfloat16)
                w_2d[16:32] = w_act[:, :, 2].to(torch.bfloat16)
                w_2d[32:48] = w_act[:, :, 0].to(torch.bfloat16)
                c2_out_ch = 64
                b_h = None
            else:
                w_2d = torch.cat([w_src[:, :, 0], w_src[:, :, 1], w_src[:, :, 2]], dim=0).to(torch.bfloat16).contiguous()
                c2_out_ch = 3 * out_pad
                b_2d = torch.cat([torch.zeros(out_pad), b, torch.zeros(out_pad)], dim=0).reshape(1, 1, 1, 3 * out_pad).to(torch.bfloat16).contiguous()
                b_h = ttnn.from_torch(b_2d, dtype=ttnn.bfloat16)
            c2_ckc = ttnn.init_device_compute_kernel_config(
                self.device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                packer_l1_acc=True,
            )
            c2_cfg = ttnn.Conv2dConfig(
                weights_dtype=ttnn.bfloat8_b,
                shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                act_block_h_override=256 if (spatial == 64 or (spatial == 32 and c2_in_ch < 64)) else (128 if (spatial == 32 and c2_in_ch >= 64) else (32 if spatial == 8 else 64)),
                deallocate_activation=True,
                reallocate_halo_output=False,
                enable_act_double_buffer=True,
                enable_weights_double_buffer=not (spatial == 32 and c2_in_ch >= 64),
                reshard_if_not_optimal=True,
            )
            in_lay = ttnn.ROW_MAJOR_LAYOUT if (spatial == 64 and c2_in_ch in (2, 16)) else ttnn.TILE_LAYOUT
            dummy_mem = ttnn.L1_MEMORY_CONFIG
            dummy_x = ttnn.from_torch(
                torch.zeros((1, 1, c2_chunk_d * spatial * spatial, c2_in_ch), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=in_lay,
                device=self.device,
                memory_config=dummy_mem,
            )
            w_h = ttnn.from_torch(w_2d, dtype=ttnn.bfloat16)
            dummy_o, _, (c2_w, c2_b) = ttnn.conv2d(
                input_tensor=dummy_x,
                weight_tensor=w_h,
                bias_tensor=b_h,
                device=self.device,
                in_channels=c2_in_ch,
                out_channels=c2_out_ch,
                batch_size=c2_chunk_d,
                input_height=spatial,
                input_width=spatial,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                conv_config=c2_cfg,
                compute_config=c2_ckc,
                return_output_dim=True,
                return_weights_and_bias=True,
            )
            c2_cfg_presharded = None
            if spatial == 64:
                try:
                    ospec = dummy_o.memory_config().shard_spec
                    if ospec is not None and (int(ospec.shape[0]) % 256 == 0):
                        c2_in_shard_spec = (ospec.grid, int(ospec.shape[0]), ospec.orientation)
                        c2_cfg_presharded = ttnn.Conv2dConfig(
                            weights_dtype=ttnn.bfloat8_b,
                            shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                            act_block_h_override=256,
                            deallocate_activation=True,
                            reallocate_halo_output=False,
                            enable_act_double_buffer=True,
                            enable_weights_double_buffer=True,
                            reshard_if_not_optimal=False,
                        )
                except Exception:
                    c2_in_shard_spec = None
            ttnn.deallocate(dummy_o)
            self._allocations.append(c2_w)
            if c2_b is not None:
                self._allocations.append(c2_b)
            for zs_b in ((1,) if (spatial == 64 and not c2_packed16) else ()):
                zs_key = (spatial, out_pad, zs_b)
                if zs_key not in self._zero_slices:
                    zs = ttnn.from_torch(
                        torch.zeros((zs_b, 1, spatial * spatial, out_pad), dtype=torch.bfloat16),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    self._zero_slices[zs_key] = zs
                    self._allocations.append(zs)

        return _TTConvNormAct(
            in_ch=in_ch,
            out_ch=out_ch,
            in_pad=in_pad,
            out_pad=out_pad,
            spatial=spatial,
            t_blk=t_blk,
            c_in_blk=c_in_blk,
            c_out_blk=c_out_blk,
            h_blk=h_blk,
            w_blk=w_blk,
            weight=w_tt,
            bias=b_tt,
            gamma=g_tt,
            beta=beta_tt,
            beta_b2=beta_b2_tt,
            beta_b4=beta_b4_tt,
            beta_b8=beta_b8_tt,
            conv2d_w=c2_w,
            conv2d_b=c2_b,
            conv2d_cfg=c2_cfg,
            conv2d_ckc=c2_ckc,
            conv2d_in_ch=c2_in_ch,
            conv2d_chunk_d=c2_chunk_d,
            conv2d_in_shard_spec=c2_in_shard_spec if c2_w is not None else None,
            out_ch_offset=out_ch_offset,
            conv2d_packed16=c2_packed16,
            conv2d_cfg_presharded=c2_cfg_presharded if c2_w is not None else None,
            w_im2col=w_im2col,
            gamma_f32=gamma_f32_tt,
            beta_f32=beta_f32_tt,
        )

    def _load_double_conv(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        spatial: int,
        out2_ch_offset: int = 0,
    ) -> tuple[_TTConvNormAct, _TTConvNormAct]:
        return (
            self._load_conv_norm_act(state_dict, prefix, 1, spatial),
            self._load_conv_norm_act(state_dict, prefix, 2, spatial, out_ch_offset=out2_ch_offset),
        )

    def _parallel_mean(self, x_tile: Any, b: int, nvox: int, out_pad: int, mem_cfg: Any = None) -> Any:
        """Two-stage spatial mean that fans large H reductions across Tensix cores."""
        ttnn = self.ttnn
        if mem_cfg is None:
            mem_cfg = ttnn.L1_MEMORY_CONFIG
        ntiles = nvox // CHANNEL_ALIGN
        chunks = (
            256 if ntiles >= 512 and ntiles % 256 == 0 else
            64 if ntiles >= 128 and ntiles % 64 == 0 else
            32 if ntiles >= 64 and ntiles % 32 == 0 else
            1
        )
        if chunks == 1:
            return ttnn.mean(x_tile, dim=2, keepdim=True, memory_config=mem_cfg, compute_kernel_config=self.ckc_hifi2)
        x_split = ttnn.reshape(x_tile, (b, chunks, nvox // chunks, out_pad))
        m1 = ttnn.mean(x_split, dim=2, keepdim=True, memory_config=mem_cfg, compute_kernel_config=self.ckc_hifi2)
        m2 = ttnn.mean(m1, dim=1, keepdim=True, memory_config=mem_cfg, compute_kernel_config=self.ckc_hifi2)
        ttnn.deallocate(m1)
        return m2

    def _depth_shift_add(self, ob_sh: Any, b: int, s: int, cout: int) -> Any:
        """Fused depth-axis shift-add on HEIGHT_SHARDED or INTERLEAVED conv2d output."""
        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        hw = s * s
        tr = hw // CHANNEL_ALIGN
        ct = cout // CHANNEL_ALIGN
        total_tiles = b * s * tr * ct
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([b, 1, s * hw, cout]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, total_tiles, 0)

        def _cb(idx: int, depth: int = 8) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=depth * 2048, core_ranges=grid, format_descriptors=[fmt])

        cbs = [_cb(0, 8), _cb(1, 8), _cb(2, 8), _cb(3, 1), _cb(16, 8)]
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per]
                        rt_c[cx][cy] = [first, per]
                        rt_w[cx][cy] = [first, per]
                        first += per

        r_path, c_path, w_path = self._dsa_paths
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(ob_sh).get_compile_time_args(),
            common_runtime_args=[ob_sh.buffer_address(), s, tr, ct],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[s, tr, ct],
            runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            common_runtime_args=[out.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        return ttnn.generic_op([ob_sh, out], prog)

    def _depth_shift_add_stats(self, ob_sh: Any, s: int, cout: int) -> tuple[Any, Any, Any, int, int, int, int]:
        """Fused s=64 depth-axis shift-add + per-core shifted fp32 partial sums (sum y, sum (y - mean_k)^2)."""
        import struct

        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        hw = s * s
        tr = hw // CHANNEL_ALIGN
        ct = cout // CHANNEL_ALIGN
        total_tiles = s * tr * ct
        ncores, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, total_tiles, 0)
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, s * hw, cout]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )
        ps1 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ncores * CHANNEL_ALIGN, CHANNEL_ALIGN]),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )
        ps2 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ncores * CHANNEL_ALIGN, CHANNEL_ALIGN]),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )

        def _cb(idx: int, depth: int, dt: Any = ttnn.bfloat16, ps: int = 2048) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)
            return ttnn.CBDescriptor(total_size=depth * ps, core_ranges=grid, format_descriptors=[fmt])

        max_per = max(w1, w2)
        cbs = [
            _cb(0, 8), _cb(1, 8), _cb(2, 8), _cb(3, 1), _cb(4, 1),
            _cb(5, max_per), _cb(6, max_per),
            _cb(16, 8), _cb(17, 1, ttnn.float32, 4096), _cb(18, 1, ttnn.float32, 4096),
        ]
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        cidx = 0
        n1_cnt = 0
        for gi, (group, per) in enumerate(((cg1, w1), (cg2, w2))):
            inv_nk_bits = struct.unpack("<I", struct.pack("<f", 1.0 / float(max(1, per) * 32)))[0]
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per, cidx]
                        rt_c[cx][cy] = [first, per, cidx]
                        rt_w[cx][cy] = [first, per, cidx, inv_nk_bits]
                        first += per
                        cidx += 1
                        if gi == 0:
                            n1_cnt += 1

        r_path, c_path, w_path = self._dsa_stats_paths
        ct_w = (
            list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ps1).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ps2).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(ob_sh).get_compile_time_args(),
            common_runtime_args=[ob_sh.buffer_address(), s, tr, ct],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[s, tr, ct],
            runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_w,
            common_runtime_args=[out.buffer_address(), ps1.buffer_address(), ps2.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([ob_sh, out, ps1, ps2], prog)
        return out, ps1, ps2, ncores, n1_cnt, w1, w2

    def _stats_finalize(
        self, ps1: Any, ps2: Any, gamma_f32: Any, beta_f32: Any, ncores: int, nvox: int
    ) -> tuple[Any, Any]:
        """1-core IEEE fp32 reduction of per-core sums to (scale, eff_bias) bf16 tiles."""
        import struct

        ttnn = self.ttnn
        sc = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, CHANNEL_ALIGN]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        eb = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, CHANNEL_ALIGN]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )

        def _cb(idx: int, depth: int = 2, dt: Any = ttnn.float32, ps: int = 4096) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)
            return ttnn.CBDescriptor(total_size=depth * ps, core_ranges=self._c0_grid, format_descriptors=[fmt])

        cbs = [
            _cb(0, 2), _cb(1, 2), _cb(2, 1), _cb(3, 1), _cb(4, 1), _cb(5, 1),
            _cb(16, 1, ttnn.bfloat16, 2048), _cb(17, 1, ttnn.bfloat16, 2048),
        ]
        f2u = lambda x: struct.unpack("<I", struct.pack("<f", float(x)))[0]
        r_path, c_path, w_path = self._stats_fin_paths
        ct_r = (
            list(ttnn.TensorAccessorArgs(ps1).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ps2).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(gamma_f32).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(beta_f32).get_compile_time_args())
        )
        ct_w = (
            list(ttnn.TensorAccessorArgs(sc).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._c0_grid,
            compile_time_args=ct_r,
            common_runtime_args=[
                ps1.buffer_address(), ps2.buffer_address(), gamma_f32.buffer_address(), beta_f32.buffer_address(),
                ncores, f2u(1.0 / nvox), f2u(1e-5),
            ],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._c0_grid,
            compile_time_args=[],
            common_runtime_args=[ncores],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self._c0_grid,
            compile_time_args=ct_w,
            common_runtime_args=[sc.buffer_address(), eb.buffer_address()],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([ps1, ps2, gamma_f32, beta_f32, sc, eb], prog)
        return sc, eb

    def _affine_silu(self, y_tile: Any, scale_t: Any, bias_t: Any) -> Any:
        """Single-pass blk=8 fused silu(y * scale + eff_bias) across all cores."""
        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        total_tiles = int(y_tile.shape[2]) // CHANNEL_ALIGN
        out = ttnn.allocate_tensor_on_device(
            y_tile.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, total_tiles, 0)

        def _cb(idx: int, depth: int = 16) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=depth * 2048, core_ranges=grid, format_descriptors=[fmt])

        cbs = [_cb(0, 16), _cb(1, 1), _cb(2, 1), _cb(3, 1), _cb(4, 1), _cb(16, 16)]
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per]
                        rt_c[cx][cy] = [first, per]
                        rt_w[cx][cy] = [first, per]
                        first += per

        r_path, c_path, w_path = self._aff_silu_paths
        ct_r = (
            list(ttnn.TensorAccessorArgs(y_tile).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(scale_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(bias_t).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[y_tile.buffer_address(), scale_t.buffer_address(), bias_t.buffer_address()],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            common_runtime_args=[out.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([y_tile, scale_t, bias_t, out], prog)
        return out

    def _max_pool3d_2_tile_fused(self, x_tile: Any, dram_tile: bool = False) -> Any:
        """Single-pass exact TILE-to-TILE MaxPool3d(2) for (1, 1, 64^3, 32) -> (1, 1, 32^3, 32)."""
        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        total_out_tiles = 1024  # 32 * 32
        mem_cfg = ttnn.DRAM_MEMORY_CONFIG if dram_tile else ttnn.L1_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(
            (1, 1, 32 * 32 * 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, mem_cfg
        )
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, total_out_tiles, 0)

        def _cb(idx: int, depth: int) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=depth * 2048, core_ranges=grid, format_descriptors=[fmt])

        cbs = [_cb(0, 8), _cb(1, 4), _cb(2, 2)]
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per]
                        rt_c[cx][cy] = [first, per]
                        rt_w[cx][cy] = [first, per]
                        first += per

        r_path, c_path, w_path = self._mp3d_tile_paths
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(x_tile).get_compile_time_args(),
            common_runtime_args=[x_tile.buffer_address()],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            common_runtime_args=[out.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([x_tile, out], prog)
        return out

    def _upsample_add_s64_fused(self, h32_tile: Any, skip0_tile: Any) -> Any:
        """Single-pass fused trilinear 32->64 upsample (align_corners=True) + add(skip0) in TILE_LAYOUT."""
        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        total_pairs = 64 * 64  # 4096 (od, oh) pairs -> 8192 output tiles
        out = ttnn.allocate_tensor_on_device(
            (1, 1, 64 * 64 * 64, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, total_pairs, 0)

        def _cb(idx: int, depth: int) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=depth * 2048, core_ranges=grid, format_descriptors=[fmt])

        cbs = [_cb(0, 2), _cb(1, 8), _cb(2, 4), _cb(3, 2), _cb(16, 4)]
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per]
                        rt_c[cx][cy] = [first, per]
                        rt_w[cx][cy] = [first, per]
                        first += per

        r_path, c_path, w_path = self._up_add_paths
        u_t = self._up_w_mat_32_64
        ct_r = (
            list(ttnn.TensorAccessorArgs(u_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(h32_tile).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(skip0_tile).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[u_t.buffer_address(), h32_tile.buffer_address(), skip0_tile.buffer_address()],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
            common_runtime_args=[out.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([u_t, h32_tile, skip0_tile, out], prog)
        return out

    def _unpack_s64_in_sharded(self, x_raw: Any, k: int) -> Any:
        """Read batch slice `k` from `(b, 1, 1024, 512)` DRAM directly into HEIGHT_SHARDED `(1, 1, 262144, 2)` L1."""
        ttnn = self.ttnn
        grid, shard_h, orientation = self.inc[0].conv2d_in_shard_spec
        sh_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [shard_h, 2], orientation),
        )
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 64 * 64 * 64, 2]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            self.device,
            sh_cfg,
        )
        pages_per_core = shard_h // 256
        base_page = k * 1024
        rem_pages = 1024
        rt_r = ttnn.RuntimeArgs()
        cur = 0
        coords: list[tuple[int, int]] = []
        for cr in grid.ranges():
            for cy in range(cr.start.y, cr.end.y + 1):
                for cx in range(cr.start.x, cr.end.x + 1):
                    coords.append((cx, cy))
        if orientation == ttnn.ShardOrientation.ROW_MAJOR:
            coords.sort(key=lambda c: (c[1], c[0]))
        else:
            coords.sort(key=lambda c: (c[0], c[1]))
        for cx, cy in coords:
            n = min(pages_per_core, rem_pages)
            rt_r[cx][cy] = [base_page + cur, n]
            cur += n
            rem_pages -= n
        k_r = ttnn.KernelDescriptor(
            kernel_source=self._unpack_in_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ttnn.TensorAccessorArgs(x_raw).get_compile_time_args(),
            common_runtime_args=[x_raw.buffer_address(), out.buffer_address()],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        cb_tmp = ttnn.CBDescriptor(
            total_size=2 * 1024,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(
                buffer_index=0, data_format=ttnn.bfloat16, page_size=1024)],
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r], semaphores=[], cbs=[cb_tmp])
        ttnn.generic_op([x_raw, out], prog)
        return out

    def _pack_out_2ch_dram(self, y_2d: Any, y_all: Any, k: int) -> None:
        """Extract 2 output channels from `(1, 1, 262144, 32)` TILE L1 directly into `(b, 1024, 2, 256)` DRAM slice `k`."""
        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, 1024, 0)
        cb_in = ttnn.CBDescriptor(
            total_size=8 * 2048,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
        cb_out = ttnn.CBDescriptor(
            total_size=4 * 512,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=512)],
        )
        rt_r = ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per]
                        first += per
        ct_r = (
            list(ttnn.TensorAccessorArgs(y_2d).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(y_all).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=self._pack_out_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[y_2d.buffer_address(), y_all.buffer_address(), k * 2048],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r], semaphores=[], cbs=[cb_in, cb_out])
        ttnn.generic_op([y_2d, y_all], prog)

    def _conv3d_via_2d(self, x: Any, layer: _TTConvNormAct, b: int, dealloc_in: bool = False) -> Any:
        """Exact 3x3x3 conv3d via HEIGHT_SHARDED 2D conv (Cin -> 3*Cout) + L1 depth shift-add.

        Returns TILE_LAYOUT `(b, 1, s^3, out_pad)` in L1.
        """
        ttnn = self.ttnn
        l1 = ttnn.L1_MEMORY_CONFIG
        s = layer.spatial
        hw = s * s
        cin = layer.conv2d_in_ch
        cout = layer.out_pad
        cd = layer.conv2d_chunk_d
        zs = self._zero_slices[(s, cout, 1)]
        dram = ttnn.DRAM_MEMORY_CONFIG
        spill_dram = (s == 64 and b > 1)
        if cin == 2:
            # x is wide-row (b, 1, 1024, 512) ROW_MAJOR; slice 512-wide chunks BEFORE reshaping to (..., 2)
            x_src = x
            dealloc_src = dealloc_in
        else:
            x_4d = ttnn.reshape(x, (b, s, hw, cin))
            if x_4d.layout != ttnn.TILE_LAYOUT:
                x_tile = ttnn.to_layout(x_4d, ttnn.TILE_LAYOUT, memory_config=dram if spill_dram else l1)
                if dealloc_in:
                    ttnn.deallocate(x)
                x_src = x_tile
                dealloc_src = True
            elif spill_dram and cin >= 32:
                x_src = ttnn.to_memory_config(x_4d, dram)
                if dealloc_in:
                    ttnn.deallocate(x)
                dealloc_src = True
            else:
                x_src = x_4d
                dealloc_src = dealloc_in

        c2_ckc = layer.conv2d_ckc if layer.conv2d_ckc is not None else self.ckc_hifi2
        if s == 64 and b == 1 and cd == 64:
            if not dealloc_src:
                x_in_c = ttnn.clone(x_src, memory_config=l1)
            else:
                x_in_c = x_src
            x_flat = x_in_c if tuple(x_in_c.shape) == (1, 1, 64 * hw, cin) else ttnn.reshape(x_in_c, (1, 1, 64 * hw, cin))
            ob_sh = ttnn.conv2d(
                input_tensor=x_flat,
                weight_tensor=layer.conv2d_w,
                bias_tensor=layer.conv2d_b,
                device=self.device,
                in_channels=cin,
                out_channels=3 * cout,
                batch_size=64,
                input_height=s,
                input_width=s,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                conv_config=layer.conv2d_cfg,
                compute_config=c2_ckc,
            )
            yb = self._depth_shift_add(ob_sh, 1, s, cout)
            ttnn.deallocate(ob_sh)
            return yb

        if s == 32 and b == 8:
            x_d = ttnn.to_memory_config(x_src, dram) if x_src.memory_config() != dram else x_src
            if dealloc_src and x_d is not x_src:
                ttnn.deallocate(x_src)
            c0 = self._conv3d_via_2d(ttnn.slice(x_d, [0, 0, 0, 0], [4, s, hw, cin], memory_config=l1), layer, 4, dealloc_in=True)
            c0_d = ttnn.to_memory_config(c0, dram)
            ttnn.deallocate(c0)
            c1 = self._conv3d_via_2d(ttnn.slice(x_d, [4, 0, 0, 0], [8, s, hw, cin], memory_config=l1), layer, 4, dealloc_in=True)
            if dealloc_src or x_d is not x_src:
                ttnn.deallocate(x_d)
            c1_d = ttnn.to_memory_config(c1, dram)
            ttnn.deallocate(c1)
            out8 = ttnn.concat([c0_d, c1_d], dim=0, memory_config=l1)
            ttnn.deallocate(c0_d)
            ttnn.deallocate(c1_d)
            return out8

        if s in (32, 16) and b in (1, 2, 4, 8):
            zs_b = self._zero_slices[(s, cout, b)]
            x_flat = ttnn.reshape(x_src, (1, 1, b * s * hw, cin))
            ob_sh = ttnn.conv2d(
                input_tensor=x_flat,
                weight_tensor=layer.conv2d_w,
                bias_tensor=layer.conv2d_b,
                device=self.device,
                in_channels=cin,
                out_channels=3 * cout,
                batch_size=b * s,
                input_height=s,
                input_width=s,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                conv_config=layer.conv2d_cfg,
                compute_config=c2_ckc,
            )
            if dealloc_src:
                ttnn.deallocate(x_src)
            yb = self._depth_shift_add(ob_sh, b, s, cout)
            ttnn.deallocate(ob_sh)
            return yb

        batch_outs: list[Any] = []
        for bi in range(b):
            if s == 64:
                # Two 32-slice L1 chunks per block to stay within L1 CB budget
                x0 = ttnn.slice(x_src, [bi, 0, 0, 0], [bi + 1, 1, 512, 512], memory_config=l1) if cin == 2 else ttnn.slice(x_src, [bi, 0, 0, 0], [bi + 1, 32, hw, cin], memory_config=l1)
                o0_sh = ttnn.conv2d(
                    input_tensor=ttnn.reshape(x0, (1, 1, 32 * hw, cin)),
                    weight_tensor=layer.conv2d_w,
                    bias_tensor=layer.conv2d_b,
                    device=self.device,
                    in_channels=cin,
                    out_channels=3 * cout,
                    batch_size=32,
                    input_height=s,
                    input_width=s,
                    kernel_size=(3, 3),
                    stride=(1, 1),
                    padding=(1, 1),
                    conv_config=layer.conv2d_cfg,
                    compute_config=self.ckc_hifi2,
                )
                o0 = ttnn.reshape(ttnn.sharded_to_interleaved(o0_sh, l1), (1, 32, hw, 3 * cout))
                ttnn.deallocate(o0_sh)
                y0 = ttnn.slice(o0, [0, 0, 0, cout], [1, 32, hw, 2 * cout], memory_config=l1)
                m1_b0 = ttnn.slice(o0, [0, 0, 0, 0], [1, 31, hw, cout], memory_config=l1)
                m1_0 = ttnn.concat([zs, m1_b0], dim=1, memory_config=l1)
                ttnn.deallocate(m1_b0)
                ttnn.add_(y0, m1_0)
                ttnn.deallocate(m1_0)
                p1_b0 = ttnn.slice(o0, [0, 1, 0, 2 * cout], [1, 32, hw, 3 * cout], memory_config=l1)
                p1_0 = ttnn.concat([p1_b0, zs], dim=1, memory_config=l1)
                ttnn.deallocate(p1_b0)
                ttnn.add_(y0, p1_0)
                ttnn.deallocate(p1_0)
                carry_m1 = ttnn.slice(o0, [0, 31, 0, 0], [1, 32, hw, cout], memory_config=l1)
                ttnn.deallocate(o0)

                x1 = ttnn.slice(x_src, [bi, 0, 512, 0], [bi + 1, 1, 1024, 512], memory_config=l1) if cin == 2 else ttnn.slice(x_src, [bi, 32, 0, 0], [bi + 1, 64, hw, cin], memory_config=l1)
                if bi == b - 1 and dealloc_src:
                    ttnn.deallocate(x_src)
                    dealloc_src = False
                o1_sh = ttnn.conv2d(
                    input_tensor=ttnn.reshape(x1, (1, 1, 32 * hw, cin)),
                    weight_tensor=layer.conv2d_w,
                    bias_tensor=layer.conv2d_b,
                    device=self.device,
                    in_channels=cin,
                    out_channels=3 * cout,
                    batch_size=32,
                    input_height=s,
                    input_width=s,
                    kernel_size=(3, 3),
                    stride=(1, 1),
                    padding=(1, 1),
                    conv_config=layer.conv2d_cfg,
                    compute_config=self.ckc_hifi2,
                )
                o1 = ttnn.reshape(ttnn.sharded_to_interleaved(o1_sh, l1), (1, 32, hw, 3 * cout))
                ttnn.deallocate(o1_sh)
                y1 = ttnn.slice(o1, [0, 0, 0, cout], [1, 32, hw, 2 * cout], memory_config=l1)
                m1_b1 = ttnn.slice(o1, [0, 0, 0, 0], [1, 31, hw, cout], memory_config=l1)
                m1_1 = ttnn.concat([carry_m1, m1_b1], dim=1, memory_config=l1)
                ttnn.deallocate(carry_m1)
                ttnn.deallocate(m1_b1)
                ttnn.add_(y1, m1_1)
                ttnn.deallocate(m1_1)
                p1_b1 = ttnn.slice(o1, [0, 1, 0, 2 * cout], [1, 32, hw, 3 * cout], memory_config=l1)
                p1_1 = ttnn.concat([p1_b1, zs], dim=1, memory_config=l1)
                ttnn.deallocate(p1_b1)
                ttnn.add_(y1, p1_1)
                ttnn.deallocate(p1_1)
                carry_p1 = ttnn.slice(o1, [0, 0, 0, 2 * cout], [1, 1, hw, 3 * cout], memory_config=l1)
                ttnn.deallocate(o1)

                y0_head = ttnn.slice(y0, [0, 0, 0, 0], [1, 31, hw, cout], memory_config=l1)
                y0_last = ttnn.slice(y0, [0, 31, 0, 0], [1, 32, hw, cout], memory_config=l1)
                ttnn.deallocate(y0)
                ttnn.add_(y0_last, carry_p1)
                ttnn.deallocate(carry_p1)
                yb = ttnn.concat([y0_head, y0_last, y1], dim=1, memory_config=dram if spill_dram else l1)
                ttnn.deallocate(y0_head)
                ttnn.deallocate(y0_last)
                ttnn.deallocate(y1)
                batch_outs.append(ttnn.reshape(yb, (1, 1, s * hw, cout)))
            else:
                # s == 32: single 32-slice L1 chunk per block
                xb = ttnn.slice(x_src, [bi, 0, 0, 0], [bi + 1, 32, hw, cin], memory_config=l1)
                if bi == b - 1 and dealloc_src:
                    ttnn.deallocate(x_src)
                    dealloc_src = False
                ob_sh = ttnn.conv2d(
                    input_tensor=ttnn.reshape(xb, (1, 1, 32 * hw, cin)),
                    weight_tensor=layer.conv2d_w,
                    bias_tensor=layer.conv2d_b,
                    device=self.device,
                    in_channels=cin,
                    out_channels=3 * cout,
                    batch_size=32,
                    input_height=s,
                    input_width=s,
                    kernel_size=(3, 3),
                    stride=(1, 1),
                    padding=(1, 1),
                    conv_config=layer.conv2d_cfg,
                    compute_config=self.ckc_hifi2,
                )
                ob = ttnn.reshape(ttnn.sharded_to_interleaved(ob_sh, l1), (1, 32, hw, 3 * cout))
                ttnn.deallocate(ob_sh)
                yb = ttnn.slice(ob, [0, 0, 0, cout], [1, 32, hw, 2 * cout], memory_config=l1)
                m1_b = ttnn.slice(ob, [0, 0, 0, 0], [1, 31, hw, cout], memory_config=l1)
                m1 = ttnn.concat([zs, m1_b], dim=1, memory_config=l1)
                ttnn.deallocate(m1_b)
                ttnn.add_(yb, m1)
                ttnn.deallocate(m1)
                p1_b = ttnn.slice(ob, [0, 1, 0, 2 * cout], [1, 32, hw, 3 * cout], memory_config=l1)
                ttnn.deallocate(ob)
                p1 = ttnn.concat([p1_b, zs], dim=1, memory_config=l1)
                ttnn.deallocate(p1_b)
                ttnn.add_(yb, p1)
                ttnn.deallocate(p1)
                batch_outs.append(ttnn.reshape(yb, (1, 1, s * hw, cout)))

        if dealloc_src:
            ttnn.deallocate(x_src)
        if b == 1:
            return batch_outs[0]
        out = ttnn.concat(batch_outs, dim=0, memory_config=l1)
        for bo in batch_outs:
            ttnn.deallocate(bo)
        return out

    def _im2col_3d_to_tile(self, x_rm: Any, b: int, s: int, cin: int) -> Any:
        """Custom 3D im2col (3x3x3, pad=1) producing TILE_LAYOUT `(1, 1, b*mt_per_blk*32, 27*cin)` in L1."""
        ttnn = self.ttnn
        shift = 1 if s == 2 else 2
        nvox = s * s * s
        mt_per_blk = (nvox + 31) // 32
        mt_total = b * mt_per_blk
        ct_cnt = cin // 32
        row_bytes = cin * 2
        total_units = mt_total * 27

        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, mt_total * 32, 27 * cin]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )
        gx, gy = self.grid.x, self.grid.y
        ncores = min(gx * gy, total_units)
        used = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in used})
        base_u, rem_u = divmod(total_units, ncores)
        rt_r, rt_c, rt_w = [], [], []
        u0 = 0
        for i, c in enumerate(used):
            cnt = base_u + (1 if i < rem_u else 0)
            args = [u0, cnt]
            rt_r.append((c, args))
            rt_c.append((c, args))
            rt_w.append((c, args))
            u0 += cnt

        cb0 = ttnn.CBDescriptor(
            total_size=2 * ct_cnt * 2048,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
        cb16 = ttnn.CBDescriptor(
            total_size=2 * ct_cnt * 2048,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)],
        )
        r_path, c_path, w_path = self._s23_paths["im2col"]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=r_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ttnn.TensorAccessorArgs(x_rm).get_compile_time_args(),
                    common_runtime_args=[x_rm.buffer_address(), s, shift, ct_cnt, row_bytes, nvox, mt_per_blk],
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=c_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[ct_cnt],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=w_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
                    common_runtime_args=[out.buffer_address(), ct_cnt],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=[cb0, cb16],
        )
        ttnn.generic_op([x_rm, out], prog)
        return out

    def _instnorm_silu_small(
        self, y_tile: Any, g_f32: Any, b_f32: Any, b: int, s: int, cout: int, return_tile: bool = False
    ) -> Any:
        """1-pass L1 InstanceNorm3d + SiLU for s in {2, 4, 8}; outputs RM or TILE directly."""
        import struct

        ttnn = self.ttnn
        nvox = s * s * s
        t_per_blk = (nvox + 31) // 32
        ct_cnt = cout // 32
        n_grps = b * ct_cnt
        row_bytes = cout * 2
        if return_tile:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([b, 1, nvox, cout]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                ttnn.L1_MEMORY_CONFIG,
            )
        else:
            out = ttnn.allocate_tensor_on_device(
                ttnn.Shape([b, s, s, s, cout]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.device,
                ttnn.L1_MEMORY_CONFIG,
            )
        gx, gy = self.grid.x, self.grid.y
        ncores = min(gx * gy, n_grps)
        used = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in used})
        base_g, rem_g = divmod(n_grps, ncores)
        rt_r, rt_c, rt_w = [], [], []
        g0 = 0
        for i, c in enumerate(used):
            cnt = base_g + (1 if i < rem_g else 0)
            args = [g0, cnt]
            rt_r.append((c, args))
            rt_c.append((c, args))
            rt_w.append((c, args))
            g0 += cnt

        def _cb(idx: int, n_pages: int, dt: Any, ps: int) -> Any:
            return ttnn.CBDescriptor(
                total_size=n_pages * ps,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        cbs = [
            _cb(0, t_per_blk, ttnn.bfloat16, 2048),
            _cb(1, 1, ttnn.bfloat16, 2048),
            _cb(2, 1, ttnn.float32, 4096),
            _cb(3, 1, ttnn.float32, 4096),
            _cb(4, 1, ttnn.float32, 4096),
            _cb(5, 1, ttnn.float32, 4096),
            _cb(6, 1, ttnn.bfloat16, 2048),
            _cb(7, t_per_blk, ttnn.float32, 4096),
            _cb(8, 1, ttnn.bfloat16, 2048),
            _cb(9, 1, ttnn.bfloat16, 2048),
            _cb(10, 1, ttnn.bfloat16, 2048),
        ]
        if return_tile:
            cbs.append(_cb(16, 8, ttnn.bfloat16, 2048))
            r_path, c_path, w_path = self._s23_paths["inorm_small_tile"]
            w_common = [out.buffer_address(), ct_cnt, t_per_blk]
        else:
            cbs.append(_cb(11, t_per_blk, ttnn.bfloat16, 2048))
            cbs.append(_cb(16, 2, ttnn.bfloat16, 2048))
            r_path, c_path, w_path = self._s23_paths["inorm_small_rm"]
            w_common = [out.buffer_address(), ct_cnt, t_per_blk, nvox, row_bytes]

        f2u = lambda v: struct.unpack("<I", struct.pack("<f", float(v)))[0]
        ct_r = (
            list(ttnn.TensorAccessorArgs(y_tile).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(g_f32).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(b_f32).get_compile_time_args())
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=r_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[
                        y_tile.buffer_address(), g_f32.buffer_address(), b_f32.buffer_address(),
                        ct_cnt, t_per_blk, f2u(1.0 / nvox), f2u(1e-5),
                    ],
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=c_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[t_per_blk],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=w_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
                    common_runtime_args=w_common,
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([y_tile, g_f32, b_f32, out], prog)
        return out

    def _dsa_stats_batched(
        self, ob_sh: Any, b: int, s: int, cout: int, packed16: bool = False, out_ch_offset: int = 0
    ) -> tuple[Any, Any, Any, int]:
        """Batched depth shift-add + per-group fp32 partial sums for s in {16, 32}."""
        ttnn = self.ttnn
        tr = (s * s) // 32
        rows_blk = s * tr
        ct = cout // 32
        n_grps = b * ct
        gx, gy = self.grid.x, self.grid.y
        cpg = min(32, max(1, (gx * gy) // n_grps))
        ncores = n_grps * cpg

        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([b, 1, s * s * s, cout]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )
        ps_key = (n_grps, cpg)
        ps_pair = self._ps_bat_cache.get(ps_key)
        if ps_pair is None:
            z = torch.zeros((1, 1, 32, n_grps * 32), dtype=torch.float32)
            ps1 = ttnn.from_torch(z, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ps2 = ttnn.from_torch(z, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            self._allocations.extend([ps1, ps2])
            ps_pair = (ps1, ps2)
            self._ps_bat_cache[ps_key] = ps_pair
        ps1, ps2 = ps_pair

        base_r, rem_r = divmod(rows_blk, cpg)
        max_rows = base_r + (1 if rem_r > 0 else 0)
        used = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in used})
        rt_r, rt_c, rt_w = [], [], []
        ci = 0
        for bi in range(b):
            for cti in range(ct):
                r0 = 0
                for k in range(cpg):
                    nr = base_r + (1 if k < rem_r else 0)
                    c = used[ci]
                    ci += 1
                    rt_r.append((c, [bi, cti, r0, nr]))
                    rt_c.append((c, [bi, cti, r0, nr]))
                    rt_w.append((c, [bi, cti, r0, nr, k]))
                    r0 += nr

        def _cb(idx: int, n_pages: int, dt: Any = ttnn.bfloat16, ps: int = 2048) -> Any:
            return ttnn.CBDescriptor(
                total_size=n_pages * ps,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        max_chunks = (max_rows + 15) // 16
        cbs = [
            _cb(0, 8), _cb(1, 8), _cb(2, 8), _cb(3, 1), _cb(4, 1),
            _cb(5, 16), _cb(6, 16),
            _cb(7, max_chunks, ttnn.float32, 4096), _cb(8, max_chunks, ttnn.float32, 4096),
            _cb(16, 8), _cb(17, 1, ttnn.float32, 4096), _cb(18, 1, ttnn.float32, 4096),
        ]
        r_path, c_path, w_path = self._s23_paths["dsa_stats_p16_bat" if packed16 else "dsa_stats_bat"]
        ct_w = (
            list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ps1).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ps2).get_compile_time_args())
        )
        r_common = [ob_sh.buffer_address(), s, tr, out_ch_offset if packed16 else ct]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=r_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ttnn.TensorAccessorArgs(ob_sh).get_compile_time_args(),
                    common_runtime_args=r_common,
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=c_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[s, tr],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=w_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_w,
                    common_runtime_args=[out.buffer_address(), ps1.buffer_address(), ps2.buffer_address(), rows_blk, ct],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([ob_sh, out, ps1, ps2], prog)
        return out, ps1, ps2, cpg

    def _stats_fin_batched(
        self, ps1: Any, ps2: Any, g_f32: Any, b_f32: Any, b: int, s: int, cout: int
    ) -> tuple[Any, Any]:
        """G-core parallel 1-tile IEEE fp32 reduction to (scale, eff_bias) bf16 tiles."""
        import struct

        ttnn = self.ttnn
        ct = cout // 32
        n_grps = b * ct
        nvox = s * s * s
        sc = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, n_grps * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        eb = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, n_grps * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG
        )
        gx = self.grid.x
        used = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_grps)]
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in used})
        rt = [(c, [i]) for i, c in enumerate(used)]

        def _cb(idx: int, dt: Any = ttnn.float32, ps: int = 4096) -> Any:
            return ttnn.CBDescriptor(
                total_size=ps,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)],
            )

        cbs = [_cb(0), _cb(1), _cb(2), _cb(3), _cb(4), _cb(5), _cb(6), _cb(16, ttnn.bfloat16, 2048), _cb(17, ttnn.bfloat16, 2048)]
        f2u = lambda v: struct.unpack("<I", struct.pack("<f", float(v)))[0]
        r_path, c_path, w_path = self._s23_paths["stats_fin_bat"]
        ct_r = (
            list(ttnn.TensorAccessorArgs(ps1).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(ps2).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(g_f32).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(b_f32).get_compile_time_args())
        )
        ct_w = (
            list(ttnn.TensorAccessorArgs(sc).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=r_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[
                        ps1.buffer_address(), ps2.buffer_address(), g_f32.buffer_address(), b_f32.buffer_address(),
                        ct, f2u(1.0 / nvox), f2u(1e-5),
                    ],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=c_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[],
                    runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=w_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_w,
                    common_runtime_args=[sc.buffer_address(), eb.buffer_address()],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([ps1, ps2, g_f32, b_f32, sc, eb], prog)
        return sc, eb

    def _aff_silu_batched(self, y_tile: Any, sc: Any, eb: Any, b: int, s: int, cout: int) -> Any:
        """Batched fused affine + SiLU across all G*cpg cores for s in {16, 32}."""
        ttnn = self.ttnn
        rows_blk = (s * s * s) // 32
        ct = cout // 32
        n_grps = b * ct
        gx, gy = self.grid.x, self.grid.y
        cpg = min(32, max(1, (gx * gy) // n_grps))
        ncores = n_grps * cpg

        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([b, 1, s * s * s, cout]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            self.device,
            ttnn.L1_MEMORY_CONFIG,
        )
        base_r, rem_r = divmod(rows_blk, cpg)
        used = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(c, c) for c in used})
        rt = []
        ci = 0
        for bi in range(b):
            for cti in range(ct):
                r0 = 0
                for k in range(cpg):
                    nr = base_r + (1 if k < rem_r else 0)
                    rt.append((used[ci], [bi, cti, r0, nr]))
                    ci += 1
                    r0 += nr

        def _cb(idx: int, n_pages: int) -> Any:
            return ttnn.CBDescriptor(
                total_size=n_pages * 2048,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)],
            )

        cbs = [_cb(0, 16), _cb(1, 1), _cb(2, 1), _cb(3, 1), _cb(4, 1), _cb(16, 16)]
        r_path, c_path, w_path = self._s23_paths["aff_silu_bat"]
        ct_r = (
            list(ttnn.TensorAccessorArgs(y_tile).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(sc).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=r_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[y_tile.buffer_address(), sc.buffer_address(), eb.buffer_address(), rows_blk, ct],
                    runtime_args=rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=c_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[],
                    runtime_args=rt,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=w_path,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ttnn.TensorAccessorArgs(out).get_compile_time_args(),
                    common_runtime_args=[out.buffer_address(), rows_blk, ct],
                    runtime_args=rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([y_tile, sc, eb, out], prog)
        return out

    def _run_conv_norm_act(
        self,
        x: Any,
        layer: _TTConvNormAct,
        b: int,
        return_tile: bool = False,
        return_both: bool = False,
        dealloc_in: bool = False,
    ) -> Any:
        ttnn = self.ttnn
        l1 = ttnn.L1_MEMORY_CONFIG
        s = layer.spatial
        nvox = s * s * s
        if (
            s == 64
            and b == 1
            and layer.out_pad == CHANNEL_ALIGN
            and layer.conv2d_w is not None
            and layer.conv2d_chunk_d == 64
        ):
            lid = id(layer)
            pair = self._f32_norm_cache.get(lid)
            if pair is None:
                g_f32 = ttnn.typecast(layer.gamma, ttnn.float32, memory_config=l1)
                b_f32 = ttnn.typecast(layer.beta, ttnn.float32, memory_config=l1)
                self._allocations.extend([g_f32, b_f32])
                pair = (g_f32, b_f32)
                self._f32_norm_cache[lid] = pair
            gamma_f32, beta_f32 = pair
            hw = s * s
            cin = layer.conv2d_in_ch
            cout = layer.out_pad
            if cin == 2:
                x_src = x
                dealloc_src = dealloc_in
            else:
                x_4d = ttnn.reshape(x, (1, s, hw, cin))
                if x_4d.layout != ttnn.TILE_LAYOUT:
                    x_src = ttnn.to_layout(x_4d, ttnn.TILE_LAYOUT, memory_config=l1)
                    if dealloc_in:
                        ttnn.deallocate(x)
                    dealloc_src = True
                else:
                    x_src = x_4d
                    dealloc_src = dealloc_in
            x_in_c = x_src if dealloc_src else ttnn.clone(x_src, memory_config=l1)
            x_flat = ttnn.reshape(x_in_c, (1, 1, 64 * hw, cin))
            c2_ckc = layer.conv2d_ckc if layer.conv2d_ckc is not None else self.ckc_hifi2
            ob_sh = ttnn.conv2d(
                input_tensor=x_flat,
                weight_tensor=layer.conv2d_w,
                bias_tensor=None,
                device=self.device,
                in_channels=cin,
                out_channels=3 * cout,
                batch_size=64,
                input_height=s,
                input_width=s,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                conv_config=layer.conv2d_cfg,
                compute_config=c2_ckc,
            )
            y_tile, ps1, ps2, ncores, n1_cnt, w1, w2 = self._depth_shift_add_stats(ob_sh, s, cout)
            ttnn.deallocate(ob_sh)
            scale, ebias = self._stats_finalize(ps1, ps2, gamma_f32, beta_f32, ncores, nvox)
            ttnn.deallocate(ps1)
            ttnn.deallocate(ps2)
            act = self._affine_silu(y_tile, scale, ebias)
            ttnn.deallocate(y_tile)
            ttnn.deallocate(scale)
            ttnn.deallocate(ebias)
            if return_tile:
                return act
            if return_both:
                skip_dram = ttnn.to_memory_config(act, ttnn.DRAM_MEMORY_CONFIG)
                act_rm = ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
                ttnn.deallocate(act)
                return ttnn.reshape(act_rm, (b, s, s, s, layer.out_pad)), skip_dram
            act_rm = ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
            ttnn.deallocate(act)
            return ttnn.reshape(act_rm, (b, s, s, s, layer.out_pad))

        # Stage 2a: s in (2, 4) -> custom im2col_3d + bfloat8_b matmul + 1-pass InstanceNorm+SiLU
        if s in (2, 4) and layer.w_im2col is not None and not return_both:
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x_rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
                if dealloc_in:
                    ttnn.deallocate(x)
                dealloc_xrm = True
            else:
                x_rm = x
                dealloc_xrm = dealloc_in
            x_col = self._im2col_3d_to_tile(x_rm, b, s, layer.in_pad)
            if dealloc_xrm:
                ttnn.deallocate(x_rm)
            y_tile = ttnn.matmul(
                x_col,
                layer.w_im2col,
                memory_config=l1,
                compute_kernel_config=self.ckc_hifi2_bf16,
                core_grid=self._cg,
            )
            ttnn.deallocate(x_col)
            out = self._instnorm_silu_small(
                y_tile, layer.gamma_f32, layer.beta_f32, b, s, layer.out_pad, return_tile=return_tile
            )
            ttnn.deallocate(y_tile)
            return out

        # Stage 2b: s == 8 -> HEIGHT_SHARDED conv2d + DSA + 1-pass InstanceNorm+SiLU
        if s == 8 and layer.conv2d_w is not None and not return_both:
            cin = layer.conv2d_in_ch
            cout = layer.out_pad
            if x.layout != ttnn.TILE_LAYOUT:
                x_src = ttnn.to_layout(ttnn.reshape(x, (1, 1, b * nvox, cin)), ttnn.TILE_LAYOUT, memory_config=l1)
                if dealloc_in:
                    ttnn.deallocate(x)
                dealloc_src = True
            else:
                x_src = x if tuple(x.shape) == (1, 1, b * nvox, cin) else ttnn.reshape(x, (1, 1, b * nvox, cin))
                dealloc_src = dealloc_in
            x_in_c = x_src if dealloc_src else ttnn.clone(x_src, memory_config=l1)
            ob_sh = ttnn.conv2d(
                input_tensor=x_in_c,
                weight_tensor=layer.conv2d_w,
                bias_tensor=None,
                device=self.device,
                in_channels=cin,
                out_channels=3 * cout,
                batch_size=b * s,
                input_height=s,
                input_width=s,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                conv_config=layer.conv2d_cfg,
                compute_config=layer.conv2d_ckc,
            )
            y_tile = self._depth_shift_add(ob_sh, b, s, cout)
            ttnn.deallocate(ob_sh)
            out = self._instnorm_silu_small(
                y_tile, layer.gamma_f32, layer.beta_f32, b, s, cout, return_tile=return_tile
            )
            ttnn.deallocate(y_tile)
            return out

        # Stage 3: s in (16, 32) -> full-batch conv2d + batched DSA+Stats + parallel StatsFin + batched AffSiLU
        if s in (16, 32) and layer.conv2d_w is not None:
            cin = layer.conv2d_in_ch
            cout = layer.out_pad
            if x.layout != ttnn.TILE_LAYOUT:
                x_src = ttnn.to_layout(ttnn.reshape(x, (1, 1, b * nvox, cin)), ttnn.TILE_LAYOUT, memory_config=l1)
                if dealloc_in:
                    ttnn.deallocate(x)
                dealloc_src = True
            else:
                x_src = x if tuple(x.shape) == (1, 1, b * nvox, cin) else ttnn.reshape(x, (1, 1, b * nvox, cin))
                dealloc_src = dealloc_in
            x_in_c = x_src if dealloc_src else ttnn.clone(x_src, memory_config=x_src.memory_config())
            ob_sh = ttnn.conv2d(
                input_tensor=x_in_c,
                weight_tensor=layer.conv2d_w,
                bias_tensor=None,
                device=self.device,
                in_channels=cin,
                out_channels=64 if layer.conv2d_packed16 else 3 * cout,
                batch_size=b * s,
                input_height=s,
                input_width=s,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                conv_config=layer.conv2d_cfg,
                compute_config=layer.conv2d_ckc,
            )
            y_tile, ps1, ps2, _ = self._dsa_stats_batched(
                ob_sh, b, s, cout, packed16=layer.conv2d_packed16, out_ch_offset=layer.out_ch_offset
            )
            ttnn.deallocate(ob_sh)
            sc, eb = self._stats_fin_batched(ps1, ps2, layer.gamma_f32, layer.beta_f32, b, s, cout)
            act = self._aff_silu_batched(y_tile, sc, eb, b, s, cout)
            ttnn.deallocate(y_tile)
            ttnn.deallocate(sc)
            ttnn.deallocate(eb)
            if return_tile:
                return act
            if return_both:
                skip_dram = ttnn.to_memory_config(act, ttnn.DRAM_MEMORY_CONFIG)
                act_rm = ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
                ttnn.deallocate(act)
                return ttnn.reshape(act_rm, (b, s, s, s, cout)), skip_dram
            act_rm = ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
            ttnn.deallocate(act)
            return ttnn.reshape(act_rm, (b, s, s, s, cout))

        if layer.conv2d_w is not None:
            y_tile = self._conv3d_via_2d(x, layer, b, dealloc_in=dealloc_in)
        else:
            cfg = ttnn.Conv3dConfig(
                weights_dtype=ttnn.bfloat16,
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
                T_out_block=layer.t_blk,
                H_out_block=layer.h_blk,
                W_out_block=layer.w_blk,
                C_out_block=layer.c_out_blk,
                C_in_block=layer.c_in_blk,
                compute_with_storage_grid_size=self.grid,
            )
            y = ttnn.experimental.conv3d(
                input_tensor=x,
                weight_tensor=layer.weight,
                bias_tensor=layer.bias,
                config=cfg,
                dtype=ttnn.bfloat16,
                output_channels=layer.out_pad,
                kernel_size=(3, 3, 3),
                stride=(1, 1, 1),
                padding=(1, 1, 1),
                padding_mode="zeros",
                groups=1,
                memory_config=l1,
                compute_kernel_config=self.ckc_hifi2,
            )
            if dealloc_in:
                ttnn.deallocate(x)
            y_2d = ttnn.reshape(y, (b, 1, nvox, layer.out_pad))
            y_tile = ttnn.to_layout(y_2d, ttnn.TILE_LAYOUT, memory_config=l1)
            ttnn.deallocate(y)

        # Fused L1-resident InstanceNorm3d(affine=True, eps=1e-5) + SiLU in TILE_LAYOUT
        silu_act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)]
        beta_use = (
            layer.beta_b8 if (b == 8 and layer.beta_b8 is not None) else
            layer.beta_b4 if (b == 4 and layer.beta_b4 is not None) else
            layer.beta_b2 if (b == 2 and layer.beta_b2 is not None) else
            layer.beta
        )
        if nvox % 32 == 0 and b == 1 and layer.out_pad == CHANNEL_ALIGN and nvox >= 64 * 64 * 64:
            mean = self._parallel_mean(y_tile, 1, nvox, layer.out_pad, mem_cfg=l1)
            neg_mean = ttnn.neg(mean, memory_config=l1)
            ttnn.deallocate(mean)
            xc = ttnn.linear(
                y_tile,
                ttnn.reshape(self._eye32, (CHANNEL_ALIGN, CHANNEL_ALIGN)),
                bias=ttnn.reshape(neg_mean, (1, CHANNEL_ALIGN)),
                memory_config=l1,
                compute_kernel_config=self.ckc_hifi2_bf16,
                core_grid=self._cg,
            )
            ttnn.deallocate(y_tile)
            ttnn.deallocate(neg_mean)
            xc2 = ttnn.square(xc, memory_config=l1)
            var = self._parallel_mean(xc2, 1, nvox, layer.out_pad, mem_cfg=l1)
            ttnn.deallocate(xc2)
            var_eps = ttnn.add(var, 1e-5, memory_config=l1)
            ttnn.deallocate(var)
            inv_std = ttnn.rsqrt(var_eps, memory_config=l1)
            ttnn.deallocate(var_eps)
            scale = ttnn.multiply(inv_std, layer.gamma, memory_config=l1)
            ttnn.deallocate(inv_std)
            diag_w = ttnn.multiply(self._eye32, scale, memory_config=l1)
            ttnn.deallocate(scale)
            pre = ttnn.linear(
                xc,
                ttnn.reshape(diag_w, (CHANNEL_ALIGN, CHANNEL_ALIGN)),
                bias=ttnn.reshape(layer.beta, (1, CHANNEL_ALIGN)),
                memory_config=l1,
                compute_kernel_config=self.ckc_hifi2_bf16,
                core_grid=self._cg,
            )
            ttnn.deallocate(xc)
            ttnn.deallocate(diag_w)
            act = ttnn.silu(pre, memory_config=l1)
            ttnn.deallocate(pre)
        elif nvox % 32 == 0 and nvox <= 512:
            y_t = ttnn.transpose(y_tile, -2, -1, memory_config=l1)
            ttnn.deallocate(y_tile)
            y_n = ttnn.layer_norm(y_t, epsilon=1e-5, memory_config=l1, compute_kernel_config=self.ckc_hifi2)
            ttnn.deallocate(y_t)
            y_tile = ttnn.transpose(y_n, -2, -1, memory_config=l1)
            ttnn.deallocate(y_n)
            ttnn.multiply_(y_tile, layer.gamma)
            ttnn.add_(y_tile, beta_use, activations=silu_act)
            act = y_tile
        elif nvox % 32 == 0:
            mean = self._parallel_mean(y_tile, b, nvox, layer.out_pad, mem_cfg=l1)
            ttnn.subtract_(y_tile, mean)
            ttnn.deallocate(mean)
            xc2 = ttnn.square(y_tile, memory_config=l1)
            var = self._parallel_mean(xc2, b, nvox, layer.out_pad, mem_cfg=l1)
            ttnn.deallocate(xc2)
            var_eps = ttnn.add(var, 1e-5, memory_config=l1)
            ttnn.deallocate(var)
            inv_std = ttnn.rsqrt(var_eps, memory_config=l1)
            ttnn.deallocate(var_eps)
            scale = ttnn.multiply(inv_std, layer.gamma, memory_config=l1)
            ttnn.deallocate(inv_std)
            ttnn.multiply_(y_tile, scale)
            ttnn.deallocate(scale)
            ttnn.add_(y_tile, beta_use, activations=silu_act)
            act = y_tile
        else:
            # Explicit masked reduction avoids reading physical TILE_LAYOUT padding rows
            inv_n = 1.0 / float(nvox)
            mask = self._vox_masks[nvox]
            s_val = ttnn.sum(y_tile, dim=2, keepdim=True, memory_config=l1, compute_kernel_config=self.ckc_hifi2)
            mean = ttnn.multiply(s_val, inv_n, memory_config=l1)
            ttnn.deallocate(s_val)
            xc_raw = ttnn.subtract(y_tile, mean, memory_config=l1)
            ttnn.deallocate(y_tile)
            ttnn.deallocate(mean)
            xc = ttnn.multiply(xc_raw, mask, memory_config=l1)
            ttnn.deallocate(xc_raw)
            xc2 = ttnn.square(xc, memory_config=l1)
            v_sum = ttnn.sum(xc2, dim=2, keepdim=True, memory_config=l1, compute_kernel_config=self.ckc_hifi2)
            ttnn.deallocate(xc2)
            var = ttnn.multiply(v_sum, inv_n, memory_config=l1)
            ttnn.deallocate(v_sum)
            var_eps = ttnn.add(var, 1e-5, memory_config=l1)
            ttnn.deallocate(var)
            inv_std = ttnn.rsqrt(var_eps, memory_config=l1)
            ttnn.deallocate(var_eps)
            scale = ttnn.multiply(inv_std, layer.gamma, memory_config=l1)
            ttnn.deallocate(inv_std)
            ttnn.multiply_(xc, scale)
            ttnn.deallocate(scale)
            ttnn.add_(xc, layer.beta, activations=silu_act)
            act = xc

        if return_tile:
            return act
        if return_both:
            skip_dram = ttnn.to_memory_config(act, ttnn.DRAM_MEMORY_CONFIG)
            act_rm = ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
            ttnn.deallocate(act)
            return ttnn.reshape(act_rm, (b, s, s, s, layer.out_pad)), skip_dram
        act_rm = ttnn.to_layout(act, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
        ttnn.deallocate(act)
        return ttnn.reshape(act_rm, (b, s, s, s, layer.out_pad))

    def _run_double_conv(
        self,
        x: Any,
        block: tuple[_TTConvNormAct, _TTConvNormAct],
        b: int,
        dealloc_in: bool = False,
        return_tile: bool = False,
        return_both: bool = False,
    ) -> Any:
        h = self._run_conv_norm_act(x, block[0], b, return_tile=(block[1].conv2d_w is not None), dealloc_in=dealloc_in)
        return self._run_conv_norm_act(h, block[1], b, return_tile=return_tile, return_both=return_both, dealloc_in=True)

    def _max_pool3d_2_slice(self, x: Any, b: int, s: int, c_pad: int) -> Any:
        """Fallback MaxPool3d(2) via slice+maximum when device has l1_small_size=0."""
        ttnn = self.ttnn
        hs = s // 2

        xw = ttnn.reshape(x, (1, b * s * s * hs, 2, c_pad))
        w0 = ttnn.slice(xw, [0, 0, 0, 0], [1, b * s * s * hs, 1, c_pad])
        w1 = ttnn.slice(xw, [0, 0, 1, 0], [1, b * s * s * hs, 2, c_pad])
        mw = ttnn.maximum(w0, w1)
        ttnn.deallocate(w0)
        ttnn.deallocate(w1)

        xh = ttnn.reshape(mw, (1, b * s * hs, 2, hs * c_pad))
        h0 = ttnn.slice(xh, [0, 0, 0, 0], [1, b * s * hs, 1, hs * c_pad])
        h1 = ttnn.slice(xh, [0, 0, 1, 0], [1, b * s * hs, 2, hs * c_pad])
        ttnn.deallocate(mw)
        mh = ttnn.maximum(h0, h1)
        ttnn.deallocate(h0)
        ttnn.deallocate(h1)

        xd = ttnn.reshape(mh, (1, b * hs, 2, hs * hs * c_pad))
        d0 = ttnn.slice(xd, [0, 0, 0, 0], [1, b * hs, 1, hs * hs * c_pad])
        d1 = ttnn.slice(xd, [0, 0, 1, 0], [1, b * hs, 2, hs * hs * c_pad])
        ttnn.deallocate(mh)
        md = ttnn.maximum(d0, d1)
        ttnn.deallocate(d0)
        ttnn.deallocate(d1)

        return ttnn.reshape(md, (b, hs, hs, hs, c_pad))

    def _max_pool3d_2(self, x: Any, b: int, s: int, c_pad: int, dram_tile: bool = False) -> Any:
        """Exact MaxPool3d(2) via two native ttnn.max_pool2d passes (H,W then D)."""
        ttnn = self.ttnn
        hs = s // 2
        if self._use_max_pool2d:
            try:
                flat = ttnn.reshape(x, (1, 1, b * s * s * s, c_pad))
                hw = ttnn.max_pool2d(
                    input_tensor=flat,
                    batch_size=b * s,
                    input_h=s,
                    input_w=s,
                    channels=c_pad,
                    kernel_size=[2, 2],
                    stride=[2, 2],
                    padding=[0, 0],
                    dilation=[1, 1],
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                d = ttnn.max_pool2d(
                    input_tensor=hw,
                    batch_size=b,
                    input_h=s,
                    input_w=hs * hs,
                    channels=c_pad,
                    kernel_size=[2, 1],
                    stride=[2, 1],
                    padding=[0, 0],
                    dilation=[1, 1],
                    memory_config=ttnn.DRAM_MEMORY_CONFIG if dram_tile else ttnn.L1_MEMORY_CONFIG,
                    output_layout=ttnn.TILE_LAYOUT if dram_tile else ttnn.ROW_MAJOR_LAYOUT,
                )
                ttnn.deallocate(hw)
                if dram_tile:
                    return ttnn.reshape(d, (b, hs, hs * hs, c_pad))
                return ttnn.reshape(d, (b, hs, hs, hs, c_pad))
            except RuntimeError as exc:
                if "L1_SMALL" not in str(exc):
                    raise
                self._use_max_pool2d = False
        return self._max_pool3d_2_slice(x, b, s, c_pad)

    def _trilinear_upsample_fused(self, x: Any, b: int, s: int, c_pad: int, return_tile: bool = False) -> Any:
        """Single-pass fused trilinear upsample (s -> 2s, align_corners=True) for s in {2,4,8,16}."""
        ttnn = self.ttnn
        from tt_cryo.primitives import core_split

        s2 = s * 2
        n_ct = c_pad // 32
        total_p = b * s2 * s2
        if return_tile:
            out = ttnn.allocate_tensor_on_device(
                (b, 1, s2 * s2 * s2, c_pad),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                self.device,
                ttnn.L1_MEMORY_CONFIG,
            )
        else:
            out = ttnn.allocate_tensor_on_device(
                (b, s2, s2, s2, c_pad),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.device,
                ttnn.L1_MEMORY_CONFIG,
            )
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(self.grid, total_p, 0)

        def _cb(idx: int, num_tiles: int) -> Any:
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)
            return ttnn.CBDescriptor(total_size=num_tiles * 2048, core_ranges=grid, format_descriptors=[fmt])

        cbs = [
            _cb(0, 1),
            _cb(1, 8 * n_ct),
            _cb(2, 4 * n_ct),
            _cb(3, n_ct),
            _cb(16, 2 * n_ct),
        ]
        if not return_tile:
            cbs.append(_cb(4, n_ct))

        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [first, per]
                        rt_c[cx][cy] = [first, per]
                        rt_w[cx][cy] = [first, per]
                        first += per

        r_path, c_path, w_path = self._tri_up_paths
        u_t = self._up_w_mats_small[s]
        ret_flag = 1 if return_tile else 0
        ct_r = (
            [s, n_ct]
            + list(ttnn.TensorAccessorArgs(u_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[u_t.buffer_address(), x.buffer_address()],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[s, n_ct, ret_flag],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[s, n_ct, ret_flag] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
            common_runtime_args=[out.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op([u_t, x, out], prog)
        return out

    def _trilinear_upsample_2(self, x: Any, b: int, s: int, c_pad: int, return_tile: bool = False) -> Any:
        """Exact separable trilinear upsampling (align_corners=True) in L1."""
        if (
            s in self._up_w_mats_small
            and c_pad % 32 == 0
            and x.layout == self.ttnn.ROW_MAJOR_LAYOUT
            and (not return_tile or s == 16)
        ):
            return self._trilinear_upsample_fused(x, b, s, c_pad, return_tile=return_tile)
        ttnn = self.ttnn
        l1 = ttnn.L1_MEMORY_CONFIG
        s2 = s * 2
        mat_t = self._up_mats_t[s]

        # 100% tile-aligned TILE-resident trilinear path for s=32 -> 64 when c_pad=32 and b in (1, 2)
        if return_tile and s == 32 and c_pad == 32 and b in self._up_mat32_w:
            if x.layout == ttnn.TILE_LAYOUT:
                x_w = ttnn.reshape(x, (1, b * 1024, 32, 32))
                dealloc_xw = False
            else:
                x_w = ttnn.to_layout(ttnn.reshape(x, (1, b * 1024, 32, 32)), ttnn.TILE_LAYOUT, memory_config=l1)
                dealloc_xw = True
            yw = ttnn.matmul(
                self._up_mat32_w[b],
                x_w,
                memory_config=l1,
                compute_kernel_config=self.ckc_hifi2,
                core_grid=self._cg,
            )
            if dealloc_xw:
                ttnn.deallocate(x_w)
            bd = b * 32
            yw4 = ttnn.reshape(yw, (bd, 32, 64, 32))
            # H-axis: 32 -> 64 (100% tile-aligned, exact align_corners=True)
            h_lo = ttnn.slice(yw4, [0, 0, 0, 0], [bd, 31, 64, 32], memory_config=l1)
            h_hi = ttnn.slice(yw4, [0, 1, 0, 0], [bd, 32, 64, 32], memory_config=l1)
            h_first = ttnn.slice(yw4, [0, 0, 0, 0], [bd, 1, 64, 32], memory_config=l1)
            h_last = ttnn.slice(yw4, [0, 31, 0, 0], [bd, 32, 64, 32], memory_config=l1)
            ttnn.deallocate(yw)
            diff_h = ttnn.subtract(h_hi, h_lo, memory_config=l1)
            ttnn.deallocate(h_hi)
            h1_d = ttnn.multiply(diff_h, self._up_a1_32, memory_config=l1)
            h1 = ttnn.add(h_lo, h1_d, memory_config=l1)
            ttnn.deallocate(h1_d)
            ttnn.multiply_(diff_h, self._up_a2_32)
            ttnn.add_(h_lo, diff_h)
            ttnn.deallocate(diff_h)
            h_mid_cat = ttnn.concat([h1, h_lo], dim=2, memory_config=l1)
            ttnn.deallocate(h1)
            ttnn.deallocate(h_lo)
            h_mid = ttnn.reshape(h_mid_cat, (bd, 62, 64, 32))
            yhw_cat = ttnn.concat([h_first, h_mid, h_last], dim=1, memory_config=l1)
            ttnn.deallocate(h_first)
            ttnn.deallocate(h_mid_cat)
            ttnn.deallocate(h_last)
            yhw = ttnn.reshape(yhw_cat, (b, 32, 4096, 32))
            # D-axis: 32 -> 64 (100% tile-aligned, exact align_corners=True)
            d_lo = ttnn.slice(yhw, [0, 0, 0, 0], [b, 31, 4096, 32], memory_config=l1)
            d_hi = ttnn.slice(yhw, [0, 1, 0, 0], [b, 32, 4096, 32], memory_config=l1)
            d_first = ttnn.slice(yhw, [0, 0, 0, 0], [b, 1, 4096, 32], memory_config=l1)
            d_last = ttnn.slice(yhw, [0, 31, 0, 0], [b, 32, 4096, 32], memory_config=l1)
            ttnn.deallocate(yhw_cat)
            diff_d = ttnn.subtract(d_hi, d_lo, memory_config=l1)
            ttnn.deallocate(d_hi)
            d1_d = ttnn.multiply(diff_d, self._up_a1_32, memory_config=l1)
            d1 = ttnn.add(d_lo, d1_d, memory_config=l1)
            ttnn.deallocate(d1_d)
            ttnn.multiply_(diff_d, self._up_a2_32)
            ttnn.add_(d_lo, diff_d)
            ttnn.deallocate(diff_d)
            d_mid_cat = ttnn.concat([d1, d_lo], dim=2, memory_config=l1)
            ttnn.deallocate(d1)
            ttnn.deallocate(d_lo)
            d_mid = ttnn.reshape(d_mid_cat, (b, 62, 4096, 32))
            out_cat = ttnn.concat([d_first, d_mid, d_last], dim=1, memory_config=l1)
            ttnn.deallocate(d_first)
            ttnn.deallocate(d_mid_cat)
            ttnn.deallocate(d_last)
            return ttnn.reshape(out_cat, (b, 1, 64 * 64 * 64, 32))

        # Axis W: (B, D, H, W, C) -> (B, D, H, C, W)
        p1 = ttnn.permute(x, (0, 1, 2, 4, 3), memory_config=l1)
        t1 = ttnn.to_layout(ttnn.reshape(p1, (1, 1, b * s * s * c_pad, s)), ttnn.TILE_LAYOUT, memory_config=l1)
        ttnn.deallocate(p1)
        y1 = ttnn.matmul(t1, mat_t, memory_config=l1, compute_kernel_config=self.ckc_hifi2, core_grid=self._cg)
        ttnn.deallocate(t1)
        r1 = ttnn.reshape(ttnn.to_layout(y1, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1), (b, s, s, c_pad, s2))
        ttnn.deallocate(y1)

        # Axis H: (B, D, H, C, 2W) -> (B, D, 2W, C, H)
        p2 = ttnn.permute(r1, (0, 1, 4, 3, 2), memory_config=l1)
        ttnn.deallocate(r1)
        t2 = ttnn.to_layout(ttnn.reshape(p2, (1, 1, b * s * s2 * c_pad, s)), ttnn.TILE_LAYOUT, memory_config=l1)
        ttnn.deallocate(p2)
        y2 = ttnn.matmul(t2, mat_t, memory_config=l1, compute_kernel_config=self.ckc_hifi2, core_grid=self._cg)
        ttnn.deallocate(t2)
        r2 = ttnn.reshape(ttnn.to_layout(y2, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1), (b, s, s2, c_pad, s2))
        ttnn.deallocate(y2)

        # Axis D: (B, D, 2W, C, 2H) -> (B, 2H, 2W, C, D)
        p3 = ttnn.permute(r2, (0, 4, 2, 3, 1), memory_config=l1)
        ttnn.deallocate(r2)
        t3 = ttnn.to_layout(ttnn.reshape(p3, (1, 1, b * s2 * s2 * c_pad, s)), ttnn.TILE_LAYOUT, memory_config=l1)
        ttnn.deallocate(p3)
        y3 = ttnn.matmul(t3, mat_t, memory_config=l1, compute_kernel_config=self.ckc_hifi2, core_grid=self._cg)
        ttnn.deallocate(t3)
        r3 = ttnn.reshape(ttnn.to_layout(y3, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1), (b, s2, s2, c_pad, s2))
        ttnn.deallocate(y3)

        # Restore channels-last: (B, 2H, 2W, C, 2D) -> (B, 2D, 2H, 2W, C)
        out = ttnn.permute(r3, (0, 4, 1, 2, 3), memory_config=l1)
        ttnn.deallocate(r3)
        if return_tile:
            out_t = ttnn.to_layout(ttnn.reshape(out, (b, 1, s2 * s2 * s2, c_pad)), ttnn.TILE_LAYOUT, memory_config=l1)
            ttnn.deallocate(out)
            return out_t
        return out


    def _dsa_stats_s64_p16(self, ob_sh: Any) -> Any:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        grid = info["grid"]
        p_pc = info["p_per_core"]
        ncores = info["ncores"]
        ps1, ps2 = info["ps1"], info["ps2"]
        y_sh = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, ncores * p_pc * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, info["y_mcfg"]
        )
        def _cb(idx: int, n: int, dt: Any = ttnn.bfloat16, ps: int = 2048) -> Any:
            return ttnn.CBDescriptor(total_size=n * ps, core_ranges=grid, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)])
        cbs = [
            _cb(0, 8), _cb(1, 8), _cb(2, 8), _cb(3, 1), _cb(4, 1),
            _cb(6, p_pc),
            ttnn.cb_descriptor_from_sharded_tensor(16, y_sh),
            _cb(17, 1, ttnn.float32, 4096), _cb(18, 1, ttnn.float32, 4096),
            ttnn.cb_descriptor_from_sharded_tensor(24, ob_sh),
        ]
        r_p, c_p, w_p = self._s23_paths["dsa_s64_p16"]
        ct_w = list(ttnn.TensorAccessorArgs(ps1).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(ps2).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ttnn.TensorAccessorArgs(ob_sh).get_compile_time_args(),
                                      common_runtime_args=[ob_sh.buffer_address()], runtime_args=info["rt_dsa"], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_dsa"],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ct_w, common_runtime_args=[ps1.buffer_address(), ps2.buffer_address()],
                                      runtime_args=info["rt_dsa"], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([ob_sh, y_sh, ps1, ps2], prog)
        return y_sh

    def _stats_fin_s64_p16(self, gamma_f32: Any, beta_f32: Any) -> tuple[Any, Any]:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        ps1, ps2, n_pt = info["ps1"], info["ps2"], info["n_ptiles"]
        g0 = self._c0_grid
        sc = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG)
        eb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.L1_MEMORY_CONFIG)
        def _cb(idx: int, n: int, dt: Any = ttnn.bfloat16, ps: int = 2048) -> Any:
            return ttnn.CBDescriptor(total_size=n * ps, core_ranges=g0, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)])
        cbs = [
            _cb(0, n_pt, ttnn.float32, 4096), _cb(1, n_pt, ttnn.float32, 4096),
            _cb(2, 1, ttnn.float32, 4096), _cb(3, 1, ttnn.float32, 4096),
            _cb(4, 1, ttnn.float32, 4096), _cb(5, 1, ttnn.float32, 4096), _cb(6, 1, ttnn.float32, 4096),
            _cb(16, 1), _cb(17, 1),
        ]
        inv_n_bits = struct.unpack("<I", struct.pack("<f", 1.0 / 262144.0))[0]
        eps_bits = struct.unpack("<I", struct.pack("<f", 1e-5))[0]
        r_p, c_p, w_p = self._s23_paths["sfin_s64_p16"]
        ct_r = (list(ttnn.TensorAccessorArgs(ps1).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(ps2).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(gamma_f32).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(beta_f32).get_compile_time_args()))
        ct_w = list(ttnn.TensorAccessorArgs(sc).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=g0,
                                      compile_time_args=ct_r, common_runtime_args=[ps1.buffer_address(), ps2.buffer_address(), gamma_f32.buffer_address(), beta_f32.buffer_address(), n_pt, inv_n_bits, eps_bits],
                                      runtime_args=[], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=g0,
                                      compile_time_args=[], common_runtime_args=[n_pt], runtime_args=[],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=g0,
                                      compile_time_args=ct_w, common_runtime_args=[sc.buffer_address(), eb.buffer_address()],
                                      runtime_args=[], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([ps1, ps2, gamma_f32, beta_f32, sc, eb], prog)
        return sc, eb

    def _aff_silu_s64_p16_sh(self, y_sh: Any, sc: Any, eb: Any) -> Any:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        grid = info["grid"]
        act_sh = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, info["ncores"] * info["shard_rt"] * 32, 16]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, info["act16_mcfg"]
        )
        def _cb(idx: int, n: int) -> Any:
            return ttnn.CBDescriptor(total_size=n * 2048, core_ranges=grid, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)])
        cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(0, y_sh),
            _cb(1, 1), _cb(2, 1), _cb(3, 1), _cb(4, 1), _cb(16, 16),
            ttnn.cb_descriptor_from_sharded_tensor(25, act_sh),
        ]
        r_p, c_p, w_p = self._s23_paths["aff_s64_p16_sh"]
        ct_r = list(ttnn.TensorAccessorArgs(sc).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ct_r, common_runtime_args=[sc.buffer_address(), eb.buffer_address()],
                                      runtime_args=[], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_aff"],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_aff"], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([y_sh, sc, eb, act_sh], prog)
        return act_sh

    def _inc1_aff_skip_s64_p16(self, y_sh: Any, sc: Any, eb: Any) -> tuple[Any, Any]:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        grid = info["grid"]
        act_p16 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, info["ncores"] * info["p_per_core"] * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, info["y_mcfg"]
        )
        skip0 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 4096 * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
        )
        def _cb(idx: int, n: int) -> Any:
            return ttnn.CBDescriptor(total_size=n * 2048, core_ranges=grid, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)])
        cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(0, y_sh),
            _cb(1, 1), _cb(2, 1), _cb(3, 1), _cb(4, 1),
            ttnn.cb_descriptor_from_sharded_tensor(16, act_p16),
        ]
        r_p, c_p, w_p = self._s23_paths["inc1_aff_skip_p16"]
        ct_r = list(ttnn.TensorAccessorArgs(sc).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ct_r, common_runtime_args=[sc.buffer_address(), eb.buffer_address()],
                                      runtime_args=[], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_inc1"],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ttnn.TensorAccessorArgs(skip0).get_compile_time_args(),
                                      common_runtime_args=[skip0.buffer_address()], runtime_args=info["rt_inc1"], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([y_sh, sc, eb, act_p16, skip0], prog)
        return act_p16, skip0

    def _mp3d_s64_p16_to_buf(self, act_p16: Any, pooled_all: Any, batch_k: int) -> None:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        g_all = info["grid_all"]
        max_nt = max(a[1][1] for a in info["rt_mp"])
        def _cb(idx: int, n: int) -> Any:
            return ttnn.CBDescriptor(total_size=n * 2048, core_ranges=g_all, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)])
        cbs = [_cb(0, 16), _cb(1, max_nt), _cb(2, max_nt), _cb(3, max_nt), _cb(17, max_nt)]
        r_p, c_p, w_p = self._s23_paths["mp3d_s64_p16"]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=g_all,
                                      compile_time_args=ttnn.TensorAccessorArgs(act_p16).get_compile_time_args(),
                                      common_runtime_args=[act_p16.buffer_address()], runtime_args=info["rt_mp"], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=g_all,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_mp"],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=g_all,
                                      compile_time_args=ttnn.TensorAccessorArgs(pooled_all).get_compile_time_args(),
                                      common_runtime_args=[pooled_all.buffer_address(), batch_k], runtime_args=info["rt_mp"], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([act_p16, pooled_all], prog)

    def _upsample_add_s64_p16_sh(self, h_all: Any, skip0_p16: Any, batch_k: int) -> Any:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        grid = info["grid"]
        cat_sh = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, info["ncores"] * info["shard_rt"] * 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, info["act_mcfg"]
        )
        def _cb(idx: int, n: int) -> Any:
            return ttnn.CBDescriptor(total_size=n * 2048, core_ranges=grid, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048)])
        cbs = [_cb(0, 2), _cb(1, 16), _cb(2, info["p_per_core"]), _cb(3, info["p_per_core"]), ttnn.cb_descriptor_from_sharded_tensor(16, cat_sh)]
        r_p, c_p, w_p = self._s23_paths["up_add_s64_p16"]
        u_t = self._up_w_mat_32_64
        ct_r = list(ttnn.TensorAccessorArgs(u_t).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(h_all).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ct_r, common_runtime_args=[u_t.buffer_address(), h_all.buffer_address(), batch_k * 1024],
                                      runtime_args=info["rt_up"], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_up"],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ttnn.TensorAccessorArgs(skip0_p16).get_compile_time_args(),
                                      common_runtime_args=[skip0_p16.buffer_address()], runtime_args=info["rt_up"], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([u_t, h_all, skip0_p16, cat_sh], prog)
        return cat_sh

    def _up4_epilogue_outc_dram(self, y_sh: Any, sc: Any, eb: Any, y_all: Any, batch_k: int) -> None:
        ttnn = self.ttnn
        info = self._s64_sh_info
        assert info is not None
        grid = info["grid"]
        p_pc = info["p_per_core"]
        def _cb(idx: int, n: int, ps: int = 2048) -> Any:
            return ttnn.CBDescriptor(total_size=n * ps, core_ranges=grid, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=ps)])
        cbs = [
            ttnn.cb_descriptor_from_sharded_tensor(0, y_sh),
            _cb(1, 1), _cb(2, 1), _cb(3, 1), _cb(4, 1), _cb(5, 1), _cb(6, 1), _cb(7, 1),
            _cb(8, 8), _cb(16, 16), _cb(17, p_pc // 4, ps=1024),
        ]
        r_p, c_p, w_p = self._s23_paths["up4_epilogue_outc"]
        ct_r = (list(ttnn.TensorAccessorArgs(sc).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(eb).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(self._outc_w_p16).get_compile_time_args()) + list(ttnn.TensorAccessorArgs(self._outc_b_p16).get_compile_time_args()))
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(kernel_source=r_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ct_r, common_runtime_args=[sc.buffer_address(), eb.buffer_address(), self._outc_w_p16.buffer_address(), self._outc_b_p16.buffer_address()],
                                      runtime_args=[], config=ttnn.ReaderConfigDescriptor()),
                ttnn.KernelDescriptor(kernel_source=c_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=[], common_runtime_args=[], runtime_args=info["rt_up4"],
                                      config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi2)),
                ttnn.KernelDescriptor(kernel_source=w_p, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
                                      compile_time_args=ttnn.TensorAccessorArgs(y_all).get_compile_time_args(),
                                      common_runtime_args=[y_all.buffer_address(), batch_k], runtime_args=info["rt_up4"], config=ttnn.WriterConfigDescriptor()),
            ], semaphores=[], cbs=cbs,
        )
        ttnn.generic_op([y_sh, sc, eb, self._outc_w_p16, self._outc_b_p16, y_all], prog)

    def _run_s64_conv_p16(self, x_sh: Any, layer: _TTConvNormAct) -> tuple[Any, Any, Any]:
        ttnn = self.ttnn
        ob_sh = ttnn.conv2d(
            input_tensor=x_sh,
            weight_tensor=layer.conv2d_w,
            bias_tensor=None,
            device=self.device,
            in_channels=layer.conv2d_in_ch,
            out_channels=64,
            batch_size=64,
            input_height=64,
            input_width=64,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            conv_config=layer.conv2d_cfg_presharded or layer.conv2d_cfg,
            compute_config=layer.conv2d_ckc,
        )
        y_sh = self._dsa_stats_s64_p16(ob_sh)
        ttnn.deallocate(ob_sh)
        sc, eb = self._stats_fin_s64_p16(layer.gamma_f32, layer.beta_f32)
        return y_sh, sc, eb

    def _run_s64_in_chunk(self, x_chunk: Any, sub_b: int, dealloc_in: bool = True, pool_dram_tile: bool = False) -> tuple[Any, Any]:
        ttnn = self.ttnn
        l1 = ttnn.L1_MEMORY_CONFIG
        dram = ttnn.DRAM_MEMORY_CONFIG
        s = self.block_size
        if self.inc[0].conv2d_w is not None and s == 64:
            x_tt = x_chunk
            in_dealloc = dealloc_in
        else:
            x_pad = ttnn.pad(x_chunk, [(0, 0), (0, 0), (0, CHANNEL_ALIGN - 2), (0, 0)], 0.0, memory_config=l1)
            if dealloc_in:
                ttnn.deallocate(x_chunk)
            x_tile = ttnn.to_layout(x_pad, ttnn.TILE_LAYOUT, memory_config=l1)
            ttnn.deallocate(x_pad)
            x_t = ttnn.transpose(x_tile, 2, 3, memory_config=l1)
            ttnn.deallocate(x_tile)
            x_rm = ttnn.to_layout(x_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
            ttnn.deallocate(x_t)
            x_tt = ttnn.reshape(x_rm, (sub_b, s, s, s, CHANNEL_ALIGN))
            in_dealloc = True
        if self._use_add_skip_merge and s == 64 and sub_b == 1 and align_channels(self.width) == 32:
            h_tile = self._run_double_conv(x_tt, self.inc, sub_b, dealloc_in=in_dealloc, return_tile=True)
            skip0 = ttnn.to_memory_config(h_tile, dram)
            pooled = self._max_pool3d_2_tile_fused(h_tile, dram_tile=pool_dram_tile)
            ttnn.deallocate(h_tile)
            return pooled, skip0
        if self._use_add_skip_merge:
            h, skip0 = self._run_double_conv(x_tt, self.inc, sub_b, dealloc_in=in_dealloc, return_both=True)
        else:
            h = self._run_double_conv(x_tt, self.inc, sub_b, dealloc_in=in_dealloc)
            skip0 = ttnn.to_memory_config(h, dram)
        pooled = self._max_pool3d_2(h, sub_b, s, align_channels(self.width), dram_tile=pool_dram_tile)
        ttnn.deallocate(h)
        return pooled, skip0

    def _run_s64_out_chunk(self, h_chunk: Any, skip0: Any, sub_b: int, dealloc_h: bool = True, y_all: Any = None, batch_k: int = 0) -> Any:
        ttnn = self.ttnn
        l1 = ttnn.L1_MEMORY_CONFIG
        dram = ttnn.DRAM_MEMORY_CONFIG
        s = self.block_size
        cur_s = s // 2
        cur_ch = self.up[self.depth - 2][1].out_ch if self.depth >= 2 else self.down[0][1].out_ch
        if self._use_add_skip_merge:
            if s == 64 and cur_s == 32 and sub_b == 1 and align_channels(cur_ch) == 32:
                up_tile = self._upsample_add_s64_fused(h_chunk, skip0)
                if dealloc_h:
                    ttnn.deallocate(h_chunk)
                ttnn.deallocate(skip0)
            else:
                up_tile = self._trilinear_upsample_2(h_chunk, sub_b, cur_s, align_channels(cur_ch), return_tile=True)
                if dealloc_h:
                    ttnn.deallocate(h_chunk)
                ttnn.add_(up_tile, skip0)
                ttnn.deallocate(skip0)
            if self.up[self.depth - 1][0].conv2d_w is not None:
                cat = up_tile
            else:
                cat_rm = ttnn.to_layout(up_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
                ttnn.deallocate(up_tile)
                cat = ttnn.reshape(cat_rm, (sub_b, s, s, s, CHANNEL_ALIGN))
        else:
            up_h = self._trilinear_upsample_2(h_chunk, sub_b, cur_s, align_channels(cur_ch))
            if dealloc_h:
                ttnn.deallocate(h_chunk)
            skip_ch = self.width
            skip_pad = align_channels(skip_ch)
            cur_pad = align_channels(cur_ch)
            if skip_ch < skip_pad or cur_ch < cur_pad:
                if skip_ch < skip_pad:
                    skip_s = ttnn.slice(skip0, [0, 0, 0, 0, 0], [sub_b, s, s, s, skip_ch])
                    ttnn.deallocate(skip0)
                else:
                    skip_s = skip0
                if cur_ch < cur_pad:
                    up_s = ttnn.slice(up_h, [0, 0, 0, 0, 0], [sub_b, s, s, s, cur_ch])
                    ttnn.deallocate(up_h)
                else:
                    up_s = up_h
                cat = ttnn.concat([skip_s, up_s], dim=-1, memory_config=l1)
                ttnn.deallocate(skip_s)
                ttnn.deallocate(up_s)
            else:
                cat = ttnn.concat([skip0, up_h], dim=-1, memory_config=l1)
                ttnn.deallocate(skip0)
                ttnn.deallocate(up_h)

        h_2d = self._run_double_conv(cat, self.up[self.depth - 1], sub_b, dealloc_in=True, return_tile=True)
        # outc: 1x1x1 linear projection (16->2, padded 32->32) on full core grid, direct slice (no transpose)
        y_2d = ttnn.linear(
            h_2d,
            self._outc_w,
            bias=self._outc_b,
            transpose_b=True,
            memory_config=l1,
            compute_kernel_config=self.ckc_hifi2,
            core_grid=self._cg,
        )
        ttnn.deallocate(h_2d)
        if s == 64:
            if sub_b == 1 and y_all is not None:
                self._pack_out_2ch_dram(y_2d, y_all, batch_k)
                ttnn.deallocate(y_2d)
                return y_all
            y_4d = ttnn.reshape(y_2d, (sub_b, 1024, 256, 32))
            y_t = ttnn.transpose(y_4d, 2, 3, memory_config=l1)
            ttnn.deallocate(y_2d)
            y_rm = ttnn.to_layout(y_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
            ttnn.deallocate(y_t)
            y_2ch = ttnn.slice(y_rm, [0, 0, 0, 0], [sub_b, 1024, 2, 256], memory_config=dram)
            ttnn.deallocate(y_rm)
            return y_2ch
        y_rm = ttnn.to_layout(y_2d, ttnn.ROW_MAJOR_LAYOUT, memory_config=l1)
        ttnn.deallocate(y_2d)
        y_2ch = ttnn.slice(y_rm, [0, 0, 0, 0], [sub_b, 1, s * s * s, 2], memory_config=dram)
        ttnn.deallocate(y_rm)
        return ttnn.reshape(y_2ch, (sub_b, 1, (s * s * s) // 256, 512))

    def _forward_device(self, x_raw: Any, b: int = 1, dealloc_input: bool = False) -> Any:
        """Execute the full 3D U-Net on device from `(b, s, 2, s*s)` ROW_MAJOR input to `(b, 1, s^3, 2)` output."""
        ttnn = self.ttnn
        l1 = ttnn.L1_MEMORY_CONFIG
        dram = ttnn.DRAM_MEMORY_CONFIG
        s = self.block_size

        # Split-batching: s=64 stages run in L1-resident sub_b=1 micro-chunks while s<=32 trunk runs at full b.
        use_fast_unpack = (
            s == 64
            and self.inc[0].conv2d_in_shard_spec is not None
            and x_raw.layout == ttnn.ROW_MAJOR_LAYOUT
            and tuple(x_raw.shape) == (b, 1, 1024, 512)
        )
        use_stage4_s64 = (self._s64_sh_info is not None and use_fast_unpack)
        if use_stage4_s64:
            pooled = ttnn.allocate_tensor_on_device(
                ttnn.Shape([b, 1, 32768, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, dram if b > 8 else l1
            )
            skip0_chunks: list[Any] = []
            for k in range(b):
                x_k = self._unpack_s64_in_sharded(x_raw, k)
                y0_sh, sc0, eb0 = self._run_s64_conv_p16(x_k, self.inc[0])
                act0_sh = self._aff_silu_s64_p16_sh(y0_sh, sc0, eb0)
                ttnn.deallocate(y0_sh); ttnn.deallocate(sc0); ttnn.deallocate(eb0)
                y1_sh, sc1, eb1 = self._run_s64_conv_p16(act0_sh, self.inc[1])
                act1_p16, s0_k = self._inc1_aff_skip_s64_p16(y1_sh, sc1, eb1)
                ttnn.deallocate(y1_sh); ttnn.deallocate(sc1); ttnn.deallocate(eb1)
                self._mp3d_s64_p16_to_buf(act1_p16, pooled, k)
                ttnn.deallocate(act1_p16)
                skip0_chunks.append(s0_k)
            if dealloc_input:
                ttnn.deallocate(x_raw)
            if pooled.memory_config() != l1:
                pooled_l1 = ttnn.to_memory_config(pooled, l1)
                ttnn.deallocate(pooled)
                pooled = pooled_l1
        elif s == 64 and b > 1:
            pooled_chunks: list[Any] = []
            skip0_chunks = []
            for k in range(b):
                if use_fast_unpack:
                    x_k = self._unpack_s64_in_sharded(x_raw, k)
                else:
                    x_k = ttnn.slice(x_raw, [k, 0, 0, 0], [k + 1, 1, (s * s * s) // 256, 512], memory_config=l1)
                p_k, s0_k = self._run_s64_in_chunk(x_k, sub_b=1, dealloc_in=True, pool_dram_tile=self._use_max_pool2d)
                if p_k.memory_config() != dram:
                    pooled_chunks.append(ttnn.to_memory_config(p_k, dram))
                    ttnn.deallocate(p_k)
                else:
                    pooled_chunks.append(p_k)
                skip0_chunks.append(s0_k)
            if dealloc_input:
                ttnn.deallocate(x_raw)
            pooled = ttnn.concat(pooled_chunks, dim=0, memory_config=dram if b > 4 else l1)
            for p_k in pooled_chunks:
                ttnn.deallocate(p_k)
        else:
            if use_fast_unpack and b == 1:
                x_0 = self._unpack_s64_in_sharded(x_raw, 0)
                if dealloc_input:
                    ttnn.deallocate(x_raw)
                pooled, skip0_single = self._run_s64_in_chunk(x_0, sub_b=1, dealloc_in=True)
            else:
                pooled, skip0_single = self._run_s64_in_chunk(x_raw, sub_b=b, dealloc_in=dealloc_input)
            skip0_chunks = [skip0_single]

        # Run s<=32 encoder/bottleneck at full batch b
        skips_low: list[tuple[Any, int, int]] = []
        cur_s = s // 2
        tile_s32_skip = (s == 64 and self.down[0][1].out_ch == align_channels(self.down[0][1].out_ch))
        if tile_s32_skip:
            h, skip0_32 = self._run_double_conv(pooled, self.down[0], b, dealloc_in=True, return_both=True)
        else:
            h = self._run_double_conv(pooled, self.down[0], b, dealloc_in=True)
            skip0_32 = None
        cur_ch = self.down[0][1].out_ch
        for i in range(1, self.depth):
            skip_d = skip0_32 if (i == 1 and skip0_32 is not None) else (h if (i >= 2 and b <= 8) else ttnn.to_memory_config(h, dram))
            skips_low.append((skip_d, cur_ch, align_channels(cur_ch)))
            pooled_i = self._max_pool3d_2(h, b, cur_s, align_channels(cur_ch))
            if skip_d is not h:
                ttnn.deallocate(h)
            cur_s //= 2
            h = self._run_double_conv(pooled_i, self.down[i], b, dealloc_in=True)
            cur_ch = self.down[i][1].out_ch

        # Run s<=32 decoder at full batch b
        for i, (skip, skip_ch, skip_pad) in enumerate(reversed(skips_low)):
            is_pre_last = (i == len(skips_low) - 1) and self._use_add_skip_merge
            use_tile_cat = (skip.layout == ttnn.TILE_LAYOUT and skip_ch == skip_pad and cur_ch == align_channels(cur_ch))
            up_h = self._trilinear_upsample_2(h, b, cur_s, align_channels(cur_ch), return_tile=use_tile_cat)
            ttnn.deallocate(h)
            cur_s *= 2
            cur_pad = align_channels(cur_ch)
            if skip_ch < skip_pad or cur_ch < cur_pad:
                if skip_ch < skip_pad:
                    skip_s = ttnn.slice(skip, [0, 0, 0, 0, 0], [b, cur_s, cur_s, cur_s, skip_ch])
                    ttnn.deallocate(skip)
                else:
                    skip_s = skip
                if cur_ch < cur_pad:
                    up_s = ttnn.slice(up_h, [0, 0, 0, 0, 0], [b, cur_s, cur_s, cur_s, cur_ch])
                    ttnn.deallocate(up_h)
                else:
                    up_s = up_h
                cat = ttnn.concat([skip_s, up_s], dim=-1, memory_config=l1)
                ttnn.deallocate(skip_s)
                ttnn.deallocate(up_s)
            else:
                cat = ttnn.concat([skip, up_h], dim=-1, memory_config=l1)
                ttnn.deallocate(skip)
                ttnn.deallocate(up_h)
            h = self._run_double_conv(cat, self.up[i], b, dealloc_in=True, return_tile=is_pre_last)
            cur_ch = self.up[i][1].out_ch

        # Run s=64 decoder + outc in L1-resident sub_b=1 micro-chunks (or single chunk for b==1)
        if s == 64:
            y_all = ttnn.allocate_tensor_on_device(
                ttnn.Shape([b, 1024, 2, 256]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.device,
                dram,
            )
            if use_stage4_s64:
                h_src = ttnn.to_memory_config(h, dram) if b > 8 else h
                if h_src is not h:
                    ttnn.deallocate(h)
                up_last = self.up[self.depth - 1]
                for k in range(b):
                    cat_sh = self._upsample_add_s64_p16_sh(h_src, skip0_chunks[k], k)
                    ttnn.deallocate(skip0_chunks[k])
                    y0_sh, sc0, eb0 = self._run_s64_conv_p16(cat_sh, up_last[0])
                    act0_sh = self._aff_silu_s64_p16_sh(y0_sh, sc0, eb0)
                    ttnn.deallocate(y0_sh); ttnn.deallocate(sc0); ttnn.deallocate(eb0)
                    y1_sh, sc1, eb1 = self._run_s64_conv_p16(act0_sh, up_last[1])
                    self._up4_epilogue_outc_dram(y1_sh, sc1, eb1, y_all, k)
                    ttnn.deallocate(y1_sh); ttnn.deallocate(sc1); ttnn.deallocate(eb1)
                ttnn.deallocate(h_src)
                return y_all
            if b > 1:
                h_dram = ttnn.to_memory_config(h, dram)
                ttnn.deallocate(h)
                for k in range(b):
                    if h_dram.layout == ttnn.TILE_LAYOUT:
                        h_k = ttnn.slice(h_dram, [k, 0, 0, 0], [k + 1, 1, cur_s * cur_s * cur_s, align_channels(cur_ch)], memory_config=l1)
                    else:
                        h_k = ttnn.slice(h_dram, [k, 0, 0, 0, 0], [k + 1, cur_s, cur_s, cur_s, align_channels(cur_ch)], memory_config=l1)
                    self._run_s64_out_chunk(h_k, skip0_chunks[k], sub_b=1, dealloc_h=True, y_all=y_all, batch_k=k)
                ttnn.deallocate(h_dram)
            else:
                self._run_s64_out_chunk(h, skip0_chunks[0], sub_b=1, dealloc_h=True, y_all=y_all, batch_k=0)
            return y_all
        return self._run_s64_out_chunk(h, skip0_chunks[0], sub_b=b, dealloc_h=True)

    def _prepare_block_host(
        self, grid: torch.Tensor, local_std: torch.Tensor
    ) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = int(grid.shape[0])
        s = self.block_size
        std = torch.std(grid, (-1, -2, -3), keepdim=True)
        mean = torch.mean(grid, (-1, -2, -3), keepdim=True)
        grid_standard = (grid - mean) / (std + 1e-12)
        if s == 64:
            inp = (
                torch.stack([grid_standard.reshape(b, s, s * s), local_std.reshape(b, s, s * s)], dim=-1)
                .to(torch.bfloat16)
                .contiguous()
                .reshape(b, 1, (s * s * s) // 256, 512)
            )
        else:
            inp = (
                torch.stack([grid_standard.reshape(b, s, s * s), local_std.reshape(b, s, s * s)], dim=2)
                .to(torch.bfloat16)
                .contiguous()
            )
        return inp, grid_standard, mean, std

    def _ensure_trace(self, inp_torch: torch.Tensor, b: int = 1) -> bool:
        if b in self._traces:
            return True
        if b in self._trace_failed:
            return False
        ttnn = self.ttnn
        try:
            # Pre-allocate input buffers and warm up b=8, 4, 2, 1 on first trace capture
            # so any single-block warmup warms all multi-block traces and host output buffers.
            batch_list = [8, 4, 2, 1] if (self.block_size == 64 and not self._traces) else [b]
            in_devs: dict[int, Any] = {}
            for bb in batch_list:
                if bb == b:
                    inp_h = (
                        inp_torch
                        if isinstance(inp_torch, ttnn.Tensor)
                        else ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                    )
                else:
                    dummy_t = torch.zeros((bb, 1, (64 * 64 * 64) // 256, 512), dtype=torch.bfloat16)
                    inp_h = ttnn.from_torch(dummy_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                in_d = ttnn.allocate_tensor_on_device(inp_h.spec, self.device)
                ttnn.copy_host_to_device_tensor(inp_h, in_d)
                y_warm = self._forward_device(in_d, b=bb, dealloc_input=False)
                ttnn.deallocate(y_warm)
                in_devs[bb] = in_d
            ttnn.synchronize_device(self.device)
            for bb in batch_list:
                in_d = in_devs[bb]
                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                y_out = self._forward_device(in_d, b=bb, dealloc_input=False)
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                ttnn.synchronize_device(self.device)
                self._traces[bb] = (tid, in_d, y_out)
                if bb not in self._out_hosts:
                    h_t = torch.empty(tuple(y_out.shape), dtype=torch.bfloat16)
                    h_tt = ttnn.from_torch(h_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                    self._out_hosts[bb] = (h_t, h_tt)
            return True
        except Exception:
            self._trace_failed.add(b)
            return False

    def _ensure_trace_2cq(self, inp_torch: torch.Tensor, b: int = 1) -> bool:
        if not self._multi_cq:
            return False
        if b in self._traces_2cq:
            return True
        if b in self._trace_failed:
            return False
        ttnn = self.ttnn
        try:
            batch_list = [8, 4, 2, 1] if (self.block_size == 64 and not self._traces_2cq) else [b]
            in_pairs: dict[int, tuple[Any, Any]] = {}
            for bb in batch_list:
                if bb == b:
                    inp_h = (
                        inp_torch
                        if isinstance(inp_torch, ttnn.Tensor)
                        else ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                    )
                else:
                    dummy_t = torch.zeros((bb, 1, (64 * 64 * 64) // 256, 512), dtype=torch.bfloat16)
                    inp_h = ttnn.from_torch(dummy_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                in_d0 = ttnn.allocate_tensor_on_device(
                    inp_h.shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                )
                in_d1 = ttnn.allocate_tensor_on_device(
                    inp_h.shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                )
                ttnn.copy_host_to_device_tensor(inp_h, in_d0)
                y_w0 = self._forward_device(in_d0, b=bb, dealloc_input=False)
                ttnn.deallocate(y_w0)
                ttnn.copy_host_to_device_tensor(inp_h, in_d1)
                y_w1 = self._forward_device(in_d1, b=bb, dealloc_input=False)
                ttnn.deallocate(y_w1)
                in_pairs[bb] = (in_d0, in_d1)
            ttnn.synchronize_device(self.device)
            for bb in batch_list:
                in_d0, in_d1 = in_pairs[bb]
                tid0 = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    y_out0 = self._forward_device(in_d0, b=bb, dealloc_input=False)
                finally:
                    ttnn.end_trace_capture(self.device, tid0, cq_id=0)
                ttnn.synchronize_device(self.device)
                tid1 = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    y_out1 = self._forward_device(in_d1, b=bb, dealloc_input=False)
                finally:
                    ttnn.end_trace_capture(self.device, tid1, cq_id=0)
                ttnn.synchronize_device(self.device)
                self._traces_2cq[bb] = ((tid0, tid1), (in_d0, in_d1), (y_out0, y_out1))
                if bb not in self._out_hosts_2cq:
                    hosts = []
                    for _ in range(2):
                        h_t = torch.empty(tuple(y_out0.shape), dtype=torch.bfloat16)
                        h_tt = ttnn.from_torch(h_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                        hosts.append((h_t, h_tt))
                    self._out_hosts_2cq[bb] = hosts
            return True
        except Exception:
            self._trace_failed.add(b)
            return False

    def submit_block_async(self, inp_torch: torch.Tensor, b: int = 1) -> Any:
        """Upload prepared `(b, s, 2, s*s)` bf16 batch and launch trace asynchronously if available."""
        ttnn = self.ttnn
        if self._ensure_trace(inp_torch, b=b):
            tid, in_dev, _ = self._traces[b]
            inp_host = (
                inp_torch
                if isinstance(inp_torch, ttnn.Tensor)
                else ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            )
            ttnn.copy_host_to_device_tensor(inp_host, in_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            return None
        x_raw = ttnn.from_torch(inp_torch, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
        return self._forward_device(x_raw, b=b, dealloc_input=True)

    def read_block_raw(self, pending_out: Any, b: int = 1) -> torch.Tensor:
        ttnn = self.ttnn
        if pending_out is None:
            _, _, out_dev = self._traces[b]
            if b not in self._out_hosts:
                y_t = ttnn.to_torch(out_dev)
                h_t = torch.empty_like(y_t)
                h_tt = ttnn.from_torch(h_t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                self._out_hosts[b] = (h_t, h_tt)
                return y_t
            h_t, h_tt = self._out_hosts[b]
            ttnn.copy_device_to_host_tensor(out_dev, h_tt, blocking=True)
            return ttnn.to_torch(h_tt)
        y_raw = ttnn.to_torch(pending_out)
        ttnn.deallocate(pending_out)
        return y_raw

    def read_block_output(
        self,
        pending_out: Any,
        grid_standard: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        b: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.block_size
        if s == 64:
            y_host = self.read_block_raw(pending_out, b=b).float().reshape(b, 1024, 2, 256)
            delta = y_host[:, :, 0, :].reshape(b, s, s, s)
            mask_logit = y_host[:, :, 1, :].reshape(b, s, s, s)
        else:
            y_host = self.read_block_raw(pending_out, b=b).float().reshape(b, s, s, s, 2)
            delta = y_host[..., 0]
            mask_logit = y_host[..., 1]
        output = (grid_standard - delta) * (std + 1e-12) + mean
        return output, mask_logit

    def forward_block(self, grid: torch.Tensor, local_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one or more `(B, D, H, W)` blocks through the Blush 3D U-Net on Blackhole."""
        if grid.ndim == 3:
            grid = grid.unsqueeze(0)
            local_std = local_std.unsqueeze(0)
        if tuple(grid.shape[1:]) != (self.block_size, self.block_size, self.block_size):
            raise ValueError(
                f"BlushUNetTTNN expects block shape ({self.block_size}, {self.block_size}, {self.block_size}), "
                f"got {tuple(grid.shape[1:])}"
            )

        b_total = int(grid.shape[0])
        if b_total in (1, 2, 4, 8):
            inp, grid_standard, mean, std = self._prepare_block_host(grid, local_std)
            pending = self.submit_block_async(inp, b=b_total)
            return self.read_block_output(pending, grid_standard, mean, std, b=b_total)

        outs, masks = [], []
        i = 0
        while i < b_total:
            step = 2 if (i + 2 <= b_total) else 1
            o, m = self.forward_block(grid[i : i + step], local_std[i : i + step])
            outs.append(o)
            masks.append(m)
            i += step
        return torch.cat(outs, dim=0), torch.cat(masks, dim=0)

    def __call__(self, grid: torch.Tensor, local_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_block(grid, local_std)

    def close(self) -> None:
        for tid, in_dev, out_dev in list(self._traces.values()):
            try:
                self.ttnn.release_trace(self.device, tid)
            except Exception:
                pass
            for t in (in_dev, out_dev):
                try:
                    self.ttnn.deallocate(t)
                except Exception:
                    pass
        self._traces.clear()
        for tids, in_devs, out_devs in list(self._traces_2cq.values()):
            for tid in tids:
                try:
                    self.ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            for t in (*in_devs, *out_devs):
                try:
                    self.ttnn.deallocate(t)
                except Exception:
                    pass
        self._traces_2cq.clear()
        for t in self._allocations:
            try:
                self.ttnn.deallocate(t)
            except Exception:
                pass
        self._allocations.clear()


# ---------------------------------------------------------------------------
# Volume tiling, Fourier preprocessing, FSC, and RELION-5 external regularizer
# ---------------------------------------------------------------------------


def make_weight_box(size: int, margin: int = 10) -> np.ndarray:
    """Cosine-tapered overlap-add weight box matching upstream ``relion-blush``."""
    m = margin - 1 if margin > 0 else 1
    s = size - m * 2
    lin = np.linspace(-s // 2, s // 2, s)
    z, y, x = np.meshgrid(lin, lin, lin, indexing="ij")
    r = np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z))
    r = np.cos(r / np.max(r) * np.pi / 2.0)
    w = np.zeros((size, size, size), dtype=np.float32)
    w[m : size - m, m : size - m, m : size - m] = r
    return np.clip(w, 1e-6, None).astype(np.float32)


def get_radial_mask(box_size: int, radius: float, edge_width: float = 0.0) -> torch.Tensor:
    """Spherical soft cosine mask matching upstream ``relion-blush``."""
    bz2 = box_size / 2.0
    ls = torch.linspace(-bz2, bz2, box_size, dtype=torch.float32)
    ls2 = ls * ls
    r2 = ls2[:, None, None] + ls2[None, :, None] + ls2[None, None, :]
    if edge_width > 0:
        r = torch.sqrt(r2)
        scale = torch.ones_like(r)
        edge_low = radius - edge_width // 2
        edge_high = radius + edge_width // 2
        scale[r > edge_high] = 0.0
        band = (r >= edge_low) & (r <= edge_high)
        scale[band] = 0.5 + 0.5 * torch.cos(math.pi * (r[band] - edge_low) / edge_width)
        return scale
    return (r2 <= (radius * radius)).to(torch.float32)


def _gaussian_blur_matrix(n: int, size: int = 10) -> torch.Tensor:
    ls = torch.linspace(-1.5, 1.5, 2 * size + 1, dtype=torch.float32)
    kernel = torch.exp(-torch.square(ls))
    kernel = kernel / kernel.sum()
    idx = torch.arange(n)
    diff = idx[:, None] - idx[None, :] + size
    valid = (diff >= 0) & (diff < len(kernel))
    mat = torch.zeros((n, n), dtype=torch.float32)
    mat[valid] = kernel[diff[valid]]
    return mat


def get_local_std(grid: torch.Tensor, size: int = 10) -> torch.Tensor:
    """Separable 3D Gaussian local standard deviation feature map."""
    gf = grid.float().contiguous()
    if gf.device.type == "cpu":
        from tt_cryo.refine._blush_fast import local_std_3d_fast

        fast_std = local_std_3d_fast(gf.numpy(), size=size)
        if fast_std is not None:
            return torch.from_numpy(fast_std)
    d, h, w = int(gf.shape[0]), int(gf.shape[1]), int(gf.shape[2])
    mw = _gaussian_blur_matrix(w, size)
    mh = _gaussian_blur_matrix(h, size) if h != w else mw
    md = _gaussian_blur_matrix(d, size) if d != w else mw

    def _blur3d(vol: torch.Tensor) -> torch.Tensor:
        v = torch.matmul(vol, mw)
        v = torch.matmul(mh, v)
        return torch.matmul(md, v.reshape(d, h * w)).reshape(d, h, w)

    g = _blur3d(gf)
    g2 = _blur3d(gf * gf)
    std = torch.sqrt(torch.clamp(g2 - g * g, min=0.0))
    mean_std = torch.mean(std)
    if mean_std > 0:
        std.div_(mean_std)
    return std


def scanning_block_coords(shape: tuple[int, int, int], block_size: int, strides: int) -> list[tuple[int, int, int]]:
    """Generate sliding-window block start coordinates covering a 3D volume."""
    ranges: list[list[int]] = []
    for span in shape:
        if span <= block_size:
            ranges.append([0])
        else:
            r = list(range(0, span - block_size, strides))
            if not r or r[-1] < span - block_size:
                r.append(span - block_size)
            ranges.append(r)
    coords: list[tuple[int, int, int]] = []
    for z in ranges[0]:
        for y in ranges[1]:
            for x in ranges[2]:
                coords.append((z, y, x))
    return coords


def pad_volume_for_blocks(
    volume: torch.Tensor,
    block_size: int,
    strides: int,
    input_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[int, int, int] | None, tuple[int, int, int]]:
    """Symmetrically zero-pad any axis <= block_size so sliding windows fit cleanly.

    Works for arbitrary cubic or non-cubic shapes, including odd and non-32-aligned sizes.
    """
    orig_shape = (int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2]))
    if all(s > block_size for s in orig_shape):
        return volume, input_mask, None, orig_shape

    target = tuple(max(s, block_size + strides) for s in orig_shape)
    pad_off = tuple((t - s) // 2 for s, t in zip(orig_shape, target))
    padded = torch.zeros(target, dtype=volume.dtype, device=volume.device)
    padded[
        pad_off[0] : pad_off[0] + orig_shape[0],
        pad_off[1] : pad_off[1] + orig_shape[1],
        pad_off[2] : pad_off[2] + orig_shape[2],
    ] = volume

    padded_mask: torch.Tensor | None = None
    if input_mask is not None:
        padded_mask = torch.zeros(target, dtype=input_mask.dtype, device=input_mask.device)
        padded_mask[
            pad_off[0] : pad_off[0] + orig_shape[0],
            pad_off[1] : pad_off[1] + orig_shape[1],
            pad_off[2] : pad_off[2] + orig_shape[2],
        ] = input_mask

    return padded, padded_mask, pad_off, orig_shape


def slice_volume_from_pad(
    tensor: torch.Tensor,
    pad_offset: tuple[int, int, int] | None,
    orig_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Slice a padded 3D volume back to its exact original shape."""
    if pad_offset is None:
        return tensor
    z0, y0, x0 = pad_offset
    dz, dy, dx = orig_shape
    return tensor[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx]


try:
    from scipy import fft as _sp_fft
except ImportError:
    _sp_fft = None

_FFT_WORKERS = min(8, max(1, os.cpu_count() or 1))


def fft3(grid: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid, dtype=np.float32)
    if _sp_fft is not None:
        return _sp_fft.rfftn(np.fft.fftshift(arr), workers=_FFT_WORKERS).astype(np.complex64, copy=False)
    return np.fft.rfftn(np.fft.fftshift(arr)).astype(np.complex64)


def ifft3(grid_ft: np.ndarray) -> np.ndarray:
    arr = np.asarray(grid_ft, dtype=np.complex64)
    if _sp_fft is not None:
        return np.fft.ifftshift(_sp_fft.irfftn(arr, workers=_FFT_WORKERS)).astype(np.float32, copy=False)
    return np.fft.ifftshift(np.fft.irfftn(arr)).astype(np.float32)


def get_fourier_shells(shape: tuple[int, int, int]) -> np.ndarray:
    z, y, x = shape
    Z, Y, X = np.meshgrid(
        np.linspace(-z // 2, z // 2 - 1, z),
        np.linspace(-y // 2, y // 2 - 1, y),
        np.linspace(0, x - 1, x),
        indexing="ij",
    )
    r = np.sqrt(X**2 + Y**2 + Z**2)
    return np.fft.ifftshift(r, axes=(0, 1))


def rescaled_boxsize_from_voxelsize(
    box_size: int, input_voxel_size: float, target_voxel_size: float
) -> tuple[int, float]:
    out_sz = max(2, int(round(box_size * input_voxel_size / target_voxel_size)))
    if out_sz % 2 != 0:
        vs1 = input_voxel_size * box_size / (out_sz + 1)
        vs2 = input_voxel_size * box_size / max(2, out_sz - 1)
        out_sz = out_sz + 1 if abs(vs1 - target_voxel_size) < abs(vs2 - target_voxel_size) else max(2, out_sz - 1)
    return out_sz, input_voxel_size * box_size / out_sz


def rescale_fourier(box: np.ndarray, out_sz: int) -> np.ndarray:
    if out_sz % 2 != 0:
        raise ValueError(f"Fourier rescale target size must be even, got {out_sz}")
    if box.shape[0] != box.shape[1] or box.shape[1] != (box.shape[2] - 1) * 2:
        raise ValueError(f"Fourier rescale expects cubic rfftn volume, got {box.shape}")

    ibox = np.fft.ifftshift(box, axes=(0, 1))
    obox = np.zeros((out_sz, out_sz, out_sz // 2 + 1), dtype=box.dtype)
    si = np.array(ibox.shape) // 2
    so = np.array(obox.shape) // 2

    if so[0] < si[0]:
        obox = ibox[
            si[0] - so[0] : si[0] + so[0],
            si[1] - so[1] : si[1] + so[1],
            : obox.shape[2],
        ]
    elif so[0] > si[0]:
        obox[
            so[0] - si[0] : so[0] + si[0],
            so[1] - si[1] : so[1] + si[1],
            : ibox.shape[2],
        ] = ibox
    else:
        obox = ibox

    return np.fft.ifftshift(obox, axes=(0, 1))


def normalize_voxel_size_fourier(
    grid_ft: np.ndarray, in_voxel_sz: float, target_voxel_size: float = BLUSH_VOXEL_SIZE
) -> tuple[np.ndarray, float]:
    iz = grid_ft.shape[0]
    out_sz, out_vs = rescaled_boxsize_from_voxelsize(iz, in_voxel_sz, target_voxel_size)
    return rescale_fourier(grid_ft, out_sz), out_vs


def compute_fsc(vol1: np.ndarray, vol2: np.ndarray, voxel_size: float = 1.0) -> dict[str, Any]:
    """Compute 3D Fourier Shell Correlation (FSC) curve and resolution thresholds."""
    a = np.asarray(vol1, dtype=np.float32)
    b = np.asarray(vol2, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"FSC shape mismatch: {a.shape} vs {b.shape}")
    f1 = np.fft.rfftn(a)
    f2 = np.fft.rfftn(b)
    r = get_fourier_shells(f1.shape)
    shell = np.rint(r).astype(np.int32)
    max_shell = min(a.shape) // 2

    fsc_vals = np.zeros(max_shell + 1, dtype=np.float64)
    freqs = np.arange(max_shell + 1, dtype=np.float64) / (float(min(a.shape)) * float(voxel_size))
    for k in range(max_shell + 1):
        m = shell == k
        if not np.any(m):
            fsc_vals[k] = 1.0
            continue
        v1 = f1[m]
        v2 = f2[m]
        num = np.real(np.sum(v1 * np.conj(v2)))
        den = math.sqrt(float(np.sum(np.abs(v1) ** 2) * np.sum(np.abs(v2) ** 2)))
        fsc_vals[k] = float(num / den) if den > 1e-30 else 1.0

    def _res_at(thresh: float) -> float:
        below = np.where(fsc_vals[1:] < thresh)[0]
        if len(below) == 0:
            return float(2.0 * voxel_size)
        idx = int(below[0]) + 1
        if idx <= 1:
            return float(min(a.shape) * voxel_size)
        # Linear interpolation between idx-1 and idx
        y0, y1 = fsc_vals[idx - 1], fsc_vals[idx]
        frac = (y0 - thresh) / (y0 - y1) if abs(y0 - y1) > 1e-12 else 0.0
        shell_interp = (idx - 1) + frac
        return float(min(a.shape) * voxel_size / max(shell_interp, 1e-6))

    return {
        "shells": list(range(max_shell + 1)),
        "freqs_inv_angstrom": freqs.tolist(),
        "fsc": fsc_vals.tolist(),
        "min_fsc": float(np.min(fsc_vals[1:])) if max_shell >= 1 else float(fsc_vals[0]),
        "mean_fsc": float(np.mean(fsc_vals[1:])) if max_shell >= 1 else float(fsc_vals[0]),
        "res_0143_angstrom": _res_at(0.143),
        "res_0500_angstrom": _res_at(0.5),
    }


def _gridding_correct(grid: np.ndarray, padding: float, original_size: int) -> np.ndarray:
    size = grid.shape[-1]
    ls = np.linspace(-(size // 2), size // 2 - 1, size, dtype=np.float32)
    z, y, x = np.meshgrid(ls, ls, ls, indexing="ij")
    r = np.sqrt(x**2 + y**2 + z**2) / float(original_size * padding)
    corr = np.sinc(r) ** 2
    return (grid / np.clip(corr, 1e-6, None)).astype(np.float32)


def _get_crossover_grid(crossover_index: float, original_size: int, filter_edge_width: int = 3) -> np.ndarray:
    r = get_fourier_shells((original_size, original_size, original_size // 2 + 1))
    scale = np.zeros_like(r, dtype=np.float32)
    half_w = filter_edge_width // 2
    edge_low = float(np.clip(crossover_index - half_w, 0.0, original_size / 2.0 + 1.0))
    edge_high = float(np.clip(crossover_index + half_w, 0.0, original_size / 2.0 + 1.0))
    edge_w = edge_high - edge_low
    scale[r < edge_low] = 1.0
    if edge_w > 0:
        band = (r >= edge_low) & (r <= edge_high)
        scale[band] = 0.5 + 0.5 * np.cos(np.pi * (r[band] - edge_low) / edge_w)
    return scale


class BlushDenoiser:
    """High-level Blush 3D U-Net denoiser supporting ``ttnn`` (Blackhole) and ``torch`` backends."""

    def __init__(
        self,
        backend: str = "ttnn",
        model_name: str = "v1.0",
        chip: int = 0,
        strides: int = 20,
        cache_dir: str | Path | None = None,
        device: Any = None,
        torch_device: str = "cpu",
        state_dict: dict[str, torch.Tensor] | None = None,
        verbose: bool = False,
    ) -> None:
        if backend not in ("ttnn", "torch"):
            raise ValueError(f"Unsupported Blush backend '{backend}'. Choose 'ttnn' or 'torch'.")
        self.backend = backend
        self.model_name = model_name
        self.chip = int(chip)
        self.strides = int(strides)
        self._owns_device = False
        self.device = device
        self.ckpt_path: Path | None = None
        self._weight_cache: dict[int, tuple[torch.Tensor, np.ndarray]] = {}
        self._host_batch_bufs: dict[
            tuple[int, int],
            tuple[list[torch.Tensor], list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]],
        ] = {}
        self._host_vol_bufs: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._radial_mask_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._active_coords_cache: dict[tuple[tuple[int, int, int], int, int], tuple[list[tuple[int, int, int]], int]] = {}

        if state_dict is not None:
            torch_model = BlushUNetTorch().eval()
            torch_model.load_state_dict(state_dict)
            self.voxel_size = BLUSH_VOXEL_SIZE
            self.block_size = BLUSH_BLOCK_SIZE
        else:
            torch_model, self.ckpt_path = load_blush_torch_model(
                model_name=model_name,
                cache_dir=cache_dir,
                device=torch_device if backend == "torch" else "cpu",
                verbose=verbose,
            )
            self.voxel_size = float(torch_model.voxel_size)
            self.block_size = int(torch_model.block_size)

        self.torch_device = torch.device(torch_device)
        if backend == "torch":
            self._model: Any = torch_model.to(self.torch_device)
        else:
            if self.device is None:
                self.device = open_device_2cq(self.chip, l1_small_size=65536, trace_region_size=128_000_000)
                self._owns_device = True
            self._model = BlushUNetTTNN(
                state_dict=torch_model.state_dict(),
                device=self.device,
                block_size=self.block_size,
                voxel_size=self.voxel_size,
            )

    def close(self) -> None:
        if self.backend == "ttnn":
            self._model.close()
            if self._owns_device and self.device is not None:
                import ttnn

                ttnn.close_device(self.device)
                self.device = None
                self._owns_device = False

    def __enter__(self) -> BlushDenoiser:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @torch.no_grad()
    def denoise_volume(
        self,
        volume: np.ndarray,
        input_mask: np.ndarray | None = None,
        strides: int | None = None,
        voxel_size: float | None = None,
        resample_to_model_voxel: bool = False,
        sample_aiclk: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Denoise a 3D volume using tiled cosine-weighted overlap-add.

        Returns ``(denoised_volume, mask_volume, stats)``.
        """
        return self._denoise_volume_impl(
            volume,
            input_mask=input_mask,
            strides=strides,
            voxel_size=voxel_size,
            resample_to_model_voxel=resample_to_model_voxel,
            sample_aiclk=sample_aiclk,
        )

    def _denoise_volume_impl(
        self,
        volume: np.ndarray,
        input_mask: np.ndarray | None = None,
        strides: int | None = None,
        voxel_size: float | None = None,
        resample_to_model_voxel: bool = False,
        sample_aiclk: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        vol_np = np.asarray(volume, dtype=np.float32)
        if vol_np.ndim != 3:
            raise ValueError(f"Expected 3D volume, got shape {vol_np.shape}")
        orig_box = vol_np.shape
        eff_strides = int(strides if strides is not None else self.strides)

        did_resample = False
        if (
            resample_to_model_voxel
            and voxel_size is not None
            and abs(voxel_size - self.voxel_size) > 1e-3
            and orig_box[0] == orig_box[1] == orig_box[2]
            and orig_box[0] % 2 == 0
        ):
            v_ft = fft3(vol_np)
            v_ft_nv, _ = normalize_voxel_size_fourier(v_ft, voxel_size, self.voxel_size)
            v_ft_nv *= (v_ft_nv.shape[0] / v_ft.shape[0]) ** 3
            work_np = ifft3(v_ft_nv)
            did_resample = True
        else:
            work_np = vol_np

        vol_t = torch.from_numpy(work_np.astype(np.float32, copy=False))
        mask_t = torch.from_numpy(np.asarray(input_mask, dtype=np.float32)) if input_mask is not None else None
        if mask_t is not None and mask_t.shape != vol_t.shape:
            mask_t = None

        vol_t, mask_t, pad_offset, work_shape = pad_volume_for_blocks(
            vol_t, self.block_size, eff_strides, input_mask=mask_t
        )
        from tt_cryo.refine._blush_fast import (
            filter_active_coords_fast,
            finalize_volume_fast,
            local_std_3d_fast,
            overlap_add_bf16_fast,
            prep_volume_fast,
            prepare_batch_bf16_fast,
        )
        from tt_cryo.refine.blush_host import (
            filter_active_coords_sphere_opt,
            finalize_volume_opt,
            local_std_and_prep_opt,
            overlap_add_bf16_st,
            prep_volume_opt,
            prepare_batch_bf16_st,
            zero_three_buffers_opt,
        )

        shape_3d = (int(vol_t.shape[0]), int(vol_t.shape[1]), int(vol_t.shape[2]))
        vol_bufs = self._host_vol_bufs.get(shape_3d)
        if vol_bufs is None:
            if len(self._host_vol_bufs) >= 2:
                self._host_vol_bufs.clear()
            vol_bufs = (
                np.empty(shape_3d, dtype=np.float32),  # in_std
                np.empty(shape_3d, dtype=np.float32),  # vol_norm
                np.empty(shape_3d, dtype=np.float32),  # count_grid
            )
            self._host_vol_bufs[shape_3d] = vol_bufs
        in_std_buf, vol_norm_buf, count_buf = vol_bufs

        is_cubic_default_mask = mask_t is None and (shape_3d[0] == shape_3d[1] == shape_3d[2])
        if mask_t is None and not is_cubic_default_mask:
            mask_t = torch.ones_like(vol_t)

        in_std_deferred_scale = 1.0
        use_implicit_sphere_mask = False
        fused_res = local_std_and_prep_opt(
            vol_t.numpy(),
            in_std_buf,
            vol_norm_buf,
            mask_in=None if is_cubic_default_mask else mask_t.numpy(),
            size=10,
            use_cubic_sphere=is_cubic_default_mask,
        )
        if fused_res is not None:
            in_std_deferred_scale, mean_f, std_f = fused_res
            in_std = torch.from_numpy(in_std_buf)
            vol_norm = torch.from_numpy(vol_norm_buf)
            mean = torch.tensor(mean_f, dtype=torch.float32)
            std = torch.tensor(std_f, dtype=torch.float32)
            use_implicit_sphere_mask = is_cubic_default_mask
            if self.backend == "torch" or self.block_size != 64:
                if in_std_deferred_scale != 1.0:
                    in_std.mul_(in_std_deferred_scale)
                    in_std_deferred_scale = 1.0
        else:
            ls_res = local_std_3d_fast(
                vol_t.numpy(), size=10, out=in_std_buf, return_scale=True, return_vol_stats=True
            )
            if ls_res is not None:
                in_std_np, in_std_scale, vmean_f, vstd_f = ls_res
                in_std = torch.from_numpy(in_std_np)
                precomputed_stats: tuple[float, float] | None = (vmean_f, vstd_f)
            else:
                in_std = get_local_std(vol_t, size=10)
                in_std_scale = 1.0
                precomputed_stats = None

            cached_rmask = self._radial_mask_cache.get(shape_3d) if is_cubic_default_mask else None
            need_build_rmask = is_cubic_default_mask and (cached_rmask is None)
            if need_build_rmask:
                if len(self._radial_mask_cache) >= 2:
                    self._radial_mask_cache.clear()
                cached_rmask = np.empty(shape_3d, dtype=np.float32)

            fast_prep = prep_volume_opt(
                vol_t.numpy(),
                in_std.numpy(),
                cached_rmask if is_cubic_default_mask else mask_t.numpy(),
                vol_norm=vol_norm_buf,
                mask_out=cached_rmask if need_build_rmask else None,
                build_radial_mask=need_build_rmask,
                in_std_scale=in_std_scale,
                precomputed_stats=precomputed_stats,
            )
            if fast_prep is None:
                fast_prep = prep_volume_fast(
                    vol_t.numpy(),
                    in_std.numpy(),
                    None if is_cubic_default_mask else mask_t.numpy(),
                    build_radial_mask=is_cubic_default_mask,
                    in_std_scale=in_std_scale,
                    precomputed_stats=precomputed_stats,
                )
            if fast_prep is not None:
                vol_norm_np, mask_np, mean_f, std_f = fast_prep
                if need_build_rmask:
                    self._radial_mask_cache[shape_3d] = mask_np
                vol_norm = torch.from_numpy(vol_norm_np)
                mask_t = torch.from_numpy(mask_np)
                mean = torch.tensor(mean_f, dtype=torch.float32)
                std = torch.tensor(std_f, dtype=torch.float32)
            else:
                if in_std_scale != 1.0:
                    in_std.mul_(in_std_scale)
                if is_cubic_default_mask:
                    mask_t = get_radial_mask(vol_t.shape[0], vol_t.shape[0] / 2.0 + 1.0)
                mean = torch.mean(vol_t)
                std = torch.std(vol_t)
                vol_norm = ((vol_t - mean) / (std + 1e-8)) * mask_t
                in_std.mul_(mask_t)

        w_cached = self._weight_cache.get(self.block_size)
        if w_cached is None:
            w_np = np.ascontiguousarray(make_weight_box(self.block_size, margin=10), dtype=np.float32)
            w_cached = (torch.from_numpy(w_np), w_np)
            self._weight_cache[self.block_size] = w_cached
        weight_block, weight_np_c = w_cached

        bs = self.block_size
        ac_key = (shape_3d, bs, eff_strides)
        cached_ac = self._active_coords_cache.get(ac_key) if is_cubic_default_mask else None
        if cached_ac is not None:
            active_coords, blocks_skipped = cached_ac
        else:
            coords = scanning_block_coords(shape_3d, bs, eff_strides)
            fast_active = (
                filter_active_coords_sphere_opt(shape_3d[0], coords, bs, thresh=0.3)
                if is_cubic_default_mask
                else None
            )
            if fast_active is None:
                if mask_t is None and is_cubic_default_mask:
                    mask_t = get_radial_mask(shape_3d[0], shape_3d[0] / 2.0 + 1.0)
                fast_active = filter_active_coords_fast(
                    mask_t.numpy(),
                    coords,
                    bs,
                    thresh=0.3,
                    is_radial_sphere=is_cubic_default_mask,
                )
            if fast_active is not None:
                active_coords = fast_active
                blocks_skipped = len(coords) - len(active_coords)
            else:
                active_coords = []
                blocks_skipped = 0
                for z, y, x in coords:
                    m_blk = mask_t[z : z + bs, y : y + bs, x : x + bs]
                    if float(torch.mean(m_blk)) < 0.3:
                        blocks_skipped += 1
                        continue
                    active_coords.append((z, y, x))
            if is_cubic_default_mask:
                self._active_coords_cache[ac_key] = (active_coords, blocks_skipped)

        # Freshly owned output arrays (never aliased across calls); zeroed in parallel behind
        # Batch 0+1 device execution on Blackhole so zeroing + page faults add ~0 ms!
        infer_np_c = np.empty(shape_3d, dtype=np.float32)
        mask_np_c = np.empty(shape_3d, dtype=np.float32)
        count_np_c = count_buf
        infer_grid = torch.from_numpy(infer_np_c)
        mask_grid = torch.from_numpy(mask_np_c)
        count_grid = torch.from_numpy(count_np_c)
        grids_zeroed = False

        def _ensure_grids_zeroed() -> None:
            nonlocal grids_zeroed
            if not grids_zeroed:
                if not zero_three_buffers_opt(infer_np_c, mask_np_c, count_np_c):
                    infer_np_c.fill(0.0)
                    mask_np_c.fill(0.0)
                    count_np_c.fill(0.0)
                grids_zeroed = True

        blocks_run = len(active_coords)
        aiclk_samples: list[int] = []
        t_model = 0.0

        if self.backend == "torch":
            _ensure_grids_zeroed()
            for z, y, x in active_coords:
                g_blk = vol_norm[z : z + bs, y : y + bs, x : x + bs].unsqueeze(0)
                s_blk = in_std[z : z + bs, y : y + bs, x : x + bs].unsqueeze(0)
                t_b0 = time.perf_counter()
                out_blk, logit_blk = self._model(g_blk.to(self.torch_device), s_blk.to(self.torch_device))
                out_blk = out_blk.cpu()
                logit_blk = logit_blk.cpu()
                t_model += time.perf_counter() - t_b0
                mask_blk = torch.sigmoid(logit_blk[0])
                infer_grid[z : z + bs, y : y + bs, x : x + bs] += out_blk[0] * weight_block
                mask_grid[z : z + bs, y : y + bs, x : x + bs] += mask_blk * weight_block
                count_grid[z : z + bs, y : y + bs, x : x + bs] += weight_block
        elif active_coords:
            # Single-threaded host prep/overlap-add avoids OpenMP wake-up overhead on small 64^3 tiles
            # and keeps device trace dispatch jitter-free even on busy multi-tenant hosts.
            prev_threads = torch.get_num_threads()
            if prev_threads > 1:
                torch.set_num_threads(1)
            try:
                batch_sz = 8 if bs == 64 else 2
                batches: list[list[tuple[int, int, int]]] = []
                i_c = 0
                n_ac = len(active_coords)
                while i_c < n_ac:
                    rem = n_ac - i_c
                    if bs == 64 and rem < batch_sz:
                        # Smart tail batching: rem in {5,6,7} -> 1 padded B=8 batch (zero trace switch);
                        # rem in {3,4} -> 1 B=4 batch; rem==2 -> B=2; rem==1 -> B=1.
                        batches.append(active_coords[i_c : i_c + rem])
                        i_c += rem
                        break
                    batches.append(active_coords[i_c : i_c + batch_sz])
                    i_c += batch_sz

                use_fast_c = (bs == 64)
                vol_norm_np_c = vol_norm.numpy()
                in_std_np_c = in_std.numpy()
                # Double-buffered persistent host buffers for zero-alloc, zero-page-fault C prep & overlap-add
                buf_key = (batch_sz, bs)
                cached_bufs = self._host_batch_bufs.get(buf_key)
                if cached_bufs is None:
                    inp_bufs = [torch.empty((batch_sz, 1, (bs * bs * bs) // 256, 512), dtype=torch.bfloat16) for _ in range(2)]
                    for b_t in inp_bufs:
                        b_t.zero_()
                    inp_u16s = [b_t.view(torch.uint16).numpy() for b_t in inp_bufs]
                    gs_bufs = [np.empty((batch_sz, bs, bs, bs), dtype=np.float32) for _ in range(2)]
                    for g_a in gs_bufs:
                        g_a.fill(0.0)
                    mean_bufs = [np.zeros((batch_sz,), dtype=np.float32) for _ in range(2)]
                    std_bufs = [np.zeros((batch_sz,), dtype=np.float32) for _ in range(2)]
                    cached_bufs = (inp_bufs, inp_u16s, gs_bufs, mean_bufs, std_bufs)
                    self._host_batch_bufs[buf_key] = cached_bufs
                inp_bufs, inp_u16s, gs_bufs, mean_bufs, std_bufs = cached_bufs

                def _prep_batch(chunk: list[tuple[int, int, int]], slot: int) -> tuple[Any, Any, Any, Any, bool, int]:
                    n_c = len(chunk)
                    if use_fast_c and batch_sz == 8:
                        eff_b = 1 if n_c == 1 else (2 if n_c == 2 else (4 if n_c <= 4 else 8))
                    else:
                        eff_b = batch_sz
                    if use_fast_c and prepare_batch_bf16_st(
                        vol_norm_np_c,
                        in_std_np_c,
                        chunk,
                        bs,
                        eff_b,
                        inp_u16s[slot][:eff_b],
                        gs_bufs[slot][:eff_b],
                        mean_bufs[slot][:eff_b],
                        std_bufs[slot][:eff_b],
                        in_std_scale=in_std_deferred_scale,
                    ):
                        inp_h = self._model.ttnn.from_torch(
                            inp_bufs[slot][:eff_b],
                            dtype=self._model.ttnn.bfloat16,
                            layout=self._model.ttnn.ROW_MAJOR_LAYOUT,
                        )
                        return inp_h, gs_bufs[slot][:eff_b], mean_bufs[slot][:eff_b], std_bufs[slot][:eff_b], True, eff_b
                    if use_fast_c and prepare_batch_bf16_fast(
                        vol_norm_np_c,
                        in_std_np_c,
                        chunk,
                        bs,
                        eff_b,
                        inp_u16s[slot][:eff_b],
                        gs_bufs[slot][:eff_b],
                        mean_bufs[slot][:eff_b],
                        std_bufs[slot][:eff_b],
                    ):
                        inp_h = self._model.ttnn.from_torch(
                            inp_bufs[slot][:eff_b],
                            dtype=self._model.ttnn.bfloat16,
                            layout=self._model.ttnn.ROW_MAJOR_LAYOUT,
                        )
                        return inp_h, gs_bufs[slot][:eff_b], mean_bufs[slot][:eff_b], std_bufs[slot][:eff_b], True, eff_b
                    padded_chunk = list(chunk) + [chunk[0]] * (eff_b - n_c)
                    g_b = torch.stack(
                        [vol_norm[z : z + bs, y : y + bs, x : x + bs] for z, y, x in padded_chunk], dim=0
                    )
                    s_b = torch.stack(
                        [in_std[z : z + bs, y : y + bs, x : x + bs] for z, y, x in padded_chunk], dim=0
                    )
                    inp_t, gs_t, mn_t, st_t = self._model._prepare_block_host(g_b, s_b)
                    inp_h = self._model.ttnn.from_torch(
                        inp_t, dtype=self._model.ttnn.bfloat16, layout=self._model.ttnn.ROW_MAJOR_LAYOUT
                    )
                    return inp_h, gs_t, mn_t, st_t, False, eff_b

                next_prep = _prep_batch(batches[0], 0)
                prev_post: tuple[list[tuple[int, int, int]], torch.Tensor, Any, Any, Any, bool] | None = None

                def _accumulate_raw(
                    p_chunk: list[tuple[int, int, int]],
                    p_raw: torch.Tensor,
                    p_gs: Any,
                    p_mean: Any,
                    p_std: Any,
                    is_c: bool,
                ) -> None:
                    _ensure_grids_zeroed()
                    if is_c and p_raw.dtype == torch.bfloat16:
                        yr_u16 = p_raw.contiguous().view(torch.uint16).numpy()
                        if overlap_add_bf16_st(
                            yr_u16,
                            p_gs,
                            p_mean,
                            p_std,
                            weight_np_c,
                            p_chunk,
                            bs,
                            infer_np_c,
                            mask_np_c,
                            count_np_c,
                        ):
                            return
                        if overlap_add_bf16_fast(
                            yr_u16,
                            p_gs,
                            p_mean,
                            p_std,
                            weight_np_c,
                            p_chunk,
                            bs,
                            infer_np_c,
                            mask_np_c,
                            count_np_c,
                        ):
                            return
                    b_cur = int(p_raw.shape[0])
                    if bs == 64:
                        y_host = p_raw.float().reshape(b_cur, 1024, 2, 256)
                        delta = y_host[:, :, 0, :].reshape(b_cur, bs, bs, bs)
                        logit = y_host[:, :, 1, :].reshape(b_cur, bs, bs, bs)
                    else:
                        y_host = p_raw.float().reshape(b_cur, bs, bs, bs, 2)
                        delta = y_host[..., 0]
                        logit = y_host[..., 1]
                    gs_t = torch.from_numpy(p_gs) if isinstance(p_gs, np.ndarray) else p_gs
                    mn_t = torch.from_numpy(p_mean).reshape(b_cur, 1, 1, 1) if isinstance(p_mean, np.ndarray) else p_mean
                    st_t = torch.from_numpy(p_std).reshape(b_cur, 1, 1, 1) if isinstance(p_std, np.ndarray) else p_std
                    out_blk = (gs_t - delta) * (st_t + 1e-12) + mn_t
                    for k, (pz, py, px) in enumerate(p_chunk):
                        mask_blk = torch.sigmoid(logit[k])
                        infer_grid[pz : pz + bs, py : py + bs, px : px + bs].addcmul_(out_blk[k], weight_block)
                        mask_grid[pz : pz + bs, py : py + bs, px : px + bs].addcmul_(mask_blk, weight_block)
                        count_grid[pz : pz + bs, py : py + bs, px : px + bs].add_(weight_block)

                use_2cq_pipe = (
                    self._model._multi_cq
                    and self._model._ensure_trace_2cq(next_prep[0], b=next_prep[5])
                )
                if use_2cq_pipe:
                    ttnn_m = self._model.ttnn
                    dev_m = self._model.device
                    # Full 2-CQ ping-pong: CQ0 runs pure back-to-back EXEC; CQ1 runs H2D(cur) then wait(exec_prev)+D2H(prev)
                    slot_ev_d2h: list[Any] = [None, None]
                    slot_meta: list[Any] = [None, None]
                    slot_kept_xh: list[Any] = [None, None]
                    pending_prev_exec: Any = None

                    def _drain_slot(s_idx: int) -> None:
                        ev = slot_ev_d2h[s_idx]
                        if ev is not None:
                            ttnn_m.event_synchronize(ev)
                            slot_ev_d2h[s_idx] = None
                            p_chunk, p_htt, p_gs, p_mean, p_std, p_isc = slot_meta[s_idx]
                            slot_meta[s_idx] = None
                            slot_kept_xh[s_idx] = None
                            _accumulate_raw(p_chunk, ttnn_m.to_torch(p_htt), p_gs, p_mean, p_std, p_isc)

                    def _flush_all() -> None:
                        nonlocal pending_prev_exec
                        if pending_prev_exec is not None:
                            ps, p_ev_exec, p_out_dev, p_h_tt = pending_prev_exec
                            pending_prev_exec = None
                            ttnn_m.wait_for_event(1, p_ev_exec)
                            ttnn_m.copy_device_to_host_tensor(p_out_dev, p_h_tt, blocking=False, cq_id=1)
                            slot_ev_d2h[ps] = ttnn_m.record_event(dev_m, 1)
                        _drain_slot(0)
                        _drain_slot(1)

                    t_m0 = time.perf_counter()
                    for idx_b, chunk in enumerate(batches):
                        s = idx_b & 1
                        inp_b, gs_b, mean_b, std_b, is_c, eff_b = next_prep
                        if eff_b not in self._model._traces_2cq:
                            _flush_all()
                            self._model._ensure_trace_2cq(inp_b, b=eff_b)
                        tids, in_devs, out_devs = self._model._traces_2cq[eff_b]
                        _, h_tt = self._model._out_hosts_2cq[eff_b][s]

                        # 1. Enqueue H2D(cur) on CQ1 (overlaps with previous EXEC on CQ0)
                        slot_kept_xh[s] = inp_b
                        ttnn_m.copy_host_to_device_tensor(inp_b, in_devs[s], cq_id=1)
                        ev_h2d = ttnn_m.record_event(dev_m, 1)

                        # 2. Enqueue EXEC(cur) on CQ0 immediately after H2D(cur)
                        ttnn_m.wait_for_event(0, ev_h2d)
                        ttnn_m.execute_trace(dev_m, tids[s], cq_id=0, blocking=False)
                        ev_exec = ttnn_m.record_event(dev_m, 0)

                        # 3. Enqueue D2H(prev) on CQ1 (runs in parallel with EXEC(cur) on CQ0)
                        if pending_prev_exec is not None:
                            ps, p_ev_exec, p_out_dev, p_h_tt = pending_prev_exec
                            ttnn_m.wait_for_event(1, p_ev_exec)
                            ttnn_m.copy_device_to_host_tensor(p_out_dev, p_h_tt, blocking=False, cq_id=1)
                            slot_ev_d2h[ps] = ttnn_m.record_event(dev_m, 1)

                        slot_meta[s] = (chunk, h_tt, gs_b, mean_b, std_b, is_c)
                        pending_prev_exec = (s, ev_exec, out_devs[s], h_tt)

                        if sample_aiclk and (idx_b % 4 == 0 or idx_b == len(batches) - 1):
                            try:
                                aiclk_samples.append(aiclk(self.chip))
                            except OSError:
                                pass

                        # Overlap output-grid zeroing + page-faulting with Batch 0+1 on Blackhole!
                        if idx_b == 1 and not grids_zeroed:
                            _ensure_grids_zeroed()

                        # Drain other slot (already finished during EXEC(cur)) and prep next batch into it
                        if idx_b + 1 < len(batches):
                            ns = (idx_b + 1) & 1
                            _drain_slot(ns)
                            next_prep = _prep_batch(batches[idx_b + 1], ns)

                    # Enqueue D2H for the final batch on CQ1, overlap zeroing if <2 batches, then drain
                    if pending_prev_exec is not None:
                        ps, p_ev_exec, p_out_dev, p_h_tt = pending_prev_exec
                        ttnn_m.wait_for_event(1, p_ev_exec)
                        ttnn_m.copy_device_to_host_tensor(p_out_dev, p_h_tt, blocking=False, cq_id=1)
                        slot_ev_d2h[ps] = ttnn_m.record_event(dev_m, 1)
                    if not grids_zeroed:
                        _ensure_grids_zeroed()
                    last_s = (len(batches) - 1) & 1
                    _drain_slot(1 - last_s)
                    _drain_slot(last_s)
                    t_model = time.perf_counter() - t_m0
                else:
                    t_m0 = time.perf_counter()
                    for idx_b, chunk in enumerate(batches):
                        inp_b, gs_b, mean_b, std_b, is_c, eff_b = next_prep
                        pending = self._model.submit_block_async(inp_b, b=eff_b)
                        if idx_b == 0 and not grids_zeroed:
                            _ensure_grids_zeroed()
                        if sample_aiclk and (idx_b % 4 == 0 or idx_b == len(batches) - 1):
                            try:
                                aiclk_samples.append(aiclk(self.chip))
                            except OSError:
                                pass
                        # While device computes batch idx_b, post-process/overlap-add batch idx_b-1 and prep idx_b+1
                        if prev_post is not None:
                            _accumulate_raw(*prev_post)
                            prev_post = None
                        if idx_b + 1 < len(batches):
                            next_prep = _prep_batch(batches[idx_b + 1], (idx_b + 1) & 1)
                        y_raw = self._model.read_block_raw(pending, b=eff_b)
                        prev_post = (chunk, y_raw, gs_b, mean_b, std_b, is_c)
                    t_model = time.perf_counter() - t_m0

                    if prev_post is not None:
                        _accumulate_raw(*prev_post)
            finally:
                if prev_threads > 1:
                    torch.set_num_threads(prev_threads)
        else:
            _ensure_grids_zeroed()

        if not finalize_volume_opt(
            infer_np_c,
            mask_np_c,
            count_np_c,
            None if use_implicit_sphere_mask else mask_t.numpy(),
            float(mean),
            float(std),
            use_cubic_sphere=use_implicit_sphere_mask,
        ):
            if mask_t is None and is_cubic_default_mask:
                mask_t = get_radial_mask(shape_3d[0], shape_3d[0] / 2.0 + 1.0)
            if not finalize_volume_fast(
                infer_np_c,
                mask_np_c,
                count_np_c,
                mask_t.numpy(),
                float(mean),
                float(std),
            ):
                inv_count = torch.where(count_grid >= 1e-1, 1.0 / count_grid.clamp_min(1e-1), 0.0)
                infer_grid.mul_(inv_count).mul_(mask_t).mul_(std + 1e-8).add_(mean)
                mask_grid.mul_(inv_count).mul_(mask_t)

        infer_grid = slice_volume_from_pad(infer_grid, pad_offset, work_shape)
        mask_grid = slice_volume_from_pad(mask_grid, pad_offset, work_shape)

        out_np = infer_grid.numpy().astype(np.float32, copy=False)
        out_mask_np = mask_grid.numpy().astype(np.float32, copy=False)

        if did_resample:
            out_ft_nv = fft3(out_np)
            out_ft = rescale_fourier(out_ft_nv, orig_box[0])
            out_ft *= (out_ft.shape[0] / out_ft_nv.shape[0]) ** 3
            out_np = ifft3(out_ft)
            m_ft_nv = fft3(out_mask_np)
            m_ft = rescale_fourier(m_ft_nv, orig_box[0])
            m_ft *= (m_ft.shape[0] / m_ft_nv.shape[0]) ** 3
            out_mask_np = np.clip(ifft3(m_ft), 0.0, 1.0)

        elapsed_s = time.perf_counter() - t0
        stats: dict[str, Any] = {
            "backend": self.backend,
            "input_shape": list(orig_box),
            "work_shape": list(work_shape),
            "resampled": did_resample,
            "block_size": self.block_size,
            "strides": eff_strides,
            "blocks_run": blocks_run,
            "blocks_skipped": blocks_skipped,
            "model_time_s": round(t_model, 4),
            "total_time_s": round(elapsed_s, 4),
        }
        if aiclk_samples:
            stats["aiclk_mhz_min"] = int(min(aiclk_samples))
            stats["aiclk_mhz_median"] = int(np.median(aiclk_samples))
            stats["aiclk_mhz_max"] = int(max(aiclk_samples))
        return out_np, out_mask_np, stats

    def denoise_mrc(
        self,
        in_path: str | Path,
        out_path: str | Path,
        voxel_size: float | None = None,
        strides: int | None = None,
        resample_to_model_voxel: bool = False,
        sample_aiclk: bool = True,
    ) -> dict[str, Any]:
        """Read an MRC 3D volume, denoise it with Blush, and write the output MRC."""
        vol, hdr = read_mrc(in_path)
        vs = float(voxel_size) if voxel_size is not None else float(hdr.voxel_size[0])
        out_vol, _, stats = self.denoise_volume(
            vol,
            strides=strides,
            voxel_size=vs,
            resample_to_model_voxel=resample_to_model_voxel,
            sample_aiclk=sample_aiclk,
        )
        write_mrc(out_path, out_vol, voxel_size=vs, origin=hdr.origin)
        stats["in_map"] = str(in_path)
        stats["out_map"] = str(out_path)
        stats["voxel_size"] = vs
        return stats

    def run_relion_external_reconstruct(
        self,
        star_path: str | Path,
        strides: int | None = None,
        skip_spectral_trailing: bool = False,
    ) -> dict[str, Any]:
        """Drop-in RELION-5 ``--external_reconstruct_executable`` handler."""
        star_path = Path(star_path)
        blocks = read_star(star_path)

        def _get(d: dict[str, Any], key: str) -> Any:
            if key in d:
                return d[key]
            if f"_{key}" in d:
                return d[f"_{key}"]
            if key.startswith("_") and key[1:] in d:
                return d[key[1:]]
            raise KeyError(key)

        gen = blocks["external_reconstruct_general"].values
        tau_blk = blocks["external_reconstruct_tau2"]

        real, _ = read_mrc(_get(gen, "rlnExtReconsDataReal"))
        imag, _ = read_mrc(_get(gen, "rlnExtReconsDataImag"))
        kernel, _ = read_mrc(_get(gen, "rlnExtReconsWeight"))

        orig_size = int(_get(gen, "rlnOriginalImageSize"))
        padding = float(_get(gen, "rlnPaddingFactor"))
        cur_size = int(_get(gen, "rlnCurrentImageSize"))
        max_r = cur_size * padding / 2.0
        particle_diameter = float(_get(gen, "rlnParticleDiameter"))
        output_path = Path(str(_get(gen, "rlnExtReconsResult")))
        pixel_size = float(_get(gen, "rlnPixelSize"))
        fudge = float(_get(gen, "rlnTau2FudgeFactor"))

        spec_idx_1d = np.array([float(_get(r, "rlnSpectralIndex")) for r in tau_blk.rows], dtype=np.float64)
        tau2_spec = np.array([float(_get(r, "rlnReferenceTau2")) for r in tau_blk.rows], dtype=np.float64)
        fsc_spec = np.array([float(_get(r, "rlnGoldStandardFsc")) for r in tau_blk.rows], dtype=np.float64)

        spec_3d = get_fourier_shells(kernel.shape)
        spec_mask = (spec_3d < max_r).astype(np.float32)
        shell_int = np.rint(spec_3d).astype(np.int32)
        max_k = int(shell_int.max())
        sums = np.bincount(shell_int.ravel(), weights=kernel.ravel(), minlength=max_k + 1)
        cnts = np.bincount(shell_int.ravel(), minlength=max_k + 1)
        spec_avg = sums / np.maximum(cnts, 1)
        weight_margin = (spec_avg[shell_int] * 0.001).astype(np.float32)

        idx_pad = spec_idx_1d * padding
        if np.any(tau2_spec != 0):
            reg_1d = 1.0 / (tau2_spec * fudge * (padding**3) + 1e-20)
            reg_grid = np.interp(spec_3d, idx_pad, reg_1d).astype(np.float32)
        else:
            reg_grid = np.zeros_like(kernel, dtype=np.float32)

        scale = (kernel.shape[0] / padding) ** 2
        scale_f32 = np.float32(scale)
        recons_unweight = (real.astype(np.float32, copy=False) + np.complex64(1j) * imag.astype(np.float32, copy=False)) * (spec_mask * scale_f32)

        def _pad_ifft(grid_ft: np.ndarray) -> np.ndarray:
            g = ifft3(grid_ft)
            if padding > 1.0:
                in_sz = g.shape[0]
                out_sz = round(in_sz / padding)
                out_sz += out_sz % 2
                lo = in_sz // 2 - out_sz // 2
                hi = in_sz // 2 + out_sz // 2
                g = g[lo:hi, lo:hi, lo:hi]
            return _gridding_correct(g, padding, orig_size)

        doing_half = ("half1" in star_path.name) or ("half2" in star_path.name)
        has_fsc = bool(np.any(fsc_spec != 0))
        mode = "refine" if doing_half else ("refine_final" if has_fsc else "classification")

        _recons_cache: list[np.ndarray | None] = [None]

        def _get_recons() -> np.ndarray:
            if _recons_cache[0] is None:
                recons_df = (recons_unweight / (kernel + reg_grid + np.float32(1e-30))).astype(np.complex64, copy=False)
                _recons_cache[0] = _pad_ifft(recons_df)
            return _recons_cache[0]

        def _radial(vs: float, sz: int) -> np.ndarray:
            ew = 20.0 * vs
            rad = min(particle_diameter * vs + ew / 2.0, (sz - ew) / 2.0)
            return get_radial_mask(sz, rad, edge_width=ew).numpy()

        if mode in ("refine", "refine_final"):
            recons_df_unfil = (recons_unweight / (kernel + weight_margin + np.float32(1e-30))).astype(np.complex64, copy=False)
            src_vol = _pad_ifft(recons_df_unfil)
        else:
            src_vol = _get_recons()

        target_nv_sz, _ = rescaled_boxsize_from_voxelsize(src_vol.shape[0], pixel_size, self.voxel_size)
        if target_nv_sz == src_vol.shape[0]:
            denoise_in = src_vol
        else:
            src_ft = fft3(src_vol)
            src_ft_nv = rescale_fourier(src_ft, target_nv_sz)
            src_ft_nv *= np.float32((src_ft_nv.shape[0] / src_ft.shape[0]) ** 3)
            denoise_in = ifft3(src_ft_nv)

        rad_nv = _radial(self.voxel_size, denoise_in.shape[0])
        denoised_nv, _, stats = self.denoise_volume(
            denoise_in,
            input_mask=rad_nv,
            strides=strides,
            sample_aiclk=True,
        )
        denoised_nv = denoised_nv * rad_nv
        denoised_ft_nv = fft3(denoised_nv)
        if orig_size == denoised_ft_nv.shape[0]:
            denoised_ft = denoised_ft_nv
        else:
            denoised_ft = rescale_fourier(denoised_ft_nv, orig_size)
            denoised_ft *= np.float32((denoised_ft.shape[0] / denoised_ft_nv.shape[0]) ** 3)

        if mode in ("refine", "refine_final") and has_fsc:
            below = np.where(fsc_spec < (1.0 / 7.0))[0]
            max_idx = (int(below[0]) - 2) if len(below) > 0 else (len(fsc_spec) - 2)
            if max_idx > denoised_ft_nv.shape[-1] - 3:
                rad_orig = rad_nv if (orig_size == denoise_in.shape[0] and abs(pixel_size - self.voxel_size) < 1e-6) else _radial(pixel_size, orig_size)
                cg = _get_crossover_grid(denoised_ft_nv.shape[-1] - 3, orig_size, filter_edge_width=3)
                out_ft = denoised_ft * cg + fft3(_get_recons() * rad_orig) * (1.0 - cg)
            elif skip_spectral_trailing:
                out_ft = denoised_ft
            else:
                cg = _get_crossover_grid(max_idx, orig_size, filter_edge_width=3)
                out_ft = denoised_ft * cg
        else:
            cg = _get_crossover_grid(denoised_ft_nv.shape[-1] - 2, orig_size, filter_edge_width=3)
            out_ft = denoised_ft * cg + fft3(_get_recons()) * (1.0 - cg)

        out = ifft3(out_ft)
        if mode == "refine_final":
            write_mrc(output_path, _get_recons(), voxel_size=pixel_size)
            denoised_path = output_path.with_name(output_path.stem + "_denoised.mrc")
            write_mrc(denoised_path, out, voxel_size=pixel_size)
        else:
            write_mrc(output_path, out, voxel_size=pixel_size)

        stats["mode"] = mode
        stats["star_file"] = str(star_path)
        stats["out_map"] = str(output_path)
        return stats


def run_cli(args: Any) -> int:
    """Entry point invoked by ``tt-cryo blush``."""
    star_file = getattr(args, "star_file", None)
    in_map = getattr(args, "input", None) or star_file
    out_map = getattr(args, "out", None)
    backend = getattr(args, "backend", "ttnn") or "ttnn"
    model_name = getattr(args, "model_name", "v1.0") or "v1.0"
    strides = int(getattr(args, "strides", 20))
    chip = int(getattr(args, "chip", 0))
    voxel_size = getattr(args, "voxel_size", None)
    resample = bool(getattr(args, "resample", False))
    as_json = bool(getattr(args, "json", False))

    from tt_cryo.ax import EXIT_OK, EXIT_USAGE, emit_output

    if not in_map:
        msg = "Specify --in-map / --i <map.mrc> or a RELION external_reconstruct.star file."
        if as_json:
            emit_output("blush", {"status": "error", "stage": "blush", "error": msg}, as_json=True, text_lines=[], exit_code=EXIT_USAGE, error=msg, args=args)
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE

    is_star = str(in_map).endswith(".star")
    if not is_star and not out_map:
        msg = "--out-map / --o is required when denoising an MRC volume."
        if as_json:
            emit_output("blush", {"status": "error", "stage": "blush", "error": msg}, as_json=True, text_lines=[], exit_code=EXIT_USAGE, error=msg, args=args)
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE

    with BlushDenoiser(backend=backend, model_name=model_name, chip=chip, strides=strides) as denoiser:
        if is_star:
            stats = denoiser.run_relion_external_reconstruct(in_map, strides=strides)
        else:
            stats = denoiser.denoise_mrc(
                in_map,
                out_map,
                voxel_size=voxel_size,
                strides=strides,
                resample_to_model_voxel=resample,
                sample_aiclk=(backend == "ttnn"),
            )

    payload = {"status": "ok", "stage": "blush", **stats}
    aiclk_str = f" aiclk={stats['aiclk_mhz_median']}MHz" if "aiclk_mhz_median" in stats else ""
    emit_output(
        "blush",
        payload,
        as_json=as_json,
        text_lines=[
            f"tt-cryo blush ({backend}): {stats['out_map']} "
            f"[{stats['blocks_run']} blocks, {stats['total_time_s']:.2f}s{aiclk_str}]"
        ],
        exit_code=EXIT_OK,
        args=args,
    )
    return EXIT_OK


__all__ = [
    "BLUSH_BLOCK_SIZE",
    "BLUSH_MODELS",
    "BLUSH_VOXEL_SIZE",
    "BlushDenoiser",
    "BlushUNetTTNN",
    "BlushUNetTorch",
    "align_channels",
    "compute_fsc",
    "default_cache_dir",
    "ensure_blush_weights",
    "get_local_std",
    "get_radial_mask",
    "load_blush_torch_model",
    "make_weight_box",
    "pad_volume_for_blocks",
    "run_cli",
    "scanning_block_coords",
    "slice_volume_from_pad",
]
