"""Topaz ResNet8 particle picking on Tenstorrent Blackhole.

Commercial-safe standalone inference port of Topaz ResNet8 (`resnet8_u64` / `resnet8_u32`,
GPL-3.0 upstream weights from tbepler/topaz; Bepler et al., Nat Methods 2019,
doi:10.1038/s41592-019-0575-8). Avoids the 4096x4096 Cin=1 tile-padding
cliff via Fourier downsampling (to 4-8 A/px) and exact 2x2 space-to-depth channel packing
on the stride-2 input convolution, plus exact 4x4 polyphase decomposition for dense
`model.fill()` scoring without high-dilation conv2d kernels.
"""

from __future__ import annotations

import glob
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tt_cryo.io.mrc import read_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.pick._fast_host import (
    batch_s2d_2x2_8ch_bf16_fast,
    batch_s2d_2x2_bf16_fast,
    bf16_stitch_h_to_f32_fast,
    fp32_to_bf16_fast,
    fp32_to_bf16_slice_fast,
    topaz_prep_zero_padded_s2d_8ch_bf16_fast,
    topaz_prep_zero_padded_s2d_bf16_fast,
)
from tt_cryo.pick._common import (
    DEFAULT_L1_SMALL_SIZE,
    DEFAULT_TRACE_REGION_SIZE,
    bf16_torch_to_float32,
    float32_to_bf16_torch,
    AiclkSampler,
    TTNNConv2dOp,
    ensure_weight,
    fold_stride2_conv_weights_2x2,
    has_multi_cq,
    make_compute_config,
    open_device,
    space_to_depth_2x2,
    space_to_depth_2x2_nhwc,
)
from tt_cryo.primitives.device import (
    program_cache_for,
    from_device_row_major_wide,
    to_device_row_major_wide,
    wide_row_major_shape,
)

TOPAZ_COMMIT_SHA = "021faba2b70834decf3e1c77bd2092b46e751cc5"

TOPAZ_MODELS: dict[str, tuple[str, int, str]] = {
    "resnet8_u64": (
        f"https://raw.githubusercontent.com/tbepler/topaz/{TOPAZ_COMMIT_SHA}/topaz/pretrained/detector/resnet8_u64.sav",
        64,
        "d8de1df60ce9f18c62b24a936ef8c45e06a06e3e67fc14709d329245985c16f5",
    ),
    "resnet8_u32": (
        f"https://raw.githubusercontent.com/tbepler/topaz/{TOPAZ_COMMIT_SHA}/topaz/pretrained/detector/resnet8_u32.sav",
        32,
        "c1e4e6fdf4cd5368f95198baf27b49f777c3cf6f92330322e7d4e5ef3fcc6423",
    ),
}

RESNET8_RECEPTIVE_FIELD = 71
RESNET8_PAD = RESNET8_RECEPTIVE_FIELD // 2  # 35


def load_topaz_state_dict(
    model_name: str = "resnet8_u64",
    weights_path: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    """Load official Topaz ResNet8 pretrained state_dict and unit width."""
    if model_name not in TOPAZ_MODELS:
        raise ValueError(f"Unknown Topaz model {model_name!r}; expected one of {sorted(TOPAZ_MODELS)}")
    url, units, sha256 = TOPAZ_MODELS[model_name]
    path = (
        Path(weights_path)
        if weights_path is not None
        else ensure_weight(url, f"topaz/{model_name}.sav", sha256=sha256)
    )
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"Expected state_dict dict in {path}, got {type(sd)}")
    return sd, units


class TopazResNet8(nn.Module):
    """Exact static PyTorch implementation of Topaz LinearClassifier(ResNet8(bn=False))."""

    def __init__(self, units: int = 64) -> None:
        super().__init__()
        u = int(units)
        self.units = u
        self.width = RESNET8_RECEPTIVE_FIELD

        self.conv0 = nn.Conv2d(1, u, kernel_size=7, stride=2, bias=True)
        self.res1_conv0 = nn.Conv2d(u, u, kernel_size=3, stride=1, dilation=1, bias=True)
        self.res1_conv1 = nn.Conv2d(u, u, kernel_size=3, stride=1, dilation=2, bias=True)

        self.res2_conv0 = nn.Conv2d(u, u, kernel_size=3, stride=1, dilation=1, bias=True)
        self.res2_conv1 = nn.Conv2d(u, 2 * u, kernel_size=3, stride=2, dilation=2, bias=True)
        self.res2_proj = nn.Conv2d(u, 2 * u, kernel_size=1, stride=2, bias=False)

        self.res3_conv0 = nn.Conv2d(2 * u, 2 * u, kernel_size=3, stride=1, dilation=1, bias=True)
        self.res3_conv1 = nn.Conv2d(2 * u, 2 * u, kernel_size=3, stride=1, dilation=2, bias=True)

        self.conv4 = nn.Conv2d(2 * u, 4 * u, kernel_size=5, stride=1, bias=True)
        self.classifier = nn.Conv2d(4 * u, 1, kernel_size=1, stride=1, bias=True)

    def load_topaz_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        mapping = {
            "conv0.weight": "features.features.0.conv.weight",
            "conv0.bias": "features.features.0.conv.bias",
            "res1_conv0.weight": "features.features.1.conv0.weight",
            "res1_conv0.bias": "features.features.1.conv0.bias",
            "res1_conv1.weight": "features.features.1.conv1.weight",
            "res1_conv1.bias": "features.features.1.conv1.bias",
            "res2_proj.weight": "features.features.2.proj.weight",
            "res2_conv0.weight": "features.features.2.conv0.weight",
            "res2_conv0.bias": "features.features.2.conv0.bias",
            "res2_conv1.weight": "features.features.2.conv1.weight",
            "res2_conv1.bias": "features.features.2.conv1.bias",
            "res3_conv0.weight": "features.features.3.conv0.weight",
            "res3_conv0.bias": "features.features.3.conv0.bias",
            "res3_conv1.weight": "features.features.3.conv1.weight",
            "res3_conv1.bias": "features.features.3.conv1.bias",
            "conv4.weight": "features.features.4.conv.weight",
            "conv4.bias": "features.features.4.conv.bias",
            "classifier.weight": "classifier.weight",
            "classifier.bias": "classifier.bias",
        }
        remapped = {dst: sd[src] for dst, src in mapping.items()}
        self.load_state_dict(remapped)

    def forward_strided(self, x: torch.Tensor) -> torch.Tensor:
        """Unfilled stride-4 forward pass (no padding added)."""
        h = F.relu(self.conv0(x))
        r = F.relu(self.res1_conv0(h))
        r = self.res1_conv1(r)
        h = F.relu(r + h[:, :, 3:-3, 3:-3])

        r = F.relu(self.res2_conv0(h))
        r = self.res2_conv1(r)
        p = self.res2_proj(h[:, :, 3:-3, 3:-3])
        h = F.relu(r + p)

        r = F.relu(self.res3_conv0(h))
        r = self.res3_conv1(r)
        h = F.relu(r + h[:, :, 3:-3, 3:-3])

        h = F.relu(self.conv4(h))
        return self.classifier(h)

    def forward_dense(self, x: torch.Tensor) -> torch.Tensor:
        """Exact `model.fill()` dense pixel-by-pixel score map (output H, W == input H, W)."""
        x_pad = F.pad(x, (RESNET8_PAD, RESNET8_PAD, RESNET8_PAD, RESNET8_PAD))
        h = F.relu(F.conv2d(x_pad, self.conv0.weight, self.conv0.bias, stride=1, dilation=1))

        r = F.relu(F.conv2d(h, self.res1_conv0.weight, self.res1_conv0.bias, dilation=2))
        r = F.conv2d(r, self.res1_conv1.weight, self.res1_conv1.bias, dilation=4)
        h = F.relu(r + h[:, :, 6:-6, 6:-6])

        r = F.relu(F.conv2d(h, self.res2_conv0.weight, self.res2_conv0.bias, dilation=2))
        r = F.conv2d(r, self.res2_conv1.weight, self.res2_conv1.bias, dilation=4)
        p = F.conv2d(h[:, :, 6:-6, 6:-6], self.res2_proj.weight)
        h = F.relu(r + p)

        r = F.relu(F.conv2d(h, self.res3_conv0.weight, self.res3_conv0.bias, dilation=4))
        r = F.conv2d(r, self.res3_conv1.weight, self.res3_conv1.bias, dilation=8)
        h = F.relu(r + h[:, :, 12:-12, 12:-12])

        h = F.relu(F.conv2d(h, self.conv4.weight, self.conv4.bias, dilation=4))
        return F.conv2d(h, self.classifier.weight, self.classifier.bias)

    def forward(self, x: torch.Tensor, mode: str = "dense") -> torch.Tensor:
        if mode == "dense":
            return self.forward_dense(x)
        if mode == "strided":
            x_pad = F.pad(x, (RESNET8_PAD, RESNET8_PAD, RESNET8_PAD, RESNET8_PAD))
            return self.forward_strided(x_pad)
        raise ValueError(f"Unknown Topaz mode {mode!r} (expected dense or strided)")


def load_torch_topaz(
    model_name: str = "resnet8_u64",
    weights_path: str | Path | None = None,
) -> TopazResNet8:
    sd, units = load_topaz_state_dict(model_name, weights_path)
    model = TopazResNet8(units=units).eval()
    model.load_topaz_state_dict(sd)
    return model


def downsample_micrograph(image: np.ndarray, scale: int = 4) -> np.ndarray:
    """Fourier-crop downsample a 2D micrograph by integer factor `scale` (Topaz standard)."""
    arr = np.asarray(image, dtype=np.float32)
    if scale <= 1:
        return arr
    h, w = arr.shape
    nh = max(32, int(round(h / scale)))
    nw = max(32, int(round(w / scale)))
    # Fourier cropping preserves high-frequency contrast without aliasing
    fft = np.fft.rfft2(arr)
    nh_top = (nh + 1) // 2
    nh_bot = nh - nh_top
    nw_r = nw // 2 + 1
    out_fft = np.zeros((nh, nw_r), dtype=np.complex64)
    out_fft[:nh_top, :nw_r] = fft[:nh_top, :nw_r]
    if nh_bot > 0:
        out_fft[nh - nh_bot :, :nw_r] = fft[h - nh_bot :, :nw_r]
    down = np.fft.irfft2(out_fft, s=(nh, nw)) * (float(nh * nw) / float(h * w))
    return down.astype(np.float32)


def normalize_micrograph(image: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-std float32 normalization (safe against float16 overflow)."""
    arr = np.asarray(image, dtype=np.float32)
    mean = float(np.mean(arr, dtype=np.float64))
    std = float(np.std(arr, dtype=np.float64))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)


def nms_2d(
    score_map: np.ndarray,
    radius: int = 8,
    threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy 2D non-maximum suppression matching Topaz extract semantics.

    Returns `(coords_xy, scores)` where `coords_xy` has shape `(K, 2)` in `(x, y)` order.
    """
    sm = np.asarray(score_map, dtype=np.float32)
    h, w = sm.shape
    mask = sm >= threshold
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    vals = sm[ys, xs]
    order = np.argsort(vals)[::-1]
    ys = ys[order]
    xs = xs[order]
    vals = vals[order]

    r = max(1, int(radius))
    r2 = r * r
    suppressed = np.zeros((h, w), dtype=bool)
    # Precompute circular suppression disk offsets
    dy, dx = np.ogrid[-r : r + 1, -r : r + 1]
    disk = (dy * dy + dx * dx) <= r2

    kept_xy: list[tuple[float, float]] = []
    kept_scores: list[float] = []
    for y, x, v in zip(ys, xs, vals):
        if suppressed[y, x]:
            continue
        kept_xy.append((float(x), float(y)))
        kept_scores.append(float(v))
        y0 = max(0, y - r)
        y1 = min(h, y + r + 1)
        x0 = max(0, x - r)
        x1 = min(w, x + r + 1)
        suppressed[y0:y1, x0:x1] |= disk[y0 - (y - r) : y1 - (y - r), x0 - (x - r) : x1 - (x - r)]

    return np.array(kept_xy, dtype=np.float32), np.array(kept_scores, dtype=np.float32)



_TOPAZ_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_K_S2D_8CH_PAD = str(_TOPAZ_KERNELS_DIR / "s2d_8ch_pad" / "reader.cpp")
_K_CROP_SPLIT_2X2 = str(_TOPAZ_KERNELS_DIR / "crop_split_2x2" / "reader.cpp")
_K_CROP_TILE_TO_RM = str(_TOPAZ_KERNELS_DIR / "crop_tile_to_rm" / "reader.cpp")
_K_CROP_SHARDED_TO_SHARDED = str(_TOPAZ_KERNELS_DIR / "crop_sharded_to_sharded" / "reader.cpp")
_K_CLS_EXTRACT = str(_TOPAZ_KERNELS_DIR / "cls_extract" / "reader.cpp")
_K_CLS1X1_READER = str(_TOPAZ_KERNELS_DIR / "cls1x1_extract" / "reader.cpp")
_K_CLS1X1_COMPUTE = str(_TOPAZ_KERNELS_DIR / "cls1x1_extract" / "compute.cpp")
_K_CLS1X1_WRITER = str(_TOPAZ_KERNELS_DIR / "cls1x1_extract" / "writer.cpp")
_K_CROP_SPLIT_2X2_SHARDED = str(_TOPAZ_KERNELS_DIR / "crop_split_2x2_sharded" / "reader.cpp")
_K_CONV3X3_R = str(_TOPAZ_KERNELS_DIR / "conv3x3_sharded" / "reader.cpp")
_K_CONV3X3_C = str(_TOPAZ_KERNELS_DIR / "conv3x3_sharded" / "compute.cpp")
_K_PROJ1X1_S2_R = str(_TOPAZ_KERNELS_DIR / "proj1x1_s2_add_relu" / "reader.cpp")
_K_PROJ1X1_S2_C = str(_TOPAZ_KERNELS_DIR / "proj1x1_s2_add_relu" / "compute.cpp")
_K_SPLIT_B4_TO_2XB2 = str(_TOPAZ_KERNELS_DIR / "split_b4_to_2xb2" / "reader.cpp")
_K_DRAM_4KB_TO_SHARDED = str(_TOPAZ_KERNELS_DIR / "dram_4kb_to_sharded" / "reader.cpp")


def _s2d_8ch_pad_op(img_dev: Any, x_dev: Any, h: int, w: int, hs: int, ws: int, y0: int, x0: int) -> Any:
    import ttnn

    dev = img_dev.device()
    g = dev.compute_with_storage_grid_size()
    nx, ny = int(g.x), int(g.y)
    ncores = nx * ny
    nhw = hs * ws
    per_core_h = ((nhw + ncores - 1) // ncores + 31) // 32 * 32
    half_r = (per_core_h + 1) // 2
    half_w = per_core_h - half_r
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cy in range(ny):
        for cx in range(nx):
            cid = cy * nx + cx
            r0 = cid * per_core_h
            rt_r[cx][cy] = [r0, half_r, 0]
            rt_w[cx][cy] = [r0 + half_r, half_w, half_r]
    row_cb = ((w * 2 + 63) // 64) * 64
    cbs = [
        ttnn.CBDescriptor(
            total_size=row_cb,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=row_cb)],
        )
        for i in range(4)
    ]
    acc = list(ttnn.TensorAccessorArgs(img_dev).get_compile_time_args())
    cargs = [img_dev.buffer_address(), x_dev.buffer_address(), h, w, hs, ws, y0 & 0xFFFFFFFF, x0 & 0xFFFFFFFF]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_S2D_8CH_PAD,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [0, 1],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_S2D_8CH_PAD,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [2, 3],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([img_dev, x_dev], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return x_dev


def _crop_sharded_to_sharded_op(h3_sh: Any, hh: int, hw: int, crop: int = 6) -> tuple[Any, int, int]:
    import ttnn

    dev = h3_sh.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    ncores = gx * gy
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    noc_xys = []
    for y in range(gy):
        for x in range(gx):
            wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
            noc_xys.append((int(wc.x) << 16) | int(wc.y))
    ch, cw = hh - 2 * crop, hw - 2 * crop
    total_out = ch * cw
    tr_in = int(h3_sh.memory_config().shard_spec.shape[0]) // 32
    per_h = ((total_out + ncores - 1) // ncores + 31) // 32 * 32
    sh_spec = ttnn.ShardSpec(all_cores, (per_h, 128), ttnn.ShardOrientation.ROW_MAJOR)
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, total_out, 128]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=sh_spec,
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    rt_r, rt_w = [], []
    for y in range(gy):
        for x in range(gx):
            cid = y * gx + x
            p0 = min(cid * per_h, total_out)
            p1 = min((cid + 1) * per_h, total_out)
            cnt = p1 - p0
            h0 = cnt // 2
            h1 = cnt - h0
            c = ttnn.CoreCoord(x, y)
            rt_r.append((c, [p0, h0, 0]))
            rt_w.append((c, [p0 + h0, h1, h0]))
    src_is_rm = h3_sh.layout == ttnn.ROW_MAJOR_LAYOUT
    cargs = [h3_sh.buffer_address(), out.buffer_address(), hh, hw, ch, cw, crop, 0, tr_in] + noc_xys
    cbs = (
        []
        if src_is_rm
        else [
            ttnn.CBDescriptor(
                total_size=4 * 2048,
                core_ranges=all_cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
            )
            for i in (0, 1)
        ]
    )
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_SHARDED_TO_SHARDED,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[0, 1 if src_is_rm else 0],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_SHARDED_TO_SHARDED,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[1, 1 if src_is_rm else 0],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([h3_sh, out], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return out, ch, cw


def _crop_split_2x2_op(h3_i: Any, hh: int, hw: int, crop: int = 12) -> tuple[Any, Any, int, int]:
    import ttnn

    dev = h3_i.device()
    ch = (hh - 2 * crop) // 2
    cw = (hw - 2 * crop) // 2
    c0 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([2, ch, cw, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG
    )
    c1 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([2, ch, cw, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    nx, ny = int(g.x), int(g.y)
    ncores = nx * ny
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    n_riscs = ncores * 2
    total_u = 4 * ch * cw
    base_n = total_u // n_riscs
    rem_n = total_u % n_riscs
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cid = cy * nx + cx
            nr = base_n + (1 if (2 * cid) < rem_n else 0)
            nw = base_n + (1 if (2 * cid + 1) < rem_n else 0)
            rt_r[cx][cy] = [cur, nr]
            cur += nr
            rt_w[cx][cy] = [cur, nw]
            cur += nw

    cbs = [
        ttnn.CBDescriptor(
            total_size=16 * 256,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=256)],
        )
        for i in (0, 1)
    ]
    acc = (
        list(ttnn.TensorAccessorArgs(h3_i).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(c0).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(c1).get_compile_time_args())
    )
    cargs = [h3_i.buffer_address(), c0.buffer_address(), c1.buffer_address(), hw, crop, ch, cw]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_SPLIT_2X2,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [0],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_SPLIT_2X2,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [1],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([h3_i, c0, c1], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return c0, c1, ch, cw


def _cls_extract_op(y_sh: Any, out_dram: Any, dst_tile_off: int, n_tiles: int) -> None:
    import ttnn

    dev = y_sh.device()
    ss = y_sh.memory_config().shard_spec
    grid = ss.grid
    tr_per_core = int(ss.shape[0]) // 32
    cores = ttnn.corerange_to_cores(grid, row_wise=True)
    rt_r, rt_w = [], []
    for cid, c in enumerate(cores):
        t0 = min(cid * tr_per_core, n_tiles)
        t1 = min((cid + 1) * tr_per_core, n_tiles)
        cnt = t1 - t0
        h0 = cnt // 2
        h1 = cnt - h0
        rt_r.append((c, [t0, h0, 0]))
        rt_w.append((c, [t0 + h0, h1, h0]))
    cbs = [
        ttnn.CBDescriptor(
            total_size=16 * 64,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=64)],
        )
        for i in (0, 1)
    ]
    acc = list(ttnn.TensorAccessorArgs(out_dram).get_compile_time_args())
    cargs = [y_sh.buffer_address(), out_dram.buffer_address(), dst_tile_off]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CLS_EXTRACT,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [0],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CLS_EXTRACT,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [1],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([y_sh, out_dram], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))


def _cls1x1_extract_op(
    h4_sh: Any, w_cls: Any, b_cls: Any, out_dram: Any, dst_tile_off: int, n_tiles: int
) -> None:
    """Fused 1x1 classifier (N, C) @ (C, 32) + bias + col-0 DRAM extract directly from L1 height-sharded TILE h4."""
    import ttnn

    dev = h4_sh.device()
    ss = h4_sh.memory_config().shard_spec
    grid = ss.grid
    tr_per_core = int(ss.shape[0]) // 32
    kt = int(ss.shape[1]) // 32
    cores = ttnn.corerange_to_cores(grid, row_wise=True)

    rows: dict[int, list[Any]] = {}
    for c in cores:
        rows.setdefault(int(c.y), []).append(c)
    rargs_by_core: dict[tuple[int, int], list[int]] = {}
    for y, rc in rows.items():
        rc.sort(key=lambda cc: int(cc.x))
        contiguous = (len(rc) > 1) and (int(rc[-1].x) - int(rc[0].x) + 1 == len(rc))
        if contiguous:
            lwc = dev.worker_core_from_logical_core(rc[0])
            s0 = dev.worker_core_from_logical_core(rc[1])
            s1 = dev.worker_core_from_logical_core(rc[-1])
            s_xy = (int(lwc.x) << 16) | int(lwc.y)
            m_start = (int(s0.x) << 16) | int(s0.y)
            m_end = (int(s1.x) << 16) | int(s1.y)
            rargs_by_core[(int(rc[0].x), y)] = [1, m_start, m_end, len(rc) - 1, s_xy]
            for c in rc[1:]:
                rargs_by_core[(int(c.x), y)] = [0, 0, 0, 0, s_xy]
        else:
            for c in rc:
                rargs_by_core[(int(c.x), y)] = [1, 0, 0, 0, 0]

    rt_r, rt_c, rt_w = [], [], []
    for cid, c in enumerate(cores):
        t0 = min(cid * tr_per_core, n_tiles)
        t1 = min((cid + 1) * tr_per_core, n_tiles)
        cnt = t1 - t0
        rt_r.append((c, rargs_by_core[(int(c.x), int(c.y))]))
        rt_c.append((c, [cnt]))
        rt_w.append((c, [t0, cnt]))

    m_blk = 4
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, h4_sh),
        ttnn.CBDescriptor(
            total_size=kt * 2048,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=4096,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.float32, page_size=4096)],
        ),
        ttnn.CBDescriptor(
            total_size=16 * 64,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=64)],
        ),
        ttnn.CBDescriptor(
            total_size=2 * m_blk * 2048,
            core_ranges=grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=ttnn.bfloat16, page_size=2048)],
        ),
    ]
    w_acc = list(ttnn.TensorAccessorArgs(w_cls).get_compile_time_args())
    b_acc = list(ttnn.TensorAccessorArgs(b_cls).get_compile_time_args())
    out_acc = list(ttnn.TensorAccessorArgs(out_dram).get_compile_time_args())
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CLS1X1_READER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=w_acc + b_acc + [kt],
        runtime_args=rt_r,
        common_runtime_args=[w_cls.buffer_address(), b_cls.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    kc = ttnn.KernelDescriptor(
        kernel_source=_K_CLS1X1_COMPUTE,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=[kt, m_blk],
        runtime_args=rt_c,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CLS1X1_WRITER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=out_acc,
        runtime_args=rt_w,
        common_runtime_args=[out_dram.buffer_address(), dst_tile_off],
        config=ttnn.WriterConfigDescriptor(),
    )
    sems = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
        ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
    ]
    ttnn.generic_op(
        [h4_sh, w_cls, b_cls, out_dram],
        ttnn.ProgramDescriptor(kernels=[kr, kw, kc], semaphores=sems, cbs=cbs),
    )


def _dram_4kb_to_sharded_op(c1_4kb: Any, half_px: int) -> Any:
    """Dual-RISC DRAM 4 KB-page (16x128 bf16) -> HEIGHT_SHARDED L1 ROW_MAJOR [1, 1, half_px, 128]."""
    import ttnn

    dev = c1_4kb.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    ncores = gx * gy
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    per_h = ((half_px + ncores - 1) // ncores + 31) // 32 * 32
    sh_spec = ttnn.ShardSpec(all_cores, (per_h, 128), ttnn.ShardOrientation.ROW_MAJOR)
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, half_px, 128]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=sh_spec,
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    rt_r, rt_w = [], []
    for y in range(gy):
        for x in range(gx):
            cid = y * gx + x
            p0 = min(cid * per_h, half_px)
            p1 = min((cid + 1) * per_h, half_px)
            npages = (p1 - p0) // 16
            pg0 = p0 // 16
            n0 = npages // 2
            n1 = npages - n0
            c = ttnn.CoreCoord(x, y)
            rt_r.append((c, [pg0, n0, 0]))
            rt_w.append((c, [pg0 + n0, n1, n0 * 4096]))
    acc = list(ttnn.TensorAccessorArgs(c1_4kb).get_compile_time_args())
    cargs = [c1_4kb.buffer_address(), out.buffer_address()]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_DRAM_4KB_TO_SHARDED,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc,
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_DRAM_4KB_TO_SHARDED,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc,
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([c1_4kb, out], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=[]))
    return out


def _crop_split_2x2_sharded_op(h3_sh: Any, hh: int, hw: int, crop: int = 12) -> tuple[Any, Any, int, int, bool]:
    """Fused HEIGHT_SHARDED TILE -> (c0: HEIGHT_SHARDED L1 RM, c1: DRAM 4KB-page or 256B RM) border-crop + 2x2 split."""
    import ttnn

    dev = h3_sh.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    ncores = gx * gy
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})

    src_ss = h3_sh.memory_config().shard_spec
    tr_in = int(src_ss.shape[0]) // 32
    src_cores = ttnn.corerange_to_cores(src_ss.grid, row_wise=True)
    noc_xys = []
    for c in src_cores:
        wc = dev.worker_core_from_logical_core(c)
        noc_xys.append((int(wc.x) << 16) | int(wc.y))

    ch = (hh - 2 * crop) // 2
    cw = (hw - 2 * crop) // 2
    half_px = 2 * ch * cw
    per_h = ((half_px + ncores - 1) // ncores + 31) // 32 * 32
    use_4kb = (half_px % 16 == 0)
    sh_spec = ttnn.ShardSpec(all_cores, (per_h, 128), ttnn.ShardOrientation.ROW_MAJOR)
    c0 = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, half_px, 128]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=sh_spec,
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    if use_4kb:
        c1 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, half_px // 16, 16 * 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        c1 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([2, ch, cw, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
    rt_r, rt_w = [], []
    for y in range(gy):
        for x in range(gx):
            cid = y * gx + x
            p0 = min(cid * per_h, half_px)
            p1 = min((cid + 1) * per_h, half_px)
            cnt = p1 - p0
            if use_4kb:
                h0 = ((cnt // 16) // 2) * 16
                h1 = cnt - h0
            else:
                h0 = cnt // 2
                h1 = cnt - h0
            c = ttnn.CoreCoord(x, y)
            rt_r.append((c, [p0, h0, 0]))
            rt_w.append((c, [p0 + h0, h1, h0]))
    src_is_rm = h3_sh.layout == ttnn.ROW_MAJOR_LAYOUT
    cbs = (
        []
        if src_is_rm
        else [
            ttnn.CBDescriptor(
                total_size=8 * 2048,
                core_ranges=all_cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
            )
            for i in (0, 1)
        ]
    ) + [
        ttnn.CBDescriptor(
            total_size=32 * 256,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=256)],
        )
        for i in (2, 3)
    ]
    acc = list(ttnn.TensorAccessorArgs(c1).get_compile_time_args())
    cargs = [h3_sh.buffer_address(), c0.buffer_address(), c1.buffer_address(), hw, crop, ch, cw, tr_in] + noc_xys
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_SPLIT_2X2_SHARDED,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [0, 2, 1 if use_4kb else 0, 1 if src_is_rm else 0],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_SPLIT_2X2_SHARDED,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [1, 3, 1 if use_4kb else 0, 1 if src_is_rm else 0],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([h3_sh, c0, c1], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return c0, c1, ch, cw, use_4kb


def _crop_split_2x2_b4_l1_op(
    h2_sh: Any, hh: int, hw: int, crop_x: int = 6, crop_res: int = 12
) -> tuple[Any, Any, int, int, int, int]:
    """Dual-RISC pure L1->L1 crop + 2x2 parity split into B=4 tensors.

    BRISC produces x_b4 (ROW_MAJOR, HEIGHT_SHARDED in L1, crop=crop_x) for res3_conv0(d=1, pad=0).
    NCRISC produces res_b4 (TILE_LAYOUT, HEIGHT_SHARDED in L1, crop=crop_res) for res3 residual add.
    """
    import ttnn

    dev = h2_sh.device()
    ch0, cw0 = (hh - 2 * crop_x) // 2, (hw - 2 * crop_x) // 2
    ch, cw = (hh - 2 * crop_res) // 2, (hw - 2 * crop_res) // 2
    n_x = 4 * ch0 * cw0
    n_r = 4 * ch * cw

    in_spec = h2_sh.memory_config().shard_spec
    in_cores = ttnn.corerange_to_cores(in_spec.grid, row_wise=True)
    sh_in = int(in_spec.shape[0])
    ncores = len(in_cores)

    grid = dev.compute_with_storage_grid_size()
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(grid.x) - 1, int(grid.y) - 1))})
    n_all = int(grid.x) * int(grid.y)
    sh_x = ((n_x + n_all * 32 - 1) // (n_all * 32)) * 32
    sh_r = ((n_r + n_all * 32 - 1) // (n_all * 32)) * 32

    x_b4 = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, n_x, 128]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=ttnn.ShardSpec(all_cores, (sh_x, 128), ttnn.ShardOrientation.ROW_MAJOR),
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    res_b4 = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, n_r, 128]),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=ttnn.ShardSpec(all_cores, (sh_r, 128), ttnn.ShardOrientation.ROW_MAJOR),
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )

    core_xy: list[int] = []
    for c in in_cores:
        wc = dev.worker_core_from_logical_core(c)
        core_xy.append(int(wc.x))
        core_xy.append(int(wc.y))

    in_addr = int(h2_sh.buffer_address())
    x_addr = int(x_b4.buffer_address())
    r_addr = int(res_b4.buffer_address())

    out_cores = ttnn.corerange_to_cores(all_cores, row_wise=True)
    r_rt_args = []
    w_rt_args = []
    for cid, c in enumerate(out_cores):
        r_rt_args.append((c, [in_addr, x_addr, cid] + core_xy))
        w_rt_args.append((c, [in_addr, r_addr, cid] + core_xy))

    kdir = Path(__file__).resolve().parent / "kernels" / "crop_split_2x2_b4_l1"
    rd = ttnn.KernelDescriptor(
        kernel_source=str(kdir / "reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=[hh, hw, crop_x, sh_in, sh_x, ncores],
        runtime_args=r_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    wd = ttnn.KernelDescriptor(
        kernel_source=str(kdir / "writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=[hh, hw, crop_res, sh_in, sh_r, ncores],
        runtime_args=w_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )
    cb0 = ttnn.CBDescriptor(
        total_size=8192,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
    )
    cb1 = ttnn.CBDescriptor(
        total_size=8192,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
    )
    prog = ttnn.ProgramDescriptor(kernels=[rd, wd], semaphores=[], cbs=[cb0, cb1])
    ttnn.generic_op([h2_sh, x_b4, res_b4], prog)
    return x_b4, res_b4, ch0, cw0, ch, cw




def _split_b4_to_2xb2_op(h3_b4: Any, ch: int, cw: int) -> tuple[Any, Any]:
    """Dual-RISC split of B=4 HEIGHT_SHARDED TILE L1 tensor -> (c0: L1 HEIGHT_SHARDED RM, c1: DRAM RM)."""
    import ttnn

    dev = h3_b4.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    ncores = gx * gy
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})

    src_ss = h3_b4.memory_config().shard_spec
    sh_in = int(src_ss.shape[0])
    src_cores = ttnn.corerange_to_cores(src_ss.grid, row_wise=True)
    noc_xys = []
    for c in src_cores:
        wc = dev.worker_core_from_logical_core(c)
        noc_xys.append((int(wc.x) << 16) | int(wc.y))

    half_px = 2 * ch * cw
    per_h = ((half_px + ncores - 1) // ncores + 31) // 32 * 32
    sh_spec = ttnn.ShardSpec(all_cores, (per_h, 128), ttnn.ShardOrientation.ROW_MAJOR)
    c0 = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, half_px, 128]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=sh_spec,
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    c1 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([2, ch, cw, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    rt_args = []
    for y in range(gy):
        for x in range(gx):
            cid = y * gx + x
            p0 = min(cid * per_h, half_px)
            p1 = min((cid + 1) * per_h, half_px)
            rt_args.append((ttnn.CoreCoord(x, y), [p0, p1 - p0]))

    cbs = [
        ttnn.CBDescriptor(
            total_size=8192,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
        )
        for i in (0, 1)
    ] + [
        ttnn.CBDescriptor(
            total_size=16 * 256,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=256)],
        )
    ]
    acc = list(ttnn.TensorAccessorArgs(c1).get_compile_time_args())
    cargs = [h3_b4.buffer_address(), c0.buffer_address(), c1.buffer_address(), half_px, sh_in] + noc_xys
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_SPLIT_B4_TO_2XB2,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [0, 0, 2],
        runtime_args=rt_args,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_SPLIT_B4_TO_2XB2,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=acc + [1, 1, 2],
        runtime_args=rt_args,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([h3_b4, c0, c1], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return c0, c1


def _prep_conv3x3_wb(w_pt: torch.Tensor, b_pt: torch.Tensor, dev: Any) -> tuple[Any, Any]:
    """Pack (Cout, Cin, 3, 3) weight -> (9*Cin, Cout) bfp8 TILE DRAM and (Cout,) bias -> (32, Cout) bf16 TILE DRAM."""
    import ttnn

    cout, cin, _, _ = w_pt.shape
    w_2d = w_pt.detach().float().permute(2, 3, 1, 0).reshape(9 * cin, cout).contiguous()
    w_tt = ttnn.from_torch(
        w_2d, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    b_2d = b_pt.detach().float().reshape(1, cout).expand(32, cout).contiguous()
    b_tt = ttnn.from_torch(
        b_2d, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return w_tt, b_tt


def _conv3x3_sharded_op(
    x_sh: Any,
    w_tt: Any,
    b_tt: Any,
    h: int,
    w: int,
    cin: int,
    cout: int,
    dil: int,
    stride: int,
    *,
    res: Any = None,
    fused_relu: bool = True,
    out_tile: bool = True,
    lofi: bool = False,
    crop: int = 0,
    fp32_acc: bool = False,
) -> Any:
    """Row-multicast split-reader height-sharded 3x3 conv2d with optional fused residual add + ReLU."""
    import ttnn

    dev = x_sh.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    ncores = gx * gy
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    kt, nt = cin // 32, cout // 32
    if crop > 0:
        assert stride == 1
        h_out = h - 2 * crop
        w_out = w - 2 * crop
    else:
        h_out = (h + stride - 1) // stride
        w_out = (w + stride - 1) // stride
    tot_out = h_out * w_out
    per_h_out = ((tot_out + ncores - 1) // ncores + 31) // 32 * 32
    out_layout = ttnn.TILE_LAYOUT if out_tile else ttnn.ROW_MAJOR_LAYOUT
    sh_spec = ttnn.ShardSpec(all_cores, (per_h_out, cout), ttnn.ShardOrientation.ROW_MAJOR)
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, tot_out, cout]),
            dtype=ttnn.bfloat16,
            layout=out_layout,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=sh_spec,
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    src_ss = x_sh.memory_config().shard_spec
    per_h_in = int(src_ss.shape[0])
    src_cores = ttnn.corerange_to_cores(src_ss.grid, row_wise=True)
    noc_xys = []
    for c in src_cores:
        wc = dev.worker_core_from_logical_core(c)
        noc_xys.append((int(wc.x) << 16) | int(wc.y))

    rt_r, rt_w, rt_c = [], [], []
    for y in range(gy):
        leader_wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y))
        r0_wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(1, y))
        r1_wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(gx - 1, y))
        m_start = (int(r0_wc.x) << 16) | int(r0_wc.y)
        m_end = (int(r1_wc.x) << 16) | int(r1_wc.y)
        s_xy = (int(leader_wc.x) << 16) | int(leader_wc.y)
        for x in range(gx):
            cid = y * gx + x
            p0 = min(cid * per_h_out, tot_out)
            p1 = min((cid + 1) * per_h_out, tot_out)
            n_blk = (p1 - p0 + 31) // 32
            c = ttnn.CoreCoord(x, y)
            is_s = 1 if x == 0 else 0
            rargs = [p0, n_blk, cid, is_s, m_start, m_end, gx - 1, s_xy]
            rt_r.append((c, rargs))
            rt_w.append((c, rargs))
            rt_c.append((c, [n_blk]))

    in_tiles = 9 * kt
    w_tiles = 9 * kt * nt
    m_blk = (2 if nt == 2 else 1) if fp32_acc else (4 if nt == 2 else 2)
    k_sub = 4 if (kt == 2 and tot_out <= 150_000) else (5 if (kt == 4 and tot_out <= 40_000) else 1)
    t_blk = m_blk * k_sub
    in_bufs = 4 if kt == 2 else (3 if (kt < 4 or tot_out <= 65_000) else 1)
    cbs = [
        ttnn.CBDescriptor(
            total_size=in_bufs * in_tiles * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=in_bufs * in_tiles * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=t_blk * in_tiles * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=w_tiles * 1088,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat8_b, page_size=1088)],
        ),
        ttnn.CBDescriptor(
            total_size=nt * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.cb_descriptor_from_sharded_tensor(16, out),
    ]
    fused_res = 0
    read_res_tile = 0
    res_addr = 0
    per_h_res = 0
    res_noc_xys: list[int] = []
    tensors = [x_sh, w_tt, b_tt, out]
    if res is not None:
        tensors.append(res)
        if crop > 0:
            assert res.layout == ttnn.TILE_LAYOUT
            fused_res = 3
            read_res_tile = 1
            res_addr = int(res.buffer_address())
            res_ss = res.memory_config().shard_spec
            per_h_res = int(res_ss.shape[0])
            for c in ttnn.corerange_to_cores(res_ss.grid, row_wise=True):
                wc = dev.worker_core_from_logical_core(c)
                res_noc_xys.append((int(wc.x) << 16) | int(wc.y))
            cbs.extend([
                ttnn.CBDescriptor(
                    total_size=t_blk * nt * 2048,
                    core_ranges=all_cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.bfloat16, page_size=2048)],
                ),
                ttnn.CBDescriptor(
                    total_size=2 * nt * 2048,
                    core_ranges=all_cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=7, data_format=ttnn.bfloat16, page_size=2048)],
                ),
                ttnn.CBDescriptor(
                    total_size=2 * nt * 2048,
                    core_ranges=all_cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=8, data_format=ttnn.bfloat16, page_size=2048)],
                ),
                ttnn.CBDescriptor(
                    total_size=nt * 2048,
                    core_ranges=all_cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=9, data_format=ttnn.bfloat16, page_size=2048)],
                ),
                ttnn.CBDescriptor(
                    total_size=nt * 2048,
                    core_ranges=all_cores,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=10, data_format=ttnn.bfloat16, page_size=2048)],
                ),
            ])
        else:
            fused_res = 1 if res.layout == ttnn.TILE_LAYOUT else 2
            cbs.append(ttnn.cb_descriptor_from_sharded_tensor(5, res))
            if fused_res == 2:
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=t_blk * nt * 2048,
                        core_ranges=all_cores,
                        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.bfloat16, page_size=2048)],
                    )
                )

    w_acc = list(ttnn.TensorAccessorArgs(w_tt).get_compile_time_args())
    b_acc = list(ttnn.TensorAccessorArgs(b_tt).get_compile_time_args())
    cargs = [
        x_sh.buffer_address(), w_tt.buffer_address(), b_tt.buffer_address(),
        h, w, h_out, w_out, per_h_in, res_addr, per_h_res, len(noc_xys),
    ] + noc_xys + res_noc_xys
    sems = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=all_cores, initial_value=0),
        ttnn.SemaphoreDescriptor(id=1, core_ranges=all_cores, initial_value=0),
    ]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CONV3X3_R,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=w_acc + b_acc + [kt, nt, dil, stride, 0, crop, read_res_tile],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CONV3X3_R,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=w_acc + b_acc + [kt, nt, dil, stride, 1, crop, read_res_tile],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    cc_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=fp32_acc,
        math_approx_mode=False,
    )
    kc = ttnn.KernelDescriptor(
        kernel_source=_K_CONV3X3_C,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[kt, nt, 1 if fused_relu else 0, fused_res, 1 if out_tile else 0, m_blk, k_sub],
        runtime_args=rt_c,
        config=cc_cfg,
    )
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=[kr, kw, kc], semaphores=sems, cbs=cbs))
    return out


def _proj1x1_s2_add_relu_op(
    h_sh: Any,
    r_sh: Any,
    w_tt: Any,
    h: int,
    w: int,
    cin: int,
    cout: int,
    *,
    fp32_acc: bool = False,
) -> tuple[Any, int, int]:
    """Fused stride=2 1x1 projection of HEIGHT_SHARDED TILE h + add(r_sh) + ReLU."""
    import ttnn

    dev = h_sh.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
    kt, nt = cin // 32, cout // 32
    h_out = (h + 1) // 2
    w_out = (w + 1) // 2
    tot_out = h_out * w_out

    r_ss = r_sh.memory_config().shard_spec
    per_h_out = int(r_ss.shape[0])
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape([1, 1, tot_out, cout]),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=r_ss,
            buffer_type=ttnn.BufferType.L1,
        ),
        dev,
    )
    src_ss = h_sh.memory_config().shard_spec
    tr_per_c = int(src_ss.shape[0]) // 32
    src_cores = ttnn.corerange_to_cores(src_ss.grid, row_wise=True)
    noc_xys = []
    for c in src_cores:
        wc = dev.worker_core_from_logical_core(c)
        noc_xys.append((int(wc.x) << 16) | int(wc.y))

    rt_r, rt_w, rt_c = [], [], []
    for y in range(gy):
        leader_wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y))
        r0_wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(1, y))
        r1_wc = dev.worker_core_from_logical_core(ttnn.CoreCoord(gx - 1, y))
        m_start = (int(r0_wc.x) << 16) | int(r0_wc.y)
        m_end = (int(r1_wc.x) << 16) | int(r1_wc.y)
        s_xy = (int(leader_wc.x) << 16) | int(leader_wc.y)
        for x in range(gx):
            cid = y * gx + x
            p0 = min(cid * per_h_out, tot_out)
            p1 = min((cid + 1) * per_h_out, tot_out)
            n_blk = (p1 - p0 + 31) // 32
            c = ttnn.CoreCoord(x, y)
            is_s = 1 if x == 0 else 0
            rargs = [p0, n_blk, is_s, m_start, m_end, gx - 1, s_xy]
            rt_r.append((c, rargs))
            rt_w.append((c, rargs))
            rt_c.append((c, [n_blk]))

    m_blk = 1 if fp32_acc else 2
    w_tiles = kt * nt
    cbs = [
        ttnn.CBDescriptor(
            total_size=2 * kt * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
        )
        for i in (0, 4)
    ] + [
        ttnn.CBDescriptor(
            total_size=m_blk * kt * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=w_tiles * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.cb_descriptor_from_sharded_tensor(5, r_sh),
        ttnn.CBDescriptor(
            total_size=kt * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=kt * 2048,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=7, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.cb_descriptor_from_sharded_tensor(16, out),
    ]
    h_is_rm = 1 if h_sh.layout == ttnn.ROW_MAJOR_LAYOUT else 0
    w_acc = list(ttnn.TensorAccessorArgs(w_tt).get_compile_time_args())
    cargs = [h_sh.buffer_address(), w_tt.buffer_address(), w, h_out, w_out, tr_per_c] + noc_xys
    sems = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=all_cores, initial_value=0),
        ttnn.SemaphoreDescriptor(id=1, core_ranges=all_cores, initial_value=0),
    ]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_PROJ1X1_S2_R,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=w_acc + [kt, nt, 0, h_is_rm],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_PROJ1X1_S2_R,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=w_acc + [kt, nt, 1, h_is_rm],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    cc_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=fp32_acc,
        math_approx_mode=False,
    )
    kc = ttnn.KernelDescriptor(
        kernel_source=_K_PROJ1X1_S2_C,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[kt, nt, m_blk],
        runtime_args=rt_c,
        config=cc_cfg,
    )
    ttnn.generic_op([h_sh, r_sh, w_tt, out], ttnn.ProgramDescriptor(kernels=[kr, kw, kc], semaphores=sems, cbs=cbs))
    return out, h_out, w_out


def _crop_tile_to_rm_op(h3_i: Any, hh: int, hw: int, crop: int = 6, mem_cfg: Any = None) -> tuple[Any, int, int]:
    import ttnn

    dev = h3_i.device()
    ch, cw = hh - 2 * crop, hw - 2 * crop
    mc = ttnn.DRAM_MEMORY_CONFIG if mem_cfg is None else mem_cfg
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, ch, cw, 128]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    g = dev.compute_with_storage_grid_size()
    nx, ny = int(g.x), int(g.y)
    ncores = nx * ny
    total = ch * cw
    n_riscs = ncores * 2
    base_n = total // n_riscs
    rem_n = total % n_riscs
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cur = 0
    for cy in range(ny):
        for cx in range(nx):
            cid = cy * nx + cx
            nr = base_n + (1 if (2 * cid) < rem_n else 0)
            nw = base_n + (1 if (2 * cid + 1) < rem_n else 0)
            rt_r[cx][cy] = [cur, nr]
            cur += nr
            rt_w[cx][cy] = [cur, nw]
            cur += nw

    def _cb(idx: int, sz: int) -> Any:
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=sz)
        return ttnn.CBDescriptor(total_size=sz, core_ranges=grid, format_descriptors=[fmt])

    cbs = [
        _cb(0, 2048), _cb(1, 2048), _cb(2, 2048), _cb(3, 2048), _cb(4, 256),
        _cb(5, 2048), _cb(6, 2048), _cb(7, 2048), _cb(8, 2048), _cb(9, 256),
    ]
    acc = (
        list(ttnn.TensorAccessorArgs(h3_i).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    )
    cargs = [h3_i.buffer_address(), out.buffer_address(), hw, ch, cw, crop]
    kr = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_TILE_TO_RM,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [0, 1, 2, 3, 4],
        runtime_args=rt_r,
        common_runtime_args=cargs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    kw = ttnn.KernelDescriptor(
        kernel_source=_K_CROP_TILE_TO_RM,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc + [5, 6, 7, 8, 9],
        runtime_args=rt_w,
        common_runtime_args=cargs,
        config=ttnn.WriterConfigDescriptor(),
    )
    ttnn.generic_op([h3_i, out], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return out, ch, cw


class TTNNTopazPicker:
    """Blackhole ttnn execution engine for Topaz ResNet8.

    Uses 2x2 space-to-depth on stride-2 conv0, algebraically exact same-padded
    residual blocks (eliminating per-block border crops), L1-resident conv4,
    and hierarchical 2x2->2x2 polyphase decomposition for dense scoring (4x
    fewer conv0/res1/res2 FLOPs and H2D bytes than naive 4x4 polyphase).
    """

    # Maximum B*Hs*Ws spatial footprint for HEIGHT_SHARDED L1-full conv path on Blackhole
    _L1_FULL_MAX_PIXELS = 165_000
    # Maximum B*H*W spatial footprint entering conv4 (128->256, 5x5) for L1-full single-block kernel
    _CONV4_L1_MAX_PIXELS = 32_000

    def __init__(
        self,
        device: Any,
        model_name: str = "resnet8_u64",
        weights_path: str | Path | None = None,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> None:
        import ttnn

        self.device = device
        self.model_name = model_name
        self._trace_enabled: bool = True
        self._multi_cq: bool = has_multi_cq(device)
        self._traces: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._traces_2cq: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self.compute_config = make_compute_config(device, math_fidelity="HiFi2", fp32_dest_acc_en=False)
        self._conv4_compute_config = make_compute_config(device, math_fidelity="LoFi", fp32_dest_acc_en=False)
        self._conv4_dense_compute_config = make_compute_config(device, math_fidelity="LoFi", fp32_dest_acc_en=False)
        self._dram_compute_config = make_compute_config(device, math_fidelity="HiFi4", fp32_dest_acc_en=True)
        if state_dict is not None:
            sd = state_dict
            self.units = int(sd["features.features.0.conv.weight"].shape[0])
        else:
            sd, self.units = load_topaz_state_dict(model_name, weights_path)
        self._sd = sd

        # L1-full HEIGHT_SHARDED ops with exact same-padded residual blocks (zero intermediate crops)
        w0_folded = fold_stride2_conv_weights_2x2(sd["features.features.0.conv.weight"])
        w0_folded_8ch = torch.zeros(
            (w0_folded.shape[0], 8, w0_folded.shape[2], w0_folded.shape[3]), dtype=w0_folded.dtype
        )
        w0_folded_8ch[:, :4] = w0_folded
        kw_l1 = dict(l1_full=True, shard_layout="height", act_block_h_override=128)
        kw_l1_bfp8 = dict(
            l1_full=True, shard_layout="height", act_block_h_override=128,
            weights_dtype="bfloat8_b", enable_weights_double_buffer=True, enable_act_double_buffer=True,
        )
        kw_l1_auto_bfp8 = dict(
            l1_full=True, shard_layout="height", act_block_h_override=0,
            weights_dtype="bfloat8_b", enable_weights_double_buffer=True,
        )
        kw_l1_64_bfp8 = dict(
            l1_full=True, shard_layout="height", act_block_h_override=64,
            weights_dtype="bfloat8_b", enable_weights_double_buffer=True, enable_act_double_buffer=True,
        )
        kw_l1_224_bfp8 = dict(
            l1_full=True, shard_layout="height", act_block_h_override=224,
            weights_dtype="bfloat8_b", enable_weights_double_buffer=True, enable_act_double_buffer=True,
        )
        self._l1_ops = {
            "conv0_s2d": TTNNConv2dOp.from_torch(
                w0_folded, sd["features.features.0.conv.bias"], stride=1, padding=0, activation="relu",
                l1_full=True, shard_layout="height", act_block_h_override=0, reallocate_halo_output=False,
            ),
            "conv0_s2d_sh8": TTNNConv2dOp.from_torch(
                w0_folded_8ch, sd["features.features.0.conv.bias"], stride=1, padding=0, activation="relu",
                weights_dtype="bfloat16", l1_full=True, shard_layout="height",
                reshard_if_not_optimal=False, reallocate_halo_output=False,
                deallocate_activation=False, act_block_h_override=128,
                enable_weights_double_buffer=True, enable_act_double_buffer=True,
            ),
            "res1_conv0": TTNNConv2dOp.from_torch(
                sd["features.features.1.conv0.weight"], sd["features.features.1.conv0.bias"],
                stride=1, padding=1, dilation=1, activation="relu", deallocate_activation=False, **kw_l1_bfp8
            ),
            "res1_conv0_rm": TTNNConv2dOp.from_torch(
                sd["features.features.1.conv0.weight"], sd["features.features.1.conv0.bias"],
                stride=1, padding=1, dilation=1, activation="relu", output_layout="row_major",
                deallocate_activation=False, **{**kw_l1_bfp8, "weights_dtype": "bfloat16"}
            ),
            "res1_conv1": TTNNConv2dOp.from_torch(
                sd["features.features.1.conv1.weight"], sd["features.features.1.conv1.bias"],
                stride=1, padding=2, dilation=2, activation=None, deallocate_activation=True, **kw_l1_bfp8
            ),
            "res2_conv0": TTNNConv2dOp.from_torch(
                sd["features.features.2.conv0.weight"], sd["features.features.2.conv0.bias"],
                stride=1, padding=1, dilation=1, activation="relu", deallocate_activation=False,
                **{**kw_l1_bfp8, "weights_dtype": "bfloat16"}
            ),
            "res2_conv0_rm": TTNNConv2dOp.from_torch(
                sd["features.features.2.conv0.weight"], sd["features.features.2.conv0.bias"],
                stride=1, padding=1, dilation=1, activation="relu", output_layout="row_major",
                deallocate_activation=False, **kw_l1_bfp8
            ),
            "res2_conv1": TTNNConv2dOp.from_torch(
                sd["features.features.2.conv1.weight"], sd["features.features.2.conv1.bias"],
                stride=2, padding=2, dilation=2, activation=None, deallocate_activation=True, **kw_l1_bfp8
            ),
            "res2_conv1_s1": TTNNConv2dOp.from_torch(
                sd["features.features.2.conv1.weight"], sd["features.features.2.conv1.bias"],
                stride=1, padding=2, dilation=2, activation=None, deallocate_activation=True, **kw_l1_224_bfp8
            ),
            "res2_proj": TTNNConv2dOp.from_torch(
                sd["features.features.2.proj.weight"], None,
                stride=2, padding=0, dilation=1, activation=None, deallocate_activation=True, **kw_l1_bfp8
            ),
            "res2_proj_s1": TTNNConv2dOp.from_torch(
                sd["features.features.2.proj.weight"], None,
                stride=1, padding=0, dilation=1, activation=None, deallocate_activation=True, **kw_l1_224_bfp8
            ),
            "res3_conv0": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv0.weight"], sd["features.features.3.conv0.bias"],
                stride=1, padding=1, dilation=1, activation="relu", deallocate_activation=False, **kw_l1_64_bfp8
            ),
            "res3_conv0_rm": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv0.weight"], sd["features.features.3.conv0.bias"],
                stride=1, padding=1, dilation=1, activation="relu", output_layout="row_major",
                deallocate_activation=False, **{**kw_l1_64_bfp8, "weights_dtype": "bfloat16"}
            ),
            "res3_conv1": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv1.weight"], sd["features.features.3.conv1.bias"],
                stride=1, padding=2, dilation=2, activation=None, deallocate_activation=True, **kw_l1_auto_bfp8
            ),
            "res3_conv1_b4": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv1.weight"], sd["features.features.3.conv1.bias"],
                stride=1, padding=2, dilation=2, activation=None, deallocate_activation=True,
                l1_full=True, shard_layout="height", act_block_h_override=64, reallocate_halo_output=True, weights_dtype="bfloat8_b",
                enable_weights_double_buffer=True, enable_act_double_buffer=True,
            ),
            "res3_conv0_d2": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv0.weight"], sd["features.features.3.conv0.bias"],
                stride=1, padding=2, dilation=2, activation="relu", output_layout="row_major",
                deallocate_activation=False, **kw_l1_64_bfp8
            ),
            "res3_conv1_d4": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv1.weight"], sd["features.features.3.conv1.bias"],
                stride=1, padding=4, dilation=4, activation=None, deallocate_activation=True, **kw_l1_64_bfp8
            ),
            "res3_conv0_b4_p0": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv0.weight"], sd["features.features.3.conv0.bias"],
                stride=1, padding=0, dilation=1, activation="relu", deallocate_activation=True,
                l1_full=True, shard_layout="height", act_block_h_override=64, reallocate_halo_output=True, weights_dtype="bfloat8_b",
                enable_weights_double_buffer=True, enable_act_double_buffer=True,
            ),
            "res3_conv1_b4_p0": TTNNConv2dOp.from_torch(
                sd["features.features.3.conv1.weight"], sd["features.features.3.conv1.bias"],
                stride=1, padding=0, dilation=2, activation=None, deallocate_activation=True,
                l1_full=True, shard_layout="height", act_block_h_override=64, reallocate_halo_output=True, weights_dtype="bfloat8_b",
                enable_weights_double_buffer=True, enable_act_double_buffer=True,
            ),
            "conv4_b4_l1": TTNNConv2dOp.from_torch(
                sd["features.features.4.conv.weight"], sd["features.features.4.conv.bias"],
                stride=1, padding=0, dilation=1, activation="relu", deallocate_activation=False,
                output_layout="tile", l1_full=True, shard_layout="height", act_block_h_override=32,
                reallocate_halo_output=False, weights_dtype="bfloat8_b",
                enable_weights_double_buffer=True, enable_act_double_buffer=True,
            ),
            "conv4_l1": TTNNConv2dOp.from_torch(
                sd["features.features.4.conv.weight"], sd["features.features.4.conv.bias"],
                stride=1, padding=0, dilation=1, activation="relu", deallocate_activation=True,
                l1_full=True, weights_dtype="bfloat8_b",
            ),
            "conv4_dram": TTNNConv2dOp.from_torch(
                sd["features.features.4.conv.weight"], sd["features.features.4.conv.bias"],
                stride=1, padding=0, dilation=1, activation="relu", deallocate_activation=True,
                weights_dtype="bfloat8_b",
            ),
            "classifier": TTNNConv2dOp.from_torch(
                sd["classifier.weight"], sd["classifier.bias"],
                stride=1, padding=0, dilation=1, activation=None, output_layout="tile",
                deallocate_activation=True, reshard_if_not_optimal=True, **kw_l1
            ),
        }
        # Pre-upload res2_proj 1x1 weight as (u, 2*u) TILE tensor for stride-1 hierarchical dense matmul
        w_proj_t = sd["features.features.2.proj.weight"].detach().float().squeeze(-1).squeeze(-1).T.contiguous()
        self._w_proj_dev = ttnn.from_torch(w_proj_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        self._c3_res1_c1 = _prep_conv3x3_wb(sd["features.features.1.conv1.weight"], sd["features.features.1.conv1.bias"], device) if self.units == 64 else None
        self._c3_res2_c1 = _prep_conv3x3_wb(sd["features.features.2.conv1.weight"], sd["features.features.2.conv1.bias"], device) if self.units == 64 else None
        self._c3_res3_c1 = _prep_conv3x3_wb(sd["features.features.3.conv1.weight"], sd["features.features.3.conv1.bias"], device) if self.units == 64 else None
        w_cls_2d = torch.zeros((4 * self.units, 32), dtype=torch.float32)
        w_cls_2d[:, 0] = sd["classifier.weight"].detach().float().reshape(-1)
        self._w_cls_dev = ttnn.from_torch(
            w_cls_2d, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        b_cls_val = float(sd["classifier.bias"].detach().float().reshape(-1)[0].item())
        b_cls_2d = torch.full((32, 32), b_cls_val, dtype=torch.float32)
        self._b_cls_dev = ttnn.from_torch(
            b_cls_2d, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

        # Lazily constructed DRAM-sliced fallback for oversized untiled inputs
        self._dram_ops: dict[str, TTNNConv2dOp] | None = None

    def _get_dram_ops(self) -> dict[str, TTNNConv2dOp]:
        if self._dram_ops is None:
            sd = self._sd
            w0_folded = fold_stride2_conv_weights_2x2(sd["features.features.0.conv.weight"])
            self._dram_ops = {
                "conv0_s2d": TTNNConv2dOp.from_torch(w0_folded, sd["features.features.0.conv.bias"], stride=1, padding=0, activation="relu"),
                "res1_conv0": TTNNConv2dOp.from_torch(sd["features.features.1.conv0.weight"], sd["features.features.1.conv0.bias"], stride=1, padding=0, dilation=1, activation="relu"),
                "res1_conv1": TTNNConv2dOp.from_torch(sd["features.features.1.conv1.weight"], sd["features.features.1.conv1.bias"], stride=1, padding=0, dilation=2, activation=None),
                "res2_conv0": TTNNConv2dOp.from_torch(sd["features.features.2.conv0.weight"], sd["features.features.2.conv0.bias"], stride=1, padding=0, dilation=1, activation="relu"),
                "res2_conv1": TTNNConv2dOp.from_torch(sd["features.features.2.conv1.weight"], sd["features.features.2.conv1.bias"], stride=2, padding=0, dilation=2, activation=None),
                "res2_proj": TTNNConv2dOp.from_torch(sd["features.features.2.proj.weight"], None, stride=2, padding=0, dilation=1, activation=None),
                "res3_conv0": TTNNConv2dOp.from_torch(sd["features.features.3.conv0.weight"], sd["features.features.3.conv0.bias"], stride=1, padding=0, dilation=1, activation="relu"),
                "res3_conv1": TTNNConv2dOp.from_torch(sd["features.features.3.conv1.weight"], sd["features.features.3.conv1.bias"], stride=1, padding=0, dilation=2, activation=None),
                "conv4": TTNNConv2dOp.from_torch(sd["features.features.4.conv.weight"], sd["features.features.4.conv.bias"], stride=1, padding=0, dilation=1, activation="relu"),
                "classifier": TTNNConv2dOp.from_torch(sd["classifier.weight"], sd["classifier.bias"], stride=1, padding=0, dilation=1, activation=None),
            }
        return self._dram_ops

    @staticmethod
    def _crop_border_nhwc(
        x: Any,
        b: int,
        h: int,
        w: int,
        c: int,
        edge: int,
        *,
        to_tile: bool = False,
        mem_cfg: Any = None,
    ) -> tuple[Any, int, int]:
        import ttnn

        mc = ttnn.DRAM_MEMORY_CONFIG if mem_cfg is None else mem_cfg
        rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
        rm = ttnn.reshape(rm, (b, h, w, c))
        cropped = ttnn.slice(rm, [0, edge, edge, 0], [b, h - edge, w - edge, c], memory_config=mc)
        ttnn.deallocate(rm)
        ch = h - 2 * edge
        cw = w - 2 * edge
        if to_tile:
            out = ttnn.to_layout(
                ttnn.reshape(cropped, (1, 1, b * ch * cw, c)),
                ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ttnn.deallocate(cropped)
            return out, ch, cw
        return cropped, ch, cw

    def release_traces(self) -> None:
        import ttnn

        for entry in self._traces.values():
            tid = entry[0]
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
            for item in entry[1:]:
                if hasattr(item, "buffer_address"):
                    try:
                        ttnn.deallocate(item)
                    except Exception:
                        pass
        self._traces.clear()
        for entry in self._traces_2cq.values():
            tids, in_devs, x_dev, out_devs = entry[0], entry[1], entry[2], entry[3]
            for tid in tids:
                try:
                    ttnn.release_trace(self.device, tid)
                except Exception:
                    pass
            for item in (*in_devs, x_dev, *out_devs):
                if hasattr(item, "buffer_address"):
                    try:
                        ttnn.deallocate(item)
                    except Exception:
                        pass
        self._traces_2cq.clear()

    def _run_strided_graph_l1(self, x: Any, b: int, hs: int, ws: int, *, cls_out_buf: Any = None, cls_tile_off: int = 0) -> tuple[Any, int, int]:
        import ttnn

        ops = self._l1_ops
        u = self.units
        cc = self.compute_config
        relu_act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]

        fast_vert = (b == 1 and int(x.shape[-1]) == 8 and (hs * ws) > 65_000 and ws <= 280 and 2 * u == 128)
        if fast_vert:
            grid = self.device.compute_with_storage_grid_size()
            ncores = int(grid.x * grid.y)

            def _best_abh(n_px: int, max_tiles: int) -> int:
                nt = ((n_px + ncores - 1) // ncores + 31) // 32
                for d in range(min(nt, max_tiles), 0, -1):
                    if nt % d == 0:
                        return d * 32
                return 32

            oh0, ow0 = hs - 3, ws - 3
            oh2, ow2 = (oh0 + 1) // 2, (ow0 + 1) // 2
            abh_full = _best_abh(oh0 * ow0, 18)
            abh_half = _best_abh(oh2 * ow2, 12)
            for k in ("conv0_s2d_sh8", "res1_conv0", "res1_conv0_rm", "res1_conv1", "res2_conv0"):
                ops[k].act_block_h_override = abh_full
                ops[k].enable_act_double_buffer = (k != "res1_conv0_rm")
                ops[k].force_split_reader = (k == "res1_conv0_rm")
            for k in ("res2_conv1", "res2_proj"):
                ops[k].act_block_h_override = abh_half
                ops[k].enable_act_double_buffer = True
                ops[k].enable_weights_double_buffer = (k == "res2_conv1")
                ops[k].force_split_reader = (k == "res2_conv1")
            for k in ("res3_conv0", "res3_conv0_rm", "res3_conv1"):
                ops[k].act_block_h_override = abh_half
                ops[k].enable_act_double_buffer = False
                ops[k].force_split_reader = (k == "res3_conv0_rm")
            ops["conv4_l1"].shard_layout = "height"
            ops["conv4_l1"].act_block_h_override = 0
            ops["conv4_l1"].reshard_if_not_optimal = False
            ops["conv4_l1"].enable_act_double_buffer = False
        else:
            for k in ("conv0_s2d_sh8", "res1_conv0", "res1_conv1", "res2_conv0", "res2_conv1", "res2_proj"):
                ops[k].act_block_h_override = 128
                ops[k].enable_act_double_buffer = True
            ops["res3_conv0"].act_block_h_override = 64
            ops["res3_conv0"].enable_act_double_buffer = True
            ops["res3_conv1"].act_block_h_override = 0
            ops["res3_conv1"].enable_act_double_buffer = True
            ops["conv4_l1"].shard_layout = None
            ops["conv4_l1"].act_block_h_override = 0
            ops["conv4_l1"].reshard_if_not_optimal = True
            ops["conv4_l1"].enable_act_double_buffer = False

        # conv0 via space-to-depth (HEIGHT_SHARDED L1; 8-ch input skips reshape + I2S)
        c0_op = ops["conv0_s2d_sh8"] if int(x.shape[-1]) == 8 else ops["conv0_s2d"]
        h, hh, hw = c0_op(x, self.device, cc, b, hs, ws)

        # res1 (same-padded, fused custom row-multicast conv3x3 + skip add + ReLU when u==64)
        if fast_vert and self._c3_res1_c1 is not None and h.is_sharded():
            r, rh, rw = ops["res1_conv0_rm"](h, self.device, cc, b, hh, hw)
            h_next = _conv3x3_sharded_op(
                r, self._c3_res1_c1[0], self._c3_res1_c1[1], rh, rw, u, u, 2, 1,
                res=h, fused_relu=True, out_tile=False, lofi=False, fp32_acc=True,
            )
            ttnn.deallocate(r)
            ttnn.deallocate(h)
            h = h_next
        else:
            r, rh, rw = ops["res1_conv0"](h, self.device, cc, b, hh, hw)
            r, rh, rw = ops["res1_conv1"](r, self.device, cc, b, rh, rw)
            h = ttnn.add(r, h, activations=relu_act, memory_config=r.memory_config())
            ttnn.deallocate(r)

        # res2 (same-padded stride=2 + 1x1 stride=2 proj directly on L1 TILE, in-L1 skip add)
        cc_lo = self._conv4_dense_compute_config
        r, rh, rw = ops["res2_conv0"](h, self.device, cc, b, hh, hw)
        r, rh, rw = ops["res2_conv1"](r, self.device, cc_lo, b, rh, rw)
        if fast_vert and u == 64 and h.is_sharded() and r.is_sharded() and r.layout == ttnn.TILE_LAYOUT:
            h_next, _, _ = _proj1x1_s2_add_relu_op(h, r, self._w_proj_dev, hh, hw, u, 2 * u, fp32_acc=True)
            ttnn.deallocate(r)
            ttnn.deallocate(h)
            h = h_next
        else:
            p, _, _ = ops["res2_proj"](h, self.device, cc, b, hh, hw)
            if p.is_sharded() and r.is_sharded() and p.memory_config() != r.memory_config():
                p2 = ttnn.reshard(p, r.memory_config())
                ttnn.deallocate(p)
                p = p2
            try:
                h = ttnn.add(r, p, activations=relu_act, memory_config=r.memory_config())
                ttnn.deallocate(r)
                ttnn.deallocate(p)
            except RuntimeError:
                r_dram = ttnn.sharded_to_interleaved(r, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(r)
                p_dram = ttnn.sharded_to_interleaved(p, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(p)
                h = ttnn.add(r_dram, p_dram, activations=relu_act)
                ttnn.deallocate(r_dram)
                ttnn.deallocate(p_dram)
        hh, hw = rh, rw

        # res3 (same-padded; fused custom conv3x3 + skip add + ReLU + crop(6) RM directly into conv4_l1)
        use_fused_res3_c1 = (
            fast_vert
            and self._c3_res3_c1 is not None
            and h.is_sharded()
            and ((hh - 12) * (hw - 12)) <= self._CONV4_L1_MAX_PIXELS
        )
        if use_fused_res3_c1:
            r, rh, rw = ops["res3_conv0_rm"](h, self.device, cc, b, hh, hw)
            h_l1 = _conv3x3_sharded_op(
                r, self._c3_res3_c1[0], self._c3_res3_c1[1], rh, rw, 2 * u, 2 * u, 2, 1,
                res=h, fused_relu=True, out_tile=False, lofi=False, crop=0, fp32_acc=True,
            )
            ttnn.deallocate(r)
            ttnn.deallocate(h)
            h_crop, hh, hw = _crop_sharded_to_sharded_op(h_l1, hh, hw, crop=6)
            ttnn.deallocate(h_l1)
            ops["conv4_l1"].shard_layout = "height"
            ops["conv4_l1"].reshard_if_not_optimal = False
            h, hh, hw = ops["conv4_l1"](h_crop, self.device, self._conv4_compute_config, b, hh, hw)
        else:
            # res3 (same-padded, in-L1 skip add when sharded)
            r, rh, rw = ops["res3_conv0"](h, self.device, cc, b, hh, hw)
            r, rh, rw = ops["res3_conv1"](r, self.device, cc, b, rh, rw)
            use_l1_crop = (b * hh * hw) <= 60_000
            crop_mc = ttnn.L1_MEMORY_CONFIG if use_l1_crop else ttnn.DRAM_MEMORY_CONFIG
            use_fused_crop = (
                b == 1
                and 2 * u == 128
                and h.is_sharded()
                and r.is_sharded()
                and r.memory_config() == h.memory_config()
                and ((hh - 12) * (hw - 12)) <= self._CONV4_L1_MAX_PIXELS
            )
            if use_fused_crop:
                h_l1 = ttnn.add(r, h, activations=relu_act, memory_config=r.memory_config())
                ttnn.deallocate(r)
                ttnn.deallocate(h)
                h_crop, hh, hw = _crop_sharded_to_sharded_op(h_l1, hh, hw, crop=6)
                ttnn.deallocate(h_l1)
                ops["conv4_l1"].shard_layout = "height"
                ops["conv4_l1"].reshard_if_not_optimal = False
                h, hh, hw = ops["conv4_l1"](h_crop, self.device, self._conv4_compute_config, b, hh, hw)
            else:
                if h.is_sharded() and r.memory_config() == h.memory_config():
                    h_l1 = ttnn.add(r, h, activations=relu_act, memory_config=r.memory_config())
                    ttnn.deallocate(r)
                    ttnn.deallocate(h)
                    h = ttnn.sharded_to_interleaved(h_l1, crop_mc)
                    ttnn.deallocate(h_l1)
                else:
                    if h.is_sharded():
                        h_d = ttnn.sharded_to_interleaved(h, ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.deallocate(h)
                        h = h_d
                    r_dram = ttnn.sharded_to_interleaved(r, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(r)
                    h_next = ttnn.add(r_dram, h, activations=relu_act)
                    ttnn.deallocate(r_dram)
                    ttnn.deallocate(h)
                    h = h_next

                # Single exact 6-px border crop right before conv4 so conv4 runs on the valid interior
                h_crop, hh, hw = self._crop_border_nhwc(h, b, hh, hw, 2 * u, 6, to_tile=False, mem_cfg=crop_mc)
                ttnn.deallocate(h)
                if (b * hh * hw) <= self._CONV4_L1_MAX_PIXELS:
                    h, hh, hw = ops["conv4_l1"](h_crop, self.device, self._conv4_compute_config, b, hh, hw)
                else:
                    h, hh, hw = ops["conv4_dram"](h_crop, self.device, self._conv4_compute_config, b, hh, hw)
        if (
            cls_out_buf is not None
            and h.is_sharded()
            and h.layout == ttnn.TILE_LAYOUT
            and h.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        ):
            n_tiles = (b * hh * hw + 31) // 32
            _cls1x1_extract_op(h, self._w_cls_dev, self._b_cls_dev, cls_out_buf, cls_tile_off, n_tiles)
            ttnn.deallocate(h)
            return cls_out_buf, hh, hw
        y, yh, yw = ops["classifier"](h, self.device, cc, b, hh, hw)
        if cls_out_buf is not None and y.is_sharded():
            n_tiles = (b * yh * yw + 31) // 32
            _cls_extract_op(y, cls_out_buf, cls_tile_off, n_tiles)
            ttnn.deallocate(y)
            return cls_out_buf, yh, yw
        y_l1 = ttnn.sharded_to_interleaved(y, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(y)
        y_t = ttnn.transpose(y_l1, -2, -1)
        ttnn.deallocate(y_l1)
        y_rm = ttnn.to_layout(y_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(y_t)
        return y_rm, yh, yw

    def _run_dense_hier_graph_l1(
        self, x: Any, hs: int, ws: int, h4: int, w4: int, *, return_tile_outs: bool = False,
        cls_out_buf: Any = None, cls_tile_base: int = 0,
    ) -> tuple[Any, int, int]:
        """Hierarchical 2x2->2x2 polyphase ResNet8 graph for one outer phase (b=1 -> 4 sub-phases).

        Runs conv0 + res1 + res2 (stride=1) ONCE per 2x2 outer phase, then splits
        the valid h2 feature map on-device into 4 sub-phases batched as two B=2
        chunks through res3 + L1-full conv4 + classifier.
        """
        import ttnn

        ops = self._l1_ops
        u = self.units
        c2 = 2 * u
        cc = self.compute_config
        cc4 = self._conv4_dense_compute_config
        relu_act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]

        for k in ("conv0_s2d_sh8", "res1_conv0", "res1_conv0_rm", "res1_conv1", "res2_conv0", "res2_conv0_rm"):
            ops[k].act_block_h_override = 224
            ops[k].enable_act_double_buffer = False
        for k in ("res2_conv1_s1", "res2_proj_s1"):
            ops[k].act_block_h_override = 224
            ops[k].enable_act_double_buffer = True
        ops["res3_conv0_d2"].act_block_h_override = 96
        ops["res3_conv0_d2"].enable_act_double_buffer = False
        ops["res3_conv0_d2"].enable_weights_double_buffer = False
        ops["res3_conv1_d4"].act_block_h_override = 64
        ops["res3_conv1_d4"].enable_act_double_buffer = True
        ops["conv4_l1"].shard_layout = "height"
        ops["conv4_l1"].act_block_h_override = 0
        ops["conv4_l1"].reshard_if_not_optimal = True
        ops["conv4_l1"].enable_act_double_buffer = False

        # Stage 1 (b=1 outer phase): conv0 + in-L1 res1 + in-L1 res2 (stride=1)
        c0_op = ops["conv0_s2d_sh8"] if int(x.shape[-1]) == 8 else ops["conv0_s2d"]
        h, hh, hw = c0_op(x, self.device, cc, 1, hs, ws)
        use_c3 = (u == 64 and self._c3_res1_c1 is not None and h.is_sharded())
        if use_c3:
            r, rh, rw = ops["res1_conv0_rm"](h, self.device, cc, 1, hh, hw)
            h_next = _conv3x3_sharded_op(
                r, self._c3_res1_c1[0], self._c3_res1_c1[1], rh, rw, u, u, 2, 1,
                res=h, fused_relu=True, out_tile=True, lofi=False,
            )
            ttnn.deallocate(r)
            ttnn.deallocate(h)
            h = h_next
        else:
            r, rh, rw = ops["res1_conv0"](h, self.device, cc, 1, hh, hw)
            r, rh, rw = ops["res1_conv1"](r, self.device, cc, 1, rh, rw)
            h = ttnn.add(r, h, activations=relu_act, memory_config=r.memory_config())
            ttnn.deallocate(r)

        l1_h2 = (hh * hw) <= 85_000
        sh, sw = hh // 2, hw // 2
        fast_d2d4 = (
            l1_h2
            and c2 == 128
            and (hh % 2 == 0)
            and (hw % 2 == 0)
            and sh > 16
            and sw > 16
            and (2 * (sh - 12) * (sw - 12)) <= self._CONV4_L1_MAX_PIXELS
        )
        if fast_d2d4 and use_c3 and self._c3_res2_c1 is not None:
            r, rh, rw = ops["res2_conv0_rm"](h, self.device, cc4, 1, hh, hw)
            g = self.device.compute_with_storage_grid_size()
            all_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))})
            per_h = ((hh * hw + int(g.x) * int(g.y) - 1) // (int(g.x) * int(g.y)) + 31) // 32 * 32
            p_mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(all_cores, (per_h, c2), ttnn.ShardOrientation.ROW_MAJOR),
            )
            p = ttnn.matmul(h, self._w_proj_dev, memory_config=p_mc, compute_kernel_config=cc)
            ttnn.deallocate(h)
            if p.is_sharded() and p.memory_config() != p_mc:
                p2 = ttnn.reshard(p, p_mc)
                ttnn.deallocate(p)
                p = p2
            h2_in = _conv3x3_sharded_op(
                r, self._c3_res2_c1[0], self._c3_res2_c1[1], rh, rw, u, c2, 2, 1,
                res=p, fused_relu=True, out_tile=True, lofi=True,
            )
            ttnn.deallocate(r)
            ttnn.deallocate(p)
        else:
            r, rh, rw = ops["res2_conv0"](h, self.device, cc4, 1, hh, hw)
            r, rh, rw = ops["res2_conv1_s1"](r, self.device, cc4, 1, rh, rw)
            p = ttnn.matmul(h, self._w_proj_dev, memory_config=r.memory_config(), compute_kernel_config=cc)
            ttnn.deallocate(h)
        if fast_d2d4:
            if not (use_c3 and self._c3_res2_c1 is not None):
                if p.is_sharded() and r.is_sharded() and p.memory_config() != r.memory_config():
                    p2 = ttnn.reshard(p, r.memory_config())
                    ttnn.deallocate(p)
                    p = p2
                try:
                    h2_in = ttnn.add(r, p, activations=relu_act, memory_config=r.memory_config())
                    ttnn.deallocate(r)
                    ttnn.deallocate(p)
                except RuntimeError:
                    r_i = ttnn.sharded_to_interleaved(r, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(r)
                    p_i = ttnn.sharded_to_interleaved(p, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(p)
                    h2_in = ttnn.add(r_i, p_i, activations=relu_act, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(r_i)
                    ttnn.deallocate(p_i)
            use_b4_all_l1 = (
                False and h2_in.is_sharded()
                and (4 * (sh - 6) * (sw - 6)) <= 70_000
                and cls_out_buf is not None
            )
            if use_b4_all_l1:
                x_b4, res_b4, ch0, cw0, ch, cw = _crop_split_2x2_b4_l1_op(h2_in, hh, hw, crop_x=6, crop_res=12)
                ttnn.deallocate(h2_in)
                r3, r3h, r3w = ops["res3_conv0_b4_p0"](x_b4, self.device, cc4, 4, ch0, cw0)
                r3, r3h, r3w = ops["res3_conv1_b4_p0"](r3, self.device, cc4, 4, r3h, r3w)
                if r3.memory_config() != res_b4.memory_config():
                    res_b4_r = ttnn.reshard(res_b4, r3.memory_config())
                    ttnn.deallocate(res_b4)
                    res_b4 = res_b4_r
                h3_b4 = ttnn.add(r3, res_b4, activations=relu_act, memory_config=r3.memory_config())
                ttnn.deallocate(r3)
                ttnn.deallocate(res_b4)
                c0, c1 = _split_b4_to_2xb2_op(h3_b4, ch, cw)
                ttnn.deallocate(h3_b4)
                yh = yw = 0
                for ci, h3_chunk in enumerate((c0, c1)):
                    ops["conv4_l1"].reshard_if_not_optimal = (ci != 0)
                    h4_t, h4h, h4w = ops["conv4_l1"](h3_chunk, self.device, cc4, 2, ch, cw)
                    if (
                        h4_t.is_sharded()
                        and h4_t.layout == ttnn.TILE_LAYOUT
                        and h4_t.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
                    ):
                        yh, yw = h4h, h4w
                        n_tiles = (2 * yh * yw + 31) // 32
                        _cls1x1_extract_op(h4_t, self._w_cls_dev, self._b_cls_dev, cls_out_buf, cls_tile_base + ci * n_tiles, n_tiles)
                        ttnn.deallocate(h4_t)
                    else:
                        y, yh, yw = ops["classifier"](h4_t, self.device, cc, 2, h4h, h4w)
                        n_tiles = (2 * yh * yw + 31) // 32
                        _cls_extract_op(y, cls_out_buf, cls_tile_base + ci * n_tiles, n_tiles)
                        ttnn.deallocate(y)
                return cls_out_buf, yh, yw
            h2_in = ttnn.move(h2_in) if h2_in.is_sharded() else h2_in
            r3, r3h, r3w = ops["res3_conv0_d2"](h2_in, self.device, cc4, 1, hh, hw)
            if self._c3_res3_c1 is not None and r3.is_sharded() and h2_in.is_sharded():
                h3_sh = _conv3x3_sharded_op(
                    r3, self._c3_res3_c1[0], self._c3_res3_c1[1], r3h, r3w, 2 * u, 2 * u, 4, 1,
                    res=h2_in, fused_relu=True, out_tile=False, lofi=False, fp32_acc=True,
                )
                ttnn.deallocate(r3)
                ttnn.deallocate(h2_in)
                c0, c1, ch, cw, c1_is_4kb = _crop_split_2x2_sharded_op(h3_sh, hh, hw, crop=12)
                ttnn.deallocate(h3_sh)
                both_sharded = True
            else:
                r3 = ttnn.move(r3)
                r3, r3h, r3w = ops["res3_conv1_d4"](r3, self.device, cc4, 1, r3h, r3w)
                if r3.is_sharded() and h2_in.is_sharded() and r3.memory_config() == h2_in.memory_config():
                    h3_sh = ttnn.add(r3, h2_in, activations=relu_act, memory_config=r3.memory_config())
                    ttnn.deallocate(r3)
                    ttnn.deallocate(h2_in)
                    c0, c1, ch, cw, c1_is_4kb = _crop_split_2x2_sharded_op(h3_sh, hh, hw, crop=12)
                    ttnn.deallocate(h3_sh)
                    both_sharded = True
                else:
                    h3_i = ttnn.add(r3, h2_in, activations=relu_act, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(r3)
                    ttnn.deallocate(h2_in)
                    c0, c1, ch, cw = _crop_split_2x2_op(h3_i, hh, hw, crop=12)
                    ttnn.deallocate(h3_i)
                    both_sharded = False
                    c1_is_4kb = False
            outs = []
            yh = yw = 0
            ep_mc = ttnn.DRAM_MEMORY_CONFIG if return_tile_outs else ttnn.L1_MEMORY_CONFIG
            for ci, h3_chunk in enumerate((c0, c1)):
                if ci == 1 and c1_is_4kb:
                    c1_sh = _dram_4kb_to_sharded_op(h3_chunk, 2 * ch * cw)
                    ttnn.deallocate(h3_chunk)
                    h3_chunk = c1_sh
                    ops["conv4_l1"].reshard_if_not_optimal = False
                else:
                    ops["conv4_l1"].reshard_if_not_optimal = not (ci == 0 and both_sharded)
                h4_t, h4h, h4w = ops["conv4_l1"](h3_chunk, self.device, cc4, 2, ch, cw)
                if (
                    cls_out_buf is not None
                    and h4_t.is_sharded()
                    and h4_t.layout == ttnn.TILE_LAYOUT
                    and h4_t.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
                ):
                    yh, yw = h4h, h4w
                    n_tiles = (2 * yh * yw + 31) // 32
                    _cls1x1_extract_op(h4_t, self._w_cls_dev, self._b_cls_dev, cls_out_buf, cls_tile_base + ci * n_tiles, n_tiles)
                    ttnn.deallocate(h4_t)
                else:
                    y, yh, yw = ops["classifier"](h4_t, self.device, cc, 2, h4h, h4w)
                    if cls_out_buf is not None and y.is_sharded():
                        n_tiles = (2 * yh * yw + 31) // 32
                        _cls_extract_op(y, cls_out_buf, cls_tile_base + ci * n_tiles, n_tiles)
                        ttnn.deallocate(y)
                    else:
                        y_ep = ttnn.sharded_to_interleaved(y, ep_mc)
                        ttnn.deallocate(y)
                        outs.append(y_ep)
            if cls_out_buf is not None:
                return cls_out_buf, yh, yw
            if return_tile_outs:
                return outs, yh, yw
            cat = ttnn.concat(outs, dim=2, memory_config=ttnn.L1_MEMORY_CONFIG)
            for o in outs:
                ttnn.deallocate(o)
            cat_t = ttnn.transpose(cat, -2, -1, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(cat)
            cat_rm = ttnn.to_layout(cat_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(cat_t)
            return cat_rm, yh, yw

        h2_mc = ttnn.L1_MEMORY_CONFIG if l1_h2 else ttnn.DRAM_MEMORY_CONFIG
        if r.memory_config() == p.memory_config():
            h2_l1 = ttnn.add(r, p, activations=relu_act, memory_config=r.memory_config())
            ttnn.deallocate(r)
            ttnn.deallocate(p)
            h2 = ttnn.sharded_to_interleaved(h2_l1, h2_mc)
            ttnn.deallocate(h2_l1)
        else:
            r_dram = ttnn.sharded_to_interleaved(r, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(r)
            p_dram = ttnn.sharded_to_interleaved(p, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(p)
            h2 = ttnn.add(r_dram, p_dram, activations=relu_act)
            ttnn.deallocate(r_dram)
            ttnn.deallocate(p_dram)

        # Single-permute 2x2 sub-phase split: (hh, hw, c2) -> (4, sh, sw, c2).
        # Because h4, w4 are multiples of 4, hh = h4//2 + 32 and hw = w4//2 + 32 are always even.
        # Skipping intermediate 128-ch border crops and cropping the 1-ch output on host
        # (valid interior [6 : 6 + h4//4, 6 : 6 + w4//4]) is mathematically identical.
        sh, sw = hh // 2, hw // 2
        rem_crop = 6
        early_crop = False
        h2_rm = ttnn.to_layout(h2, ttnn.ROW_MAJOR_LAYOUT, memory_config=h2_mc)
        ttnn.deallocate(h2)
        h2_p = ttnn.permute(
            ttnn.reshape(h2_rm, (sh, 2, sw, 2, c2)),
            (1, 3, 0, 2, 4),
            memory_config=h2_mc,
        )
        ttnn.deallocate(h2_rm)

        # Stage 2: batch all 4 sub-phases through res3 in one B=4 L1-full pass, then run
        # L1-full conv4 + classifier with the largest batch size fitting L1.
        sub_px = sh * sw
        if (4 * sub_px) <= self._L1_FULL_MAX_PIXELS:
            h2_4_tile = ttnn.to_layout(
                ttnn.reshape(h2_p, (1, 1, 4 * sub_px, c2)),
                ttnn.TILE_LAYOUT,
                memory_config=h2_mc,
            )
            ttnn.deallocate(h2_p)
            r3, r3h, r3w = ops["res3_conv0"](h2_4_tile, self.device, cc4, 4, sh, sw)
            r3, r3h, r3w = ops["res3_conv1_b4"](r3, self.device, cc4, 4, r3h, r3w)
            h3_mc = ttnn.L1_MEMORY_CONFIG if l1_h2 else ttnn.DRAM_MEMORY_CONFIG
            r3_dram = ttnn.sharded_to_interleaved(r3, h3_mc)
            ttnn.deallocate(r3)
            h3_all = ttnn.add(r3_dram, h2_4_tile, activations=relu_act, memory_config=h3_mc)
            ttnn.deallocate(r3_dram)
            ttnn.deallocate(h2_4_tile)

            if (4 * sub_px) <= self._CONV4_L1_MAX_PIXELS and not early_crop:
                h4_t, h4h, h4w = ops["conv4_l1"](h3_all, self.device, cc4, 4, sh, sw)
                y, yh, yw = ops["classifier"](h4_t, self.device, cc, 4, h4h, h4w)
                cat = ttnn.sharded_to_interleaved(y, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(y)
            elif early_crop or (sh > 16 and sw > 16 and (2 * (sh - 12) * (sw - 12)) <= self._CONV4_L1_MAX_PIXELS):
                # Combined border crop + B=2 split so conv4_l1 + classifier run in 2 passes instead of 4
                ch, cw = sh - 2 * rem_crop, sw - 2 * rem_crop
                h3_rm_mc = ttnn.L1_MEMORY_CONFIG if l1_h2 else ttnn.DRAM_MEMORY_CONFIG
                h3_rm = ttnn.to_layout(h3_all, ttnn.ROW_MAJOR_LAYOUT, memory_config=h3_rm_mc)
                ttnn.deallocate(h3_all)
                h3_4d = ttnn.reshape(h3_rm, (4, sh, sw, c2))
                c0 = ttnn.slice(
                    h3_4d,
                    [0, rem_crop, rem_crop, 0],
                    [2, sh - rem_crop, sw - rem_crop, c2],
                    memory_config=h3_rm_mc,
                )
                c1 = ttnn.slice(
                    h3_4d,
                    [2, rem_crop, rem_crop, 0],
                    [4, sh - rem_crop, sw - rem_crop, c2],
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(h3_rm)
                ep_mc = ttnn.L1_MEMORY_CONFIG if l1_h2 else ttnn.DRAM_MEMORY_CONFIG
                outs = []
                yh = yw = 0
                for h3_chunk in (c0, c1):
                    h4_t, h4h, h4w = ops["conv4_l1"](h3_chunk, self.device, cc4, 2, ch, cw)
                    y, yh, yw = ops["classifier"](h4_t, self.device, cc, 2, h4h, h4w)
                    y_ep = ttnn.sharded_to_interleaved(y, ep_mc)
                    ttnn.deallocate(y)
                    outs.append(y_ep)
                cat = ttnn.concat(outs, dim=2, memory_config=ep_mc)
                for o in outs:
                    ttnn.deallocate(o)
            else:
                # Split h3_all into B=2 (if fits) or B=1 chunks along pixel axis
                c4_b = 2 if (2 * sub_px) <= self._CONV4_L1_MAX_PIXELS else 1
                if (c4_b * sub_px) % 32 != 0:
                    c4_b = 1
                if (c4_b * sub_px) % 32 == 0:
                    outs = []
                    yh = yw = 0
                    c4_op = ops["conv4_l1"] if (c4_b * sub_px) <= self._CONV4_L1_MAX_PIXELS else ops["conv4_dram"]
                    for off in range(0, 4, c4_b):
                        s0 = off * sub_px
                        s1 = (off + c4_b) * sub_px
                        h3_chunk = ttnn.slice(h3_all, [0, 0, s0, 0], [1, 1, s1, c2])
                        h4_t, h4h, h4w = c4_op(h3_chunk, self.device, cc4, c4_b, sh, sw)
                        y, yh, yw = ops["classifier"](h4_t, self.device, cc, c4_b, h4h, h4w)
                        y_dram = ttnn.sharded_to_interleaved(y, ttnn.DRAM_MEMORY_CONFIG)
                        ttnn.deallocate(y)
                        outs.append(y_dram)
                    ttnn.deallocate(h3_all)
                    cat = ttnn.concat(outs, dim=2)
                    for o in outs:
                        ttnn.deallocate(o)
                else:
                    h4_t, h4h, h4w = ops["conv4_dram"](h3_all, self.device, cc4, 4, sh, sw)
                    y, yh, yw = ops["classifier"](h4_t, self.device, cc, 4, h4h, h4w)
                    cat = ttnn.sharded_to_interleaved(y, ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(y)
        else:
            h2_4 = ttnn.reshape(h2_p, (4, sh, sw, c2))
            outs = []
            yh = yw = 0
            for s_i in range(4):
                sub = ttnn.slice(h2_4, [s_i, 0, 0, 0], [s_i + 1, sh, sw, c2])
                sub_tile = ttnn.to_layout(
                    ttnn.reshape(sub, (1, 1, sub_px, c2)),
                    ttnn.TILE_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.deallocate(sub)
                r3, r3h, r3w = ops["res3_conv0"](sub_tile, self.device, cc, 1, sh, sw)
                r3, r3h, r3w = ops["res3_conv1"](r3, self.device, cc, 1, r3h, r3w)
                r3_dram = ttnn.sharded_to_interleaved(r3, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(r3)
                h3 = ttnn.add(r3_dram, sub_tile, activations=relu_act)
                ttnn.deallocate(r3_dram)
                ttnn.deallocate(sub_tile)
                if sub_px <= self._CONV4_L1_MAX_PIXELS:
                    h4_t, h4h, h4w = ops["conv4_l1"](h3, self.device, cc4, 1, sh, sw)
                else:
                    h4_t, h4h, h4w = ops["conv4_dram"](h3, self.device, cc4, 1, sh, sw)
                y, yh, yw = ops["classifier"](h4_t, self.device, cc, 1, h4h, h4w)
                y_dram = ttnn.sharded_to_interleaved(y, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(y)
                outs.append(y_dram)
            ttnn.deallocate(h2_4)
            cat = ttnn.concat(outs, dim=2)
            for o in outs:
                ttnn.deallocate(o)

        cat_mc = cat.memory_config()
        cat_t = ttnn.transpose(cat, -2, -1, memory_config=cat_mc)
        ttnn.deallocate(cat)
        cat_rm = ttnn.to_layout(cat_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(cat_t)
        return cat_rm, yh, yw

    def _run_strided_graph_dram(self, x: Any, b: int, hs: int, ws: int) -> tuple[Any, int, int]:
        import ttnn

        ops = self._get_dram_ops()
        u = self.units
        cc = self._dram_compute_config
        relu_act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]

        h, hh, hw = ops["conv0_s2d"](x, self.device, cc, b, hs, ws)
        r, rh, rw = ops["res1_conv0"](h, self.device, cc, b, hh, hw)
        r, rh, rw = ops["res1_conv1"](r, self.device, cc, b, rh, rw)
        skip, _, _ = self._crop_border_nhwc(h, b, hh, hw, u, 3, to_tile=True)
        h = ttnn.add(r, skip, activations=relu_act)
        hh, hw = rh, rw

        r, rh, rw = ops["res2_conv0"](h, self.device, cc, b, hh, hw)
        r, rh, rw = ops["res2_conv1"](r, self.device, cc, b, rh, rw)
        skip, sh, sw = self._crop_border_nhwc(h, b, hh, hw, u, 3, to_tile=False)
        p, _, _ = ops["res2_proj"](skip, self.device, cc, b, sh, sw)
        h = ttnn.add(r, p, activations=relu_act)
        hh, hw = rh, rw

        r, rh, rw = ops["res3_conv0"](h, self.device, cc, b, hh, hw)
        r, rh, rw = ops["res3_conv1"](r, self.device, cc, b, rh, rw)
        skip, _, _ = self._crop_border_nhwc(h, b, hh, hw, 2 * u, 3, to_tile=True)
        h = ttnn.add(r, skip, activations=relu_act)
        hh, hw = rh, rw

        h, hh, hw = ops["conv4"](h, self.device, cc, b, hh, hw)
        y, yh, yw = ops["classifier"](h, self.device, cc, b, hh, hw)
        return ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), yh, yw

    def _run_strided_graph(self, x: Any, b: int, hs: int, ws: int, *, use_l1: bool) -> tuple[Any, int, int]:
        if use_l1:
            return self._run_strided_graph_l1(x, b, hs, ws)
        return self._run_strided_graph_dram(x, b, hs, ws)

    @staticmethod
    def _fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(
            np.uint16
        )

    @classmethod
    def _prep_nchw_chunk(cls, x_nchw: np.ndarray) -> tuple[torch.Tensor, int, int, int, int, int]:
        b, _, h_in, w_in = x_nchw.shape
        pad_h = h_in % 2
        pad_w = w_in % 2
        hs = (h_in + pad_h) // 2
        ws = (w_in + pad_w) // 2
        t_host = None
        if not pad_h and not pad_w:
            src_c = np.ascontiguousarray(x_nchw[:, 0, :, :], dtype=np.float32)
            out_u16 = np.empty((b, hs, ws, 4), dtype=np.uint16)
            if batch_s2d_2x2_bf16_fast(src_c, out_u16):
                t_host = torch.from_numpy(out_u16).view(torch.bfloat16)
        if t_host is None:
            bf16 = cls._fp32_to_bf16_u16(x_nchw[:, 0, :, :])
            if pad_h or pad_w:
                bf16_pad = np.zeros((b, 2 * hs, 2 * ws), dtype=np.uint16)
                bf16_pad[:, :h_in, :w_in] = bf16
                bf16 = bf16_pad
            u32 = bf16.view(np.uint32)
            s2d_u32 = np.empty((b, hs, ws, 2), dtype=np.uint32)
            s2d_u32[:, :, :, 0] = u32[:, 0::2, :]
            s2d_u32[:, :, :, 1] = u32[:, 1::2, :]
            t_host = torch.from_numpy(s2d_u32.view(np.uint16).reshape(b, hs, ws, 4)).view(torch.bfloat16)
        wide = wide_row_major_shape((b, hs, ws, 4))
        t_in = t_host.reshape(wide) if wide is not None else t_host
        exp_h = (h_in - RESNET8_RECEPTIVE_FIELD) // 4 + 1
        exp_w = (w_in - RESNET8_RECEPTIVE_FIELD) // 4 + 1
        return t_in, b, hs, ws, exp_h, exp_w

    @classmethod
    def _prep_dense_outer_bf16(
        cls, arr: np.ndarray, h4: int, w4: int, hs: int, ws: int
    ) -> list[torch.Tensor]:
        """Convert padded micrograph to bf16 once and extract 4 space-to-depth outer phases."""
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        wide = wide_row_major_shape((1, hs, ws, 4))
        chunks: list[torch.Tensor] = []
        fast_ok = True
        for dy0 in (0, 1):
            for dx0 in (0, 1):
                out_u16 = np.empty((1, hs, ws, 4), dtype=np.uint16)
                if topaz_prep_zero_padded_s2d_bf16_fast(
                    arr_c, dy0 - RESNET8_PAD, dx0 - RESNET8_PAD, hs, ws, out_u16
                ):
                    t = torch.from_numpy(out_u16).view(torch.bfloat16)
                    chunks.append(t.reshape(wide) if wide is not None else t)
                else:
                    fast_ok = False
                    break
            if not fast_ok:
                break
        if fast_ok:
            return chunks

        h, w = arr.shape
        h_pad = h + 2 * RESNET8_PAD + (h4 - h) + 2
        w_pad = w + 2 * RESNET8_PAD + (w4 - w) + 2
        bf16_u16 = np.zeros((h_pad, w_pad), dtype=np.uint16)
        bf16_u16[RESNET8_PAD : RESNET8_PAD + h, RESNET8_PAD : RESNET8_PAD + w] = cls._fp32_to_bf16_u16(arr)
        chunks = []
        h2, w2 = hs * 2, ws * 2
        for dy0 in (0, 1):
            for dx0 in (0, 1):
                sub = bf16_u16[dy0 : dy0 + h2, dx0 : dx0 + w2]
                u32 = np.ascontiguousarray(sub).view(np.uint32)
                s2d_u32 = np.empty((hs, ws, 2), dtype=np.uint32)
                s2d_u32[:, :, 0] = u32[0::2, :]
                s2d_u32[:, :, 1] = u32[1::2, :]
                t = torch.from_numpy(s2d_u32.view(np.uint16).reshape(1, hs, ws, 4)).view(torch.bfloat16)
                chunks.append(t.reshape(wide) if wide is not None else t)
        return chunks

    def _make_sharded_input_spec_8ch(self, shape: Any, b: int, hs: int, ws: int) -> Any:
        import ttnn

        grid = self.device.compute_with_storage_grid_size()
        ncores = int(grid.x) * int(grid.y)
        nhw = b * hs * ws
        per_core_h = ((nhw + ncores - 1) // ncores + 31) // 32 * 32
        core_grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(grid.x) - 1, int(grid.y) - 1))}
        )
        sh_spec = ttnn.ShardSpec(core_grid, (per_core_h, 8), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.TensorSpec(
            shape,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            shard_spec=sh_spec,
            buffer_type=ttnn.BufferType.L1,
        )

    def _ensure_trace(
        self,
        t_in: torch.Tensor,
        b: int,
        hs: int,
        ws: int,
        use_l1: bool,
    ) -> tuple[Any, np.ndarray | None]:
        import ttnn

        is_sh8 = use_l1 and (t_in.ndim == 4 and int(t_in.shape[-1]) == 8)
        key = ("strided", b, hs, ws, use_l1, is_sh8)
        entry = self._traces.get(key)
        if entry is not None:
            return entry, None
        if self._traces:
            self.release_traces()

        xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        if is_sh8:
            x_dev = ttnn.allocate_tensor_on_device(self._make_sharded_input_spec_8ch(xh.shape, b, hs, ws), self.device)
            wide = None
        else:
            wide = wide_row_major_shape((b, hs, ws, 4))
            x_dev = ttnn.allocate_tensor_on_device(xh.spec, self.device)
        ttnn.copy_host_to_device_tensor(xh, x_dev)
        x_4d = ttnn.reshape(x_dev, (b, hs, ws, 4)) if wide is not None else x_dev
        y_rm, yh, yw = self._run_strided_graph(x_4d, b, hs, ws, use_l1=use_l1)
        out_wide = None if use_l1 else wide_row_major_shape((b, yh, yw, 1))
        out_w = ttnn.reshape(y_rm, out_wide) if out_wide is not None else y_rm
        ttnn.synchronize_device(self.device)
        out = bf16_torch_to_float32(ttnn.to_torch(out_w)).reshape(b, yh, yw)
        try:
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                x_4d_t = ttnn.reshape(x_dev, (b, hs, ws, 4)) if wide is not None else x_dev
                y_rm_t, yh_t, yw_t = self._run_strided_graph(x_4d_t, b, hs, ws, use_l1=use_l1)
                out_w_t = ttnn.reshape(y_rm_t, out_wide) if out_wide is not None else y_rm_t
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            entry = (tid, x_dev, out_w_t, yh_t, yw_t)
            self._traces[key] = entry
        except RuntimeError:
            self._trace_enabled = False
            entry = None
        return entry, out

    def _ensure_dense_hier_trace(
        self,
        t_in: torch.Tensor,
        hs: int,
        ws: int,
        h4: int,
        w4: int,
    ) -> tuple[Any, np.ndarray | None]:
        import ttnn

        is_sh8 = (t_in.ndim == 4 and int(t_in.shape[-1]) == 8)
        key = ("dense_hier", hs, ws, h4, w4, is_sh8)
        entry = self._traces.get(key)
        if entry is not None:
            return entry, None
        if self._traces:
            self.release_traces()

        xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        if is_sh8:
            x_dev = ttnn.allocate_tensor_on_device(self._make_sharded_input_spec_8ch(xh.shape, 1, hs, ws), self.device)
            wide = None
        else:
            wide = wide_row_major_shape((1, hs, ws, 4))
            x_dev = ttnn.allocate_tensor_on_device(xh.spec, self.device)
        ttnn.copy_host_to_device_tensor(xh, x_dev)
        x_4d = ttnn.reshape(x_dev, (1, hs, ws, 4)) if wide is not None else x_dev
        y_cat, yh, yw = self._run_dense_hier_graph_l1(x_4d, hs, ws, h4, w4)
        out_w = y_cat
        ttnn.synchronize_device(self.device)
        out = bf16_torch_to_float32(ttnn.to_torch(out_w)).reshape(4, yh, yw)
        ttnn.deallocate(out_w)
        try:
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                x_4d_t = ttnn.reshape(x_dev, (1, hs, ws, 4)) if wide is not None else x_dev
                y_cat_t, yh_t, yw_t = self._run_dense_hier_graph_l1(x_4d_t, hs, ws, h4, w4)
                out_w_t = y_cat_t
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            entry = (tid, x_dev, out_w_t, yh_t, yw_t)
            self._traces[key] = entry
        except RuntimeError:
            self._trace_enabled = False
            entry = None
        return entry, out

    def _forward_dense_hier_pipelined(
        self, t_chunks: list[torch.Tensor], hs: int, ws: int, h4: int, w4: int
    ) -> list[np.ndarray]:
        import ttnn

        results: list[np.ndarray] = [None] * len(t_chunks)  # type: ignore[list-item]
        start_idx = 0
        tc0 = t_chunks[0]() if callable(t_chunks[0]) else t_chunks[0]
        is_sh8 = (tc0.ndim == 4 and int(tc0.shape[-1]) == 8)
        entry = self._traces.get(("dense_hier", hs, ws, h4, w4, is_sh8))
        if entry is None:
            entry, out0 = self._ensure_dense_hier_trace(tc0, hs, ws, h4, w4)
            if out0 is not None:
                results[0] = out0
                start_idx = 1
            if entry is None:
                for i in range(start_idx, len(t_chunks)):
                    x = to_device_row_major_wide(t_chunks[i], self.device, target_shape=(1, hs, ws, 4))
                    y_cat, yh, yw = self._run_dense_hier_graph_l1(x, hs, ws, h4, w4)
                    results[i] = bf16_torch_to_float32(
                        from_device_row_major_wide(y_cat, target_shape=(4, yh, yw))
                    )
                return results

        if start_idx >= len(t_chunks):
            return results

        tid, x_dev, out_w, yh, yw = entry
        n_rem = len(t_chunks) - start_idx
        out_shape_t = tuple(out_w.shape)
        out_cache = getattr(self, "_out_host_cache", None)
        if out_cache is None:
            out_cache = {}
            self._out_host_cache = out_cache
        host_outs = out_cache.get(("dh", out_shape_t, n_rem))
        if host_outs is None:
            host_outs = [
                ttnn.from_torch(torch.empty(out_shape_t, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                for _ in range(n_rem)
            ]
            out_cache[("dh", out_shape_t, n_rem)] = host_outs

        kept_xhs = []
        for slot_i, idx in enumerate(range(start_idx, len(t_chunks))):
            tci = tc0 if idx == 0 else (t_chunks[idx]() if callable(t_chunks[idx]) else t_chunks[idx])
            xh = ttnn.from_torch(tci, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            kept_xhs.append(xh)
            ttnn.copy_host_to_device_tensor(xh, x_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.copy_device_to_host_tensor(out_w, host_outs[slot_i], blocking=False)
        ttnn.synchronize_device(self.device)
        kept_xhs.clear()
        for slot_i, idx in enumerate(range(start_idx, len(t_chunks))):
            results[idx] = bf16_torch_to_float32(ttnn.to_torch(host_outs[slot_i])).reshape(4, yh, yw)
        return results

    def _forward_strided_batch(self, x_nchw: np.ndarray) -> np.ndarray:
        """Run unfilled stride-4 ResNet8 on an `(B, 1, H, W)` batch via 2x2 space-to-depth."""
        import ttnn

        t_in, b, hs, ws, exp_h, exp_w = self._prep_nchw_chunk(x_nchw)
        use_l1 = (b * hs * ws) <= self._L1_FULL_MAX_PIXELS

        if self._trace_enabled:
            entry, first_out = self._ensure_trace(t_in, b, hs, ws, use_l1)
            if first_out is not None:
                return first_out[:, :exp_h, :exp_w]
            if entry is not None:
                tid, x_dev, out_w, yh, yw = entry
                xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                ttnn.copy_host_to_device_tensor(xh, x_dev)
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                out = bf16_torch_to_float32(ttnn.to_torch(out_w)).reshape(b, yh, yw)
                return out[:, :exp_h, :exp_w]

        x = to_device_row_major_wide(t_in, self.device, target_shape=(b, hs, ws, 4))
        y_rm, yh, yw = self._run_strided_graph(x, b, hs, ws, use_l1=use_l1)
        out = bf16_torch_to_float32(from_device_row_major_wide(y_rm, target_shape=(b, yh, yw)))
        return out[:, :exp_h, :exp_w]

    def _forward_prepped_strided_pipelined(
        self,
        t_list: list[torch.Tensor],
        b: int,
        hs: int,
        ws: int,
        exp_h: int,
        exp_w: int,
    ) -> list[np.ndarray]:
        import ttnn

        if not t_list:
            return []
        use_l1 = (b * hs * ws) <= self._L1_FULL_MAX_PIXELS
        results: list[np.ndarray] = [None] * len(t_list)  # type: ignore[list-item]
        if not self._trace_enabled:
            for i, ti in enumerate(t_list):
                x = to_device_row_major_wide(ti, self.device, target_shape=(b, hs, ws, 4))
                y_rm, yh, yw = self._run_strided_graph(x, b, hs, ws, use_l1=use_l1)
                out = bf16_torch_to_float32(from_device_row_major_wide(y_rm, target_shape=(b, yh, yw)))
                results[i] = out[:, :exp_h, :exp_w]
            return results

        start_idx = 0
        t0 = t_list[0]() if callable(t_list[0]) else t_list[0]
        is_sh8 = use_l1 and (t0.ndim == 4 and int(t0.shape[-1]) == 8)
        entry = self._traces.get(("strided", b, hs, ws, use_l1, is_sh8))
        if entry is None:
            entry, out0 = self._ensure_trace(t0, b, hs, ws, use_l1)
            if out0 is not None:
                results[0] = out0[:, :exp_h, :exp_w]
                start_idx = 1
            if entry is None:
                for i in range(start_idx, len(t_list)):
                    ti_v = t_list[i]() if callable(t_list[i]) else t_list[i]
                    x = to_device_row_major_wide(ti_v, self.device, target_shape=(b, hs, ws, 4))
                    y_rm, yh, yw = self._run_strided_graph(x, b, hs, ws, use_l1=use_l1)
                    out = bf16_torch_to_float32(from_device_row_major_wide(y_rm, target_shape=(b, yh, yw)))
                    results[i] = out[:, :exp_h, :exp_w]
                return results
        if start_idx >= len(t_list):
            return results

        tid, x_dev, out_w, yh, yw = entry
        n_rem = len(t_list) - start_idx
        out_shape_t = tuple(out_w.shape)
        out_cache = getattr(self, "_out_host_cache", None)
        if out_cache is None:
            out_cache = {}
            self._out_host_cache = out_cache
        host_outs = out_cache.get(("st", out_shape_t, n_rem))
        if host_outs is None:
            host_outs = [
                ttnn.from_torch(torch.empty(out_shape_t, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                for _ in range(n_rem)
            ]
            out_cache[("st", out_shape_t, n_rem)] = host_outs

        kept_xhs = []
        events = []
        for slot_i, idx in enumerate(range(start_idx, len(t_list))):
            ti = t0 if idx == 0 else (t_list[idx]() if callable(t_list[idx]) else t_list[idx])
            xh = ttnn.from_torch(ti, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            kept_xhs.append(xh)
            ttnn.copy_host_to_device_tensor(xh, x_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.copy_device_to_host_tensor(out_w, host_outs[slot_i], blocking=False)
            events.append(ttnn.record_event(self.device, 0))
        for slot_i, idx in enumerate(range(start_idx, len(t_list))):
            ttnn.event_synchronize(events[slot_i])
            kept_xhs[slot_i] = None
            results[idx] = bf16_torch_to_float32(ttnn.to_torch(host_outs[slot_i])).reshape(b, yh, yw)[:, :exp_h, :exp_w]
        kept_xhs.clear()
        return results

    def _forward_chunks_pipelined(self, chunks: list[np.ndarray]) -> list[np.ndarray]:
        """Run a sequence of identical-shape `(B, 1, H, W)` chunks with host/device overlap."""
        import ttnn

        if not chunks:
            return []
        if len(chunks) == 1 or not self._trace_enabled:
            return [self._forward_strided_batch(c) for c in chunks]

        results: list[np.ndarray] = [None] * len(chunks)  # type: ignore[list-item]
        t0, b, hs, ws, exp_h, exp_w = self._prep_nchw_chunk(chunks[0])
        use_l1 = (b * hs * ws) <= self._L1_FULL_MAX_PIXELS

        start_idx = 0
        entry = self._traces.get(("strided", b, hs, ws, use_l1, False))
        if entry is None:
            entry, out0 = self._ensure_trace(t0, b, hs, ws, use_l1)
            if out0 is not None:
                results[0] = out0[:, :exp_h, :exp_w]
                start_idx = 1
            if entry is None:
                for i in range(start_idx, len(chunks)):
                    results[i] = self._forward_strided_batch(chunks[i])
                return results

        if start_idx >= len(chunks):
            return results

        tid, x_dev, out_w, yh, yw = entry
        n_rem = len(chunks) - start_idx
        out_shape_t = tuple(out_w.shape)
        out_cache = getattr(self, "_out_host_cache", None)
        if out_cache is None:
            out_cache = {}
            self._out_host_cache = out_cache
        host_outs = out_cache.get(("st", out_shape_t, n_rem))
        if host_outs is None:
            host_outs = [
                ttnn.from_torch(torch.empty(out_shape_t, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                for _ in range(n_rem)
            ]
            out_cache[("st", out_shape_t, n_rem)] = host_outs

        kept_xhs = []
        for slot_i, idx in enumerate(range(start_idx, len(chunks))):
            ti = t0 if idx == 0 else self._prep_nchw_chunk(chunks[idx])[0]
            xh = ttnn.from_torch(ti, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            kept_xhs.append(xh)
            ttnn.copy_host_to_device_tensor(xh, x_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.copy_device_to_host_tensor(out_w, host_outs[slot_i], blocking=False)
        ttnn.synchronize_device(self.device)
        kept_xhs.clear()
        for slot_i, idx in enumerate(range(start_idx, len(chunks))):
            results[idx] = bf16_torch_to_float32(ttnn.to_torch(host_outs[slot_i])).reshape(b, yh, yw)[:, :exp_h, :exp_w]
        return results

    def _strided_chunks_for_image(self, arr: np.ndarray) -> tuple[list[np.ndarray], int, int, int]:
        h, w = arr.shape
        exp_h = (h + 2 * RESNET8_PAD - RESNET8_RECEPTIVE_FIELD) // 4 + 1
        exp_w = (w + 2 * RESNET8_PAD - RESNET8_RECEPTIVE_FIELD) // 4 + 1
        x_pad = np.pad(arr, ((RESNET8_PAD, RESNET8_PAD), (RESNET8_PAD, RESNET8_PAD)), mode="constant")
        # Use exact 2x1 horizontal tiling for large micrographs so every tile fits in L1_FULL
        if ((h + 2 * RESNET8_PAD) // 2) * ((w + 2 * RESNET8_PAD) // 2) > self._L1_FULL_MAX_PIXELS and h >= 512:
            h_mid = ((h + 1) // 2 + 3) // 4 * 4
            h_tot = 2 * h_mid
            if h_tot > h:
                x_pad = np.pad(x_pad, ((0, h_tot - h), (0, 0)), mode="constant")
            t_top = x_pad[0 : h_mid + 2 * RESNET8_PAD, :][None, None, :, :]
            t_bot = x_pad[h_mid : h_tot + 2 * RESNET8_PAD, :][None, None, :, :]
            return [t_top, t_bot], exp_h, exp_w, 2
        return [x_pad[None, None, :, :]], exp_h, exp_w, 1


    def _prep_raw_bf16_torch(self, arr: np.ndarray, key: tuple[int, int], *, slot: int = 0) -> torch.Tensor:
        arr_c = arr if (arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(arr, dtype=np.float32)
        cache = getattr(self, "_raw_bf16_cache", None)
        if cache is None:
            cache = {}
            self._raw_bf16_cache = cache
        ckey = (key[0], key[1], slot)
        entry = cache.get(ckey)
        if entry is None:
            buf_u16 = np.empty(key, dtype=np.uint16)
            buf_t = torch.from_numpy(buf_u16).view(torch.bfloat16)
            entry = (buf_u16, buf_t)
            cache[ckey] = entry
        buf_u16, buf_t = entry
        if not fp32_to_bf16_fast(arr_c, buf_u16):
            buf_u16[...] = self._fp32_to_bf16_u16(arr_c)
        return buf_t

    def _prep_raw_bf16_ttnn(self, arr: np.ndarray, key: tuple[int, int], *, slot: int = 0) -> Any:
        import ttnn

        return ttnn.Tensor(self._prep_raw_bf16_torch(arr, key, slot=slot))

    def _prep_raw_bf16_slice_ttnn(self, arr: np.ndarray, h: int, x0: int, ws: int, *, slot: int = 0) -> Any:
        import ttnn

        arr_c = arr if (arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(arr, dtype=np.float32)
        cache = getattr(self, "_raw_bf16_slice_cache", None)
        if cache is None:
            cache = {}
            self._raw_bf16_slice_cache = cache
        ckey = (h, ws, slot)
        entry = cache.get(ckey)
        if entry is None:
            buf_u16 = np.empty((h, ws), dtype=np.uint16)
            buf_t = torch.from_numpy(buf_u16).view(torch.bfloat16)
            entry = (buf_u16, buf_t)
            cache[ckey] = entry
        buf_u16, buf_t = entry
        if not fp32_to_bf16_slice_fast(arr_c, x0, ws, buf_u16):
            buf_u16[...] = self._fp32_to_bf16_u16(np.ascontiguousarray(arr_c[:, x0 : x0 + ws], dtype=np.float32))
        return ttnn.Tensor(buf_t)

    def _forward_strided_raw_pipelined(
        self,
        arrs: list[np.ndarray],
        h: int,
        w: int,
        hs: int,
        ws: int,
        y_offs: tuple[int, ...],
        exp_h: int,
        exp_w: int,
        tile_exp_h: int,
        tile_exp_w: int,
        x_offs: tuple[int, ...] | None = None,
        concat_axis: int = 0,
    ) -> list[np.ndarray]:
        import ttnn

        if x_offs is None:
            x_offs = tuple(-RESNET8_PAD for _ in y_offs)
        n_tiles = len(y_offs)
        key = ("strided_raw", h, w, hs, ws, n_tiles, concat_axis)
        entry = self._traces.get(key)
        results: list[np.ndarray] = [None] * len(arrs)  # type: ignore[list-item]
        start_idx = 0

        def _stitch(arr_out: np.ndarray, yh_v: int, yw_v: int) -> np.ndarray:
            if n_tiles == 1:
                return arr_out[0, :exp_h, :exp_w]
            if concat_axis == 0 and tile_exp_h == yh_v and tile_exp_w == yw_v:
                return arr_out.reshape(n_tiles * yh_v, yw_v)[:exp_h, :exp_w]
            return np.concatenate(
                [arr_out[0, :tile_exp_h, :tile_exp_w], arr_out[1, :tile_exp_h, :tile_exp_w]], axis=concat_axis
            )[:exp_h, :exp_w]

        est_yh = (hs - 3 + 1) // 2 - 16
        est_yw = (ws - 3 + 1) // 2 - 16
        n_tiles_per_strip = (est_yh * est_yw + 31) // 32

        def _run_strips(img_dev: Any, x_dev: Any, out_dst: Any = None) -> tuple[Any, int, int]:
            out_dram = (
                out_dst
                if out_dst is not None
                else ttnn.allocate_tensor_on_device(
                    ttnn.Shape([n_tiles * n_tiles_per_strip, 32]),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            yh = yw = 0
            for si, (yo, xo) in enumerate(zip(y_offs, x_offs)):
                _s2d_8ch_pad_op(img_dev, x_dev, h, w, hs, ws, yo, xo)
                _, yh, yw = self._run_strided_graph_l1(
                    x_dev, 1, hs, ws, cls_out_buf=out_dram, cls_tile_off=si * n_tiles_per_strip
                )
            return out_dram, yh, yw

        if self._multi_cq and len(arrs) >= 2:
            # Check if vertical 2-strip can use half-strip H2D startup overlap
            use_split_h2d = False
            xs0 = w_s0 = xo0_rel = xs1 = w_s1 = xo1_rel = 0
            if n_tiles == 2 and concat_axis == 1:
                _xs0 = max(0, x_offs[0]) & ~15
                _xe0 = min(w, ((x_offs[0] + 2 * ws + 15) // 16) * 16)
                _ws0 = _xe0 - _xs0
                _xs1 = max(0, x_offs[1]) & ~15
                _xe1 = w
                _ws1 = _xe1 - _xs1
                if (_ws0 * 2) % 32 == 0 and (_ws1 * 2) % 32 == 0 and _ws0 < w and _ws1 < w:
                    use_split_h2d = True
                    xs0, w_s0, xo0_rel = _xs0, _ws0, x_offs[0] - _xs0
                    xs1, w_s1, xo1_rel = _xs1, _ws1, x_offs[1] - _xs1

            entry2 = self._traces_2cq.get(key)
            if entry2 is None:
                if self._traces or self._traces_2cq:
                    self.release_traces()
                x_dev = ttnn.allocate_tensor_on_device(
                    self._make_sharded_input_spec_8ch(ttnn.Shape([1, 1, hs * ws, 8]), 1, hs, ws), self.device
                )
                out_t0 = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([n_tiles * n_tiles_per_strip, 32]),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                out_t1 = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([n_tiles * n_tiles_per_strip, 32]),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                if use_split_h2d:
                    img0_s0 = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([h, w_s0]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                    img0_s1 = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([h, w_s1]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                    img1_s0 = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([h, w_s0]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                    img1_s1 = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([h, w_s1]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )

                    def _run_s0(im0: Any, out_dst: Any) -> tuple[int, int]:
                        _s2d_8ch_pad_op(im0, x_dev, h, w_s0, hs, ws, y_offs[0], xo0_rel)
                        _, yh_v, yw_v = self._run_strided_graph_l1(
                            x_dev, 1, hs, ws, cls_out_buf=out_dst, cls_tile_off=0
                        )
                        return yh_v, yw_v

                    def _run_s1(im1: Any, out_dst: Any) -> tuple[int, int]:
                        _s2d_8ch_pad_op(im1, x_dev, h, w_s1, hs, ws, y_offs[1], xo1_rel)
                        _, yh_v, yw_v = self._run_strided_graph_l1(
                            x_dev, 1, hs, ws, cls_out_buf=out_dst, cls_tile_off=n_tiles_per_strip
                        )
                        return yh_v, yw_v

                    xh0_s0 = self._prep_raw_bf16_slice_ttnn(arrs[0], h, xs0, w_s0, slot=0)
                    xh0_s1 = self._prep_raw_bf16_slice_ttnn(arrs[0], h, xs1, w_s1, slot=1)
                    ttnn.copy_host_to_device_tensor(xh0_s0, img0_s0)
                    ttnn.copy_host_to_device_tensor(xh0_s1, img0_s1)
                    yh, yw = _run_s0(img0_s0, out_t0)
                    _run_s1(img0_s1, out_t0)
                    ttnn.synchronize_device(self.device)
                    arr_out0 = bf16_torch_to_float32(ttnn.to_torch(out_t0)).reshape(n_tiles, n_tiles_per_strip * 32)[:, : yh * yw].reshape(n_tiles, yh, yw)
                    results[0] = _stitch(arr_out0, yh, yw)
                    start_idx = 1

                    ttnn.copy_host_to_device_tensor(xh0_s0, img1_s0)
                    ttnn.copy_host_to_device_tensor(xh0_s1, img1_s1)
                    _run_s0(img1_s0, out_t1)
                    _run_s1(img1_s1, out_t1)
                    ttnn.synchronize_device(self.device)

                    tid0_s0 = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        yh_t, yw_t = _run_s0(img0_s0, out_t0)
                    finally:
                        ttnn.end_trace_capture(self.device, tid0_s0, cq_id=0)
                    ttnn.synchronize_device(self.device)

                    tid0_s1 = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        _run_s1(img0_s1, out_t0)
                    finally:
                        ttnn.end_trace_capture(self.device, tid0_s1, cq_id=0)
                    ttnn.synchronize_device(self.device)

                    tid0_both = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        _run_s0(img0_s0, out_t0)
                        _run_s1(img0_s1, out_t0)
                    finally:
                        ttnn.end_trace_capture(self.device, tid0_both, cq_id=0)
                    ttnn.synchronize_device(self.device)

                    tid1_both = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        _run_s0(img1_s0, out_t1)
                        _run_s1(img1_s1, out_t1)
                    finally:
                        ttnn.end_trace_capture(self.device, tid1_both, cq_id=0)
                    ttnn.synchronize_device(self.device)

                    entry2 = (
                        (tid0_both, tid1_both, tid0_s0, tid0_s1),
                        (img0_s0, img0_s1, img1_s0, img1_s1),
                        x_dev,
                        (out_t0, out_t1),
                        yh_t,
                        yw_t,
                        True,
                    )
                else:
                    t0 = self._prep_raw_bf16_torch(arrs[0], (h, w), slot=0)
                    xh0 = ttnn.Tensor(t0)
                    img0 = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([h, w]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                    img1 = ttnn.allocate_tensor_on_device(
                        ttnn.Shape([h, w]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                    ttnn.copy_host_to_device_tensor(xh0, img0)
                    out0, yh, yw = _run_strips(img0, x_dev)
                    ttnn.synchronize_device(self.device)
                    arr_out0 = bf16_torch_to_float32(ttnn.to_torch(out0)).reshape(n_tiles, n_tiles_per_strip * 32)[:, : yh * yw].reshape(n_tiles, yh, yw)
                    ttnn.deallocate(out0)
                    results[0] = _stitch(arr_out0, yh, yw)
                    start_idx = 1

                    ttnn.copy_host_to_device_tensor(xh0, img1)
                    _run_strips(img1, x_dev, out_dst=out_t1)
                    ttnn.synchronize_device(self.device)

                    tid0 = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        _, yh_t, yw_t = _run_strips(img0, x_dev, out_dst=out_t0)
                    finally:
                        ttnn.end_trace_capture(self.device, tid0, cq_id=0)
                    ttnn.synchronize_device(self.device)

                    tid1 = ttnn.begin_trace_capture(self.device, cq_id=0)
                    try:
                        _run_strips(img1, x_dev, out_dst=out_t1)
                    finally:
                        ttnn.end_trace_capture(self.device, tid1, cq_id=0)
                    ttnn.synchronize_device(self.device)
                    entry2 = ((tid0, tid1), (img0, img1), x_dev, (out_t0, out_t1), yh_t, yw_t, False)
                self._traces_2cq[key] = entry2

            if start_idx >= len(arrs):
                return results

            tids, img_devs, _x_dev, out_ts, yh, yw, is_split = entry2
            out_shape_t = tuple(out_ts[0].shape)
            out_cache = getattr(self, "_out_host_cache", None)
            if out_cache is None:
                out_cache = {}
                self._out_host_cache = out_cache
            host_entry = out_cache.get(("st_raw_2cq_v2", out_shape_t))
            if host_entry is None:
                host_tbufs = [torch.empty(out_shape_t, dtype=torch.bfloat16) for _ in range(2)]
                host_outs = [
                    ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                    for tb in host_tbufs
                ]
                host_entry = (host_tbufs, host_outs)
                out_cache[("st_raw_2cq_v2", out_shape_t)] = host_entry
            host_tbufs, host_outs = host_entry

            def _unpack_st(tb: torch.Tensor) -> np.ndarray:
                u16 = tb.view(torch.uint16).numpy().reshape(n_tiles, n_tiles_per_strip * 32)
                if n_tiles == 2 and concat_axis == 1:
                    w0 = min(tile_exp_w, exp_w)
                    w1 = exp_w - w0
                    out_f32 = np.empty((exp_h, exp_w), dtype=np.float32)
                    if bf16_stitch_h_to_f32_fast(u16[0], u16[1], exp_h, yw, w0, w1, out_f32):
                        return out_f32
                    u16_3d = u16[:, : yh * yw].reshape(n_tiles, yh, yw)
                    out_u16 = np.empty((exp_h, exp_w), dtype=np.uint16)
                    out_u16[:, :w0] = u16_3d[0, :exp_h, :w0]
                    if w1 > 0:
                        out_u16[:, w0:] = u16_3d[1, :exp_h, :w1]
                    return (out_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
                u16_3d = u16[:, : yh * yw].reshape(n_tiles, yh, yw)
                arr_out = (u16_3d.astype(np.uint32) << np.uint32(16)).view(np.float32)
                return _stitch(arr_out, yh, yw)

            ev_exec: list[Any] = [None, None]
            ev_d2h: list[Any] = [None, None]
            pending_idx: list[int | None] = [None, None]
            kept_xh: list[Any] = [None, None, None, None]

            for step_i, idx in enumerate(range(start_idx, len(arrs))):
                s = step_i & 1
                prev = s ^ 1
                unpack_idx = None
                if is_split:
                    if step_i == 0:
                        # Start Strip 0 as soon as left half arrives; overlap right half H2D with Strip 0 compute
                        xh_s0 = self._prep_raw_bf16_slice_ttnn(arrs[idx], h, xs0, w_s0, slot=0)
                        kept_xh[0] = xh_s0
                        ttnn.copy_host_to_device_tensor(xh_s0, img_devs[0], cq_id=1)
                        ev_h0 = ttnn.record_event(self.device, 1)
                        ttnn.wait_for_event(0, ev_h0)
                        ttnn.execute_trace(self.device, tids[2], cq_id=0, blocking=False)

                        xh_s1 = self._prep_raw_bf16_slice_ttnn(arrs[idx], h, xs1, w_s1, slot=1)
                        kept_xh[1] = xh_s1
                        ttnn.copy_host_to_device_tensor(xh_s1, img_devs[1], cq_id=1)
                        ev_h1 = ttnn.record_event(self.device, 1)
                        ttnn.wait_for_event(0, ev_h1)
                        ttnn.execute_trace(self.device, tids[3], cq_id=0, blocking=False)
                        ev_exec[0] = ttnn.record_event(self.device, 0)
                        pending_idx[0] = idx
                        continue

                    xh_s0 = self._prep_raw_bf16_slice_ttnn(arrs[idx], h, xs0, w_s0, slot=2 * s)
                    xh_s1 = self._prep_raw_bf16_slice_ttnn(arrs[idx], h, xs1, w_s1, slot=2 * s + 1)
                    if ev_d2h[s] is not None:
                        ttnn.event_synchronize(ev_d2h[s])
                        unpack_idx = pending_idx[s]
                        ev_d2h[s] = None
                    kept_xh[2 * s] = xh_s0
                    kept_xh[2 * s + 1] = xh_s1
                    ttnn.copy_host_to_device_tensor(xh_s0, img_devs[2 * s], cq_id=1)
                    ttnn.copy_host_to_device_tensor(xh_s1, img_devs[2 * s + 1], cq_id=1)
                    ev_h2d = ttnn.record_event(self.device, 1)
                    ttnn.wait_for_event(0, ev_h2d)
                    ttnn.execute_trace(self.device, tids[s], cq_id=0, blocking=False)
                    ev_exec[s] = ttnn.record_event(self.device, 0)
                    pending_idx[s] = idx
                else:
                    xh = self._prep_raw_bf16_ttnn(arrs[idx], (h, w), slot=s)
                    if ev_d2h[s] is not None:
                        ttnn.event_synchronize(ev_d2h[s])
                        unpack_idx = pending_idx[s]
                        ev_d2h[s] = None
                    kept_xh[s] = xh
                    ttnn.copy_host_to_device_tensor(xh, img_devs[s], cq_id=1)
                    ev_h2d = ttnn.record_event(self.device, 1)
                    ttnn.wait_for_event(0, ev_h2d)
                    ttnn.execute_trace(self.device, tids[s], cq_id=0, blocking=False)
                    ev_exec[s] = ttnn.record_event(self.device, 0)
                    pending_idx[s] = idx

                if ev_exec[prev] is not None:
                    ttnn.wait_for_event(1, ev_exec[prev])
                    ttnn.copy_device_to_host_tensor(out_ts[prev], host_outs[prev], blocking=False, cq_id=1)
                    ev_d2h[prev] = ttnn.record_event(self.device, 1)
                    ev_exec[prev] = None

                if unpack_idx is not None:
                    results[unpack_idx] = _unpack_st(ttnn.to_torch(host_outs[s]))

            for s in (0, 1):
                if ev_exec[s] is not None:
                    ttnn.wait_for_event(1, ev_exec[s])
                    ttnn.copy_device_to_host_tensor(out_ts[s], host_outs[s], blocking=False, cq_id=1)
                    ev_d2h[s] = ttnn.record_event(self.device, 1)
                    ev_exec[s] = None
            for s in (0, 1):
                if ev_d2h[s] is not None:
                    ttnn.event_synchronize(ev_d2h[s])
                    results[pending_idx[s]] = _unpack_st(ttnn.to_torch(host_outs[s]))
            kept_xh.clear()
            return results

        if entry is None:
            if self._traces or self._traces_2cq:
                self.release_traces()
            t0 = self._prep_raw_bf16_torch(arrs[0], (h, w))
            xh0 = ttnn.Tensor(t0)
            img_dev = ttnn.allocate_tensor_on_device(
                ttnn.Shape([h, w]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            x_dev = ttnn.allocate_tensor_on_device(
                self._make_sharded_input_spec_8ch(ttnn.Shape([1, 1, hs * ws, 8]), 1, hs, ws), self.device
            )
            ttnn.copy_host_to_device_tensor(xh0, img_dev)
            out0, yh, yw = _run_strips(img_dev, x_dev)
            ttnn.synchronize_device(self.device)
            arr_out0 = bf16_torch_to_float32(ttnn.to_torch(out0)).reshape(n_tiles, n_tiles_per_strip * 32)[:, : yh * yw].reshape(n_tiles, yh, yw)
            ttnn.deallocate(out0)
            results[0] = _stitch(arr_out0, yh, yw)
            start_idx = 1
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                out_t, yh_t, yw_t = _run_strips(img_dev, x_dev)
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            entry = (tid, img_dev, x_dev, out_t, yh_t, yw_t)
            self._traces[key] = entry

        if start_idx >= len(arrs):
            return results

        tid, img_dev, x_dev, out_t, yh, yw = entry
        n_rem = len(arrs) - start_idx
        out_shape_t = tuple(out_t.shape)
        out_cache = getattr(self, "_out_host_cache", None)
        if out_cache is None:
            out_cache = {}
            self._out_host_cache = out_cache
        host_outs = out_cache.get(("st_raw", out_shape_t, n_rem))
        if host_outs is None:
            host_outs = [
                ttnn.from_torch(torch.empty(out_shape_t, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                for _ in range(n_rem)
            ]
            out_cache[("st_raw", out_shape_t, n_rem)] = host_outs

        kept_xhs = []
        events = []
        for slot_i, idx in enumerate(range(start_idx, len(arrs))):
            ti = self._prep_raw_bf16_torch(arrs[idx], (h, w))
            xh = ttnn.Tensor(ti)
            kept_xhs.append(xh)
            ttnn.copy_host_to_device_tensor(xh, img_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.copy_device_to_host_tensor(out_t, host_outs[slot_i], blocking=False)
            events.append(ttnn.record_event(self.device, 0))
        for slot_i, idx in enumerate(range(start_idx, len(arrs))):
            ttnn.event_synchronize(events[slot_i])
            kept_xhs[slot_i] = None
            arr_out = bf16_torch_to_float32(ttnn.to_torch(host_outs[slot_i])).reshape(n_tiles, n_tiles_per_strip * 32)[:, : yh * yw].reshape(n_tiles, yh, yw)
            results[idx] = _stitch(arr_out, yh, yw)
        kept_xhs.clear()
        return results

    def _forward_dense_raw_pipelined(
        self,
        arrs: list[np.ndarray],
        h: int,
        w: int,
        hs: int,
        ws: int,
        h4: int,
        w4: int,
    ) -> list[np.ndarray]:
        import ttnn

        outer_phases = ((0, 0), (0, 1), (1, 0), (1, 1))
        sub_phases = ((0, 0), (0, 1), (1, 0), (1, 1))
        key = ("dense_raw", h, w, hs, ws, h4, w4)
        entry = self._traces.get(key)
        results: list[np.ndarray] = [None] * len(arrs)  # type: ignore[list-item]
        start_idx = 0

        est_hh, est_hw = hs - 3, ws - 3
        est_sh, est_sw = est_hh // 2, est_hw // 2
        use_cls_ext_dense = (
            (est_hh * est_hw) <= 85_000
            and 2 * self.units == 128
            and (est_hh % 2 == 0)
            and (est_hw % 2 == 0)
            and est_sh > 16
            and est_sw > 16
            and (2 * (est_sh - 12) * (est_sw - 12)) <= self._CONV4_L1_MAX_PIXELS
        )
        est_dyh, est_dyw = est_sh - 16, est_sw - 16
        use_b4_cls_ext = False
        n_chunks_per_outer = 1 if use_b4_cls_ext else 2
        b_per_chunk = 4 if use_b4_cls_ext else 2
        n_tiles_per_chunk = (b_per_chunk * est_dyh * est_dyw + 31) // 32
        n_total_chunks = 4 * n_chunks_per_outer

        def _run_4outer(img_dev: Any, x_dev: Any) -> tuple[Any, int, int]:
            if use_cls_ext_dense:
                out_dram = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([n_total_chunks * n_tiles_per_chunk, 32]),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                yh = yw = 0
                for o_i, (dy0, dx0) in enumerate(outer_phases):
                    _s2d_8ch_pad_op(img_dev, x_dev, h, w, hs, ws, dy0 - RESNET8_PAD, dx0 - RESNET8_PAD)
                    _, yh, yw = self._run_dense_hier_graph_l1(
                        x_dev, hs, ws, h4, w4, return_tile_outs=True,
                        cls_out_buf=out_dram, cls_tile_base=o_i * n_chunks_per_outer * n_tiles_per_chunk,
                    )
                return out_dram, yh, yw
            outs = []
            yh = yw = 0
            all_tile = True
            for dy0, dx0 in outer_phases:
                _s2d_8ch_pad_op(img_dev, x_dev, h, w, hs, ws, dy0 - RESNET8_PAD, dx0 - RESNET8_PAD)
                y_res, yh, yw = self._run_dense_hier_graph_l1(x_dev, hs, ws, h4, w4, return_tile_outs=True)
                if isinstance(y_res, list):
                    outs.extend(y_res)
                else:
                    all_tile = False
                    outs.append(y_res)
            all_out = ttnn.concat(outs, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for o in outs:
                ttnn.deallocate(o)
            if all_tile:
                cat_t = ttnn.transpose(all_out, -2, -1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(all_out)
                all_out = ttnn.to_layout(cat_t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(cat_t)
            return all_out, yh, yw

        def _scatter(arr16: np.ndarray) -> np.ndarray:
            qh, qw = h4 // 4, w4 // 4
            cy_off = (arr16.shape[1] - qh) // 2
            cx_off = (arr16.shape[2] - qw) // 2
            out = np.empty((h4, w4), dtype=np.float32)
            for o_i, (dy0, dx0) in enumerate(outer_phases):
                base = o_i * 4
                for s_i, (sy, sx) in enumerate(sub_phases):
                    out[dy0 + 2 * sy :: 4, dx0 + 2 * sx :: 4] = arr16[
                        base + s_i, cy_off : cy_off + qh, cx_off : cx_off + qw
                    ]
            return out[:h, :w]

        if self._multi_cq and len(arrs) >= 2:
            entry2 = self._traces_2cq.get(key)
            if entry2 is None:
                if self._traces or self._traces_2cq:
                    self.release_traces()
                t0 = self._prep_raw_bf16_torch(arrs[0], (h, w), slot=0)
                xh0 = ttnn.Tensor(t0)
                img0 = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([h, w]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                )
                img1 = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([h, w]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                )
                x_dev = ttnn.allocate_tensor_on_device(
                    self._make_sharded_input_spec_8ch(ttnn.Shape([1, 1, hs * ws, 8]), 1, hs, ws), self.device
                )
                ttnn.copy_host_to_device_tensor(xh0, img0)
                out0, yh, yw = _run_4outer(img0, x_dev)
                ttnn.synchronize_device(self.device)
                arr16_0 = (bf16_torch_to_float32(ttnn.to_torch(out0)).reshape(n_total_chunks, n_tiles_per_chunk * 32)[:, : b_per_chunk * yh * yw].reshape(16, yh, yw) if use_cls_ext_dense else bf16_torch_to_float32(ttnn.to_torch(out0)).reshape(16, yh, yw))
                ttnn.deallocate(out0)
                results[0] = _scatter(arr16_0)
                start_idx = 1

                ttnn.copy_host_to_device_tensor(xh0, img1)
                out1_w, _, _ = _run_4outer(img1, x_dev)
                ttnn.synchronize_device(self.device)
                ttnn.deallocate(out1_w)

                tid0 = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    out_t0, yh_t, yw_t = _run_4outer(img0, x_dev)
                finally:
                    ttnn.end_trace_capture(self.device, tid0, cq_id=0)
                ttnn.synchronize_device(self.device)

                tid1 = ttnn.begin_trace_capture(self.device, cq_id=0)
                try:
                    out_t1, _, _ = _run_4outer(img1, x_dev)
                finally:
                    ttnn.end_trace_capture(self.device, tid1, cq_id=0)
                ttnn.synchronize_device(self.device)
                entry2 = ((tid0, tid1), (img0, img1), x_dev, (out_t0, out_t1), yh_t, yw_t)
                self._traces_2cq[key] = entry2

            if start_idx >= len(arrs):
                return results

            tids, img_devs, _x_dev, out_ts, yh, yw = entry2
            out_shape_t = tuple(out_ts[0].shape)
            out_cache = getattr(self, "_out_host_cache", None)
            if out_cache is None:
                out_cache = {}
                self._out_host_cache = out_cache
            host_entry = out_cache.get(("dh_raw_2cq_v2", out_shape_t))
            if host_entry is None:
                host_tbufs = [torch.empty(out_shape_t, dtype=torch.bfloat16) for _ in range(2)]
                host_outs = [
                    ttnn.from_torch(tb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                    for tb in host_tbufs
                ]
                host_entry = (host_tbufs, host_outs)
                out_cache[("dh_raw_2cq_v2", out_shape_t)] = host_entry
            host_tbufs, host_outs = host_entry

            def _unpack_dh(tb: torch.Tensor) -> np.ndarray:
                arr16 = (
                    bf16_torch_to_float32(tb).reshape(n_total_chunks, n_tiles_per_chunk * 32)[:, : b_per_chunk * yh * yw].reshape(16, yh, yw)
                    if use_cls_ext_dense
                    else bf16_torch_to_float32(tb).reshape(16, yh, yw)
                )
                return _scatter(arr16)

            ev_exec: list[Any] = [None, None]
            ev_d2h: list[Any] = [None, None]
            pending_idx: list[int | None] = [None, None]
            kept_xh: list[Any] = [None, None]

            for step_i, idx in enumerate(range(start_idx, len(arrs))):
                s = step_i & 1
                prev = s ^ 1
                if ev_d2h[s] is not None:
                    ttnn.event_synchronize(ev_d2h[s])
                    results[pending_idx[s]] = _unpack_dh(ttnn.to_torch(host_outs[s]))
                    ev_d2h[s] = None
                    pending_idx[s] = None

                xh = self._prep_raw_bf16_ttnn(arrs[idx], (h, w), slot=s)
                kept_xh[s] = xh
                ttnn.copy_host_to_device_tensor(xh, img_devs[s], cq_id=1)
                ev_h2d = ttnn.record_event(self.device, 1)
                ttnn.wait_for_event(0, ev_h2d)
                ttnn.execute_trace(self.device, tids[s], cq_id=0, blocking=False)
                ev_exec[s] = ttnn.record_event(self.device, 0)
                pending_idx[s] = idx

                if ev_exec[prev] is not None:
                    ttnn.wait_for_event(1, ev_exec[prev])
                    ttnn.copy_device_to_host_tensor(out_ts[prev], host_outs[prev], blocking=False, cq_id=1)
                    ev_d2h[prev] = ttnn.record_event(self.device, 1)
                    ev_exec[prev] = None

            for s in (0, 1):
                if ev_exec[s] is not None:
                    ttnn.wait_for_event(1, ev_exec[s])
                    ttnn.copy_device_to_host_tensor(out_ts[s], host_outs[s], blocking=False, cq_id=1)
                    ev_d2h[s] = ttnn.record_event(self.device, 1)
                    ev_exec[s] = None
            for s in (0, 1):
                if ev_d2h[s] is not None:
                    ttnn.event_synchronize(ev_d2h[s])
                    results[pending_idx[s]] = _unpack_dh(ttnn.to_torch(host_outs[s]))
            kept_xh.clear()
            return results

        if entry is None:
            if self._traces or self._traces_2cq:
                self.release_traces()
            t0 = self._prep_raw_bf16_torch(arrs[0], (h, w))
            xh0 = ttnn.Tensor(t0)
            img_dev = ttnn.allocate_tensor_on_device(
                ttnn.Shape([h, w]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            x_dev = ttnn.allocate_tensor_on_device(
                self._make_sharded_input_spec_8ch(ttnn.Shape([1, 1, hs * ws, 8]), 1, hs, ws), self.device
            )
            ttnn.copy_host_to_device_tensor(xh0, img_dev)
            out0, yh, yw = _run_4outer(img_dev, x_dev)
            ttnn.synchronize_device(self.device)
            arr16_0 = (bf16_torch_to_float32(ttnn.to_torch(out0)).reshape(n_total_chunks, n_tiles_per_chunk * 32)[:, : b_per_chunk * yh * yw].reshape(16, yh, yw) if use_cls_ext_dense else bf16_torch_to_float32(ttnn.to_torch(out0)).reshape(16, yh, yw))
            ttnn.deallocate(out0)
            results[0] = _scatter(arr16_0)
            start_idx = 1
            tid = ttnn.begin_trace_capture(self.device, cq_id=0)
            try:
                out_t, yh_t, yw_t = _run_4outer(img_dev, x_dev)
            finally:
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
            ttnn.synchronize_device(self.device)
            entry = (tid, img_dev, x_dev, out_t, yh_t, yw_t)
            self._traces[key] = entry

        if start_idx >= len(arrs):
            return results

        tid, img_dev, x_dev, out_t, yh, yw = entry
        n_rem = len(arrs) - start_idx
        out_shape_t = tuple(out_t.shape)
        out_cache = getattr(self, "_out_host_cache", None)
        if out_cache is None:
            out_cache = {}
            self._out_host_cache = out_cache
        host_outs = out_cache.get(("dh_raw", out_shape_t, n_rem))
        if host_outs is None:
            host_outs = [
                ttnn.from_torch(torch.empty(out_shape_t, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                for _ in range(n_rem)
            ]
            out_cache[("dh_raw", out_shape_t, n_rem)] = host_outs

        kept_xhs = []
        for slot_i, idx in enumerate(range(start_idx, len(arrs))):
            ti = self._prep_raw_bf16_torch(arrs[idx], (h, w))
            xh = ttnn.Tensor(ti)
            kept_xhs.append(xh)
            ttnn.copy_host_to_device_tensor(xh, img_dev)
            ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
            ttnn.copy_device_to_host_tensor(out_t, host_outs[slot_i], blocking=False)
        ttnn.synchronize_device(self.device)
        kept_xhs.clear()
        for slot_i, idx in enumerate(range(start_idx, len(arrs))):
            arr16 = (bf16_torch_to_float32(ttnn.to_torch(host_outs[slot_i])).reshape(n_total_chunks, n_tiles_per_chunk * 32)[:, : b_per_chunk * yh * yw].reshape(16, yh, yw) if use_cls_ext_dense else bf16_torch_to_float32(ttnn.to_torch(host_outs[slot_i])).reshape(16, yh, yw))
            results[idx] = _scatter(arr16)
        return results

    def score_micrograph(
        self,
        image: np.ndarray,
        *,
        mode: str = "dense",
        phase_batch: int = 2,
    ) -> np.ndarray:
        """Score a normalized 2D micrograph `(H, W)` on Blackhole.

        - `mode="dense"`: exact `model.fill()` output of shape `(H, W)` via
          hierarchical 2x2->2x2 polyphase decomposition (zero dilation=4/8 kernels).
        - `mode="strided"`: fast stride-4 score map of shape `(ceil(H/4), ceil(W/4))`.
        """
        return self.score_batch([image], mode=mode, phase_batch=phase_batch)[0]

    def score_batch(
        self,
        micrographs: Sequence[np.ndarray],
        *,
        mode: str = "strided",
        phase_batch: int = 2,
    ) -> list[np.ndarray]:
        """Score a batch of normalized 2D micrographs with pipelined host/device execution."""
        if not micrographs:
            return []
        if mode not in ("dense", "strided"):
            raise ValueError(f"Unknown Topaz mode {mode!r} (expected dense or strided)")

        arrs = [np.asarray(m, dtype=np.float32) for m in micrographs]
        for arr in arrs:
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D micrograph, got shape {arr.shape}")

        # Group by shape so all chunks in a group share one compiled trace
        by_shape: dict[tuple[int, int], list[int]] = {}
        for idx, arr in enumerate(arrs):
            by_shape.setdefault(arr.shape, []).append(idx)

        outputs: list[np.ndarray] = [None] * len(arrs)  # type: ignore[list-item]
        for (h, w), indices in by_shape.items():
            program_cache_for(self.device, "topaz", (mode, phase_batch, h, w), self.release_traces)
            if mode == "strided":
                exp_h = (h + 2 * RESNET8_PAD - RESNET8_RECEPTIVE_FIELD) // 4 + 1
                exp_w = (w + 2 * RESNET8_PAD - RESNET8_RECEPTIVE_FIELD) // 4 + 1
                two_tile = ((h + 2 * RESNET8_PAD) // 2) * ((w + 2 * RESNET8_PAD) // 2) > self._L1_FULL_MAX_PIXELS and h >= 512
                use_vert_split = (
                    two_tile
                    and self._trace_enabled
                    and (w * 2) % 32 == 0
                    and w >= 512
                    and 2 * self.units == 128
                )
                if use_vert_split:
                    w_mid = ((w + 1) // 2 + 3) // 4 * 4
                    tile_h = h + 2 * RESNET8_PAD
                    tile_w = w_mid + 2 * RESNET8_PAD
                    hs = (tile_h + (tile_h % 2)) // 2
                    ws = (tile_w + (tile_w % 2)) // 2
                    tile_exp_h = (tile_h - RESNET8_RECEPTIVE_FIELD) // 4 + 1
                    tile_exp_w = (tile_w - RESNET8_RECEPTIVE_FIELD) // 4 + 1
                    y_offs = (-RESNET8_PAD, -RESNET8_PAD)
                    x_offs = (-RESNET8_PAD, w_mid - RESNET8_PAD)
                    concat_axis = 1
                    n_tiles = 2
                elif two_tile:
                    h_mid = ((h + 1) // 2 + 3) // 4 * 4
                    tile_h = h_mid + 2 * RESNET8_PAD
                    tile_w = w + 2 * RESNET8_PAD
                    hs = (tile_h + (tile_h % 2)) // 2
                    ws = (tile_w + (tile_w % 2)) // 2
                    tile_exp_h = (tile_h - RESNET8_RECEPTIVE_FIELD) // 4 + 1
                    tile_exp_w = (tile_w - RESNET8_RECEPTIVE_FIELD) // 4 + 1
                    y_offs = (-RESNET8_PAD, h_mid - RESNET8_PAD)
                    x_offs = (-RESNET8_PAD, -RESNET8_PAD)
                    concat_axis = 0
                    n_tiles = 2
                else:
                    tile_h = h + 2 * RESNET8_PAD
                    tile_w = w + 2 * RESNET8_PAD
                    hs = (tile_h + (tile_h % 2)) // 2
                    ws = (tile_w + (tile_w % 2)) // 2
                    tile_exp_h = exp_h
                    tile_exp_w = exp_w
                    y_offs = (-RESNET8_PAD,)
                    x_offs = (-RESNET8_PAD,)
                    concat_axis = 0
                    n_tiles = 1
                use_sh8_st = (hs * ws) <= self._L1_FULL_MAX_PIXELS
                if use_sh8_st and self._trace_enabled and (w * 2) % 32 == 0 and h >= 64 and w >= 64:
                    group_arrs = [arrs[idx] for idx in indices]
                    group_outs = self._forward_strided_raw_pipelined(
                        group_arrs,
                        h,
                        w,
                        hs,
                        ws,
                        y_offs,
                        exp_h,
                        exp_w,
                        tile_exp_h,
                        tile_exp_w,
                        x_offs=x_offs,
                        concat_axis=concat_axis,
                    )
                    for idx, out_i in zip(indices, group_outs):
                        outputs[idx] = out_i
                    continue
                buf_cache = getattr(self, "_st_prep_buf_cache", None)
                if buf_cache is None:
                    buf_cache = {}
                    self._st_prep_buf_cache = buf_cache
                bkey = (hs, ws, use_sh8_st)
                buf_entry = buf_cache.get(bkey)
                if buf_entry is None:
                    if use_sh8_st:
                        buf_u16 = np.empty((1, 1, hs * ws, 8), dtype=np.uint16)
                        buf_t_w = torch.from_numpy(buf_u16).view(torch.bfloat16)
                    else:
                        wide = wide_row_major_shape((1, hs, ws, 4))
                        buf_u16 = np.empty((1, hs, ws, 4), dtype=np.uint16)
                        buf_t = torch.from_numpy(buf_u16).view(torch.bfloat16)
                        buf_t_w = buf_t.reshape(wide) if wide is not None else buf_t
                    buf_entry = (buf_u16, buf_t_w)
                    buf_cache[bkey] = buf_entry
                buf_u16, buf_t_w = buf_entry
                _prep_st_fn = topaz_prep_zero_padded_s2d_8ch_bf16_fast if use_sh8_st else topaz_prep_zero_padded_s2d_bf16_fast

                # Probe fast C helper on the very first tile; if supported, pipeline remaining preps lazily
                arr0 = arrs[indices[0]]
                if not arr0.flags["C_CONTIGUOUS"]:
                    arr0 = np.ascontiguousarray(arr0, dtype=np.float32)
                fast_st_ok = _prep_st_fn(arr0, y_offs[0], -RESNET8_PAD, hs, ws, buf_u16)
                if fast_st_ok:
                    t_list: list[Any] = [buf_t_w]
                    first = True
                    for idx in indices:
                        arr_c = arrs[idx]
                        if not arr_c.flags["C_CONTIGUOUS"]:
                            arr_c = np.ascontiguousarray(arr_c, dtype=np.float32)
                        for yo in y_offs:
                            if first:
                                first = False
                                continue
                            def _mk_prep(a=arr_c, y0=yo, fn=_prep_st_fn):
                                fn(a, y0, -RESNET8_PAD, hs, ws, buf_u16)
                                return buf_t_w
                            t_list.append(_mk_prep)
                    meta = [(exp_h, exp_w, n_tiles)] * len(indices)
                    preds = self._forward_prepped_strided_pipelined(t_list, 1, hs, ws, tile_exp_h, tile_exp_w)
                else:
                    all_chunks: list[np.ndarray] = []
                    meta = []
                    for idx in indices:
                        ch, eh_i, ew_i, nt_i = self._strided_chunks_for_image(arrs[idx])
                        all_chunks.extend(ch)
                        meta.append((eh_i, ew_i, nt_i))
                    preds = self._forward_chunks_pipelined(all_chunks)
                pos = 0
                for idx, (exp_h, exp_w, n_tiles) in zip(indices, meta):
                    if n_tiles == 1:
                        outputs[idx] = preds[pos][0, :exp_h, :exp_w]
                    else:
                        cat = np.concatenate([preds[pos][0], preds[pos + 1][0]], axis=0)
                        outputs[idx] = cat[:exp_h, :exp_w]
                    pos += n_tiles
            else:
                h4 = ((h + 3) // 4) * 4
                w4 = ((w + 3) // 4) * 4
                hs = (h4 + 69 + 1) // 2
                ws = (w4 + 69 + 1) // 2
                if (hs * ws) <= self._L1_FULL_MAX_PIXELS:
                    if self._trace_enabled and (w * 2) % 32 == 0 and h >= 64 and w >= 64:
                        group_arrs = [arrs[idx] for idx in indices]
                        group_outs = self._forward_dense_raw_pipelined(group_arrs, h, w, hs, ws, h4, w4)
                        for idx, out_i in zip(indices, group_outs):
                            outputs[idx] = out_i
                        continue
                    dh_cache = getattr(self, "_dh_prep_buf_cache", None)
                    if dh_cache is None:
                        dh_cache = {}
                        self._dh_prep_buf_cache = dh_cache
                    dkey = (hs, ws, True)
                    dh_entry = dh_cache.get(dkey)
                    if dh_entry is None:
                        dh_u16 = np.empty((1, 1, hs * ws, 8), dtype=np.uint16)
                        dh_t_w = torch.from_numpy(dh_u16).view(torch.bfloat16)
                        dh_entry = (dh_u16, dh_t_w)
                        dh_cache[dkey] = dh_entry
                    dh_u16, dh_t_w = dh_entry

                    arr0 = arrs[indices[0]]
                    if not arr0.flags["C_CONTIGUOUS"]:
                        arr0 = np.ascontiguousarray(arr0, dtype=np.float32)
                    fast_dh_ok = topaz_prep_zero_padded_s2d_8ch_bf16_fast(arr0, -RESNET8_PAD, -RESNET8_PAD, hs, ws, dh_u16)
                    if fast_dh_ok:
                        t_chunks: list[Any] = [dh_t_w]
                        first_dh = True
                        for idx in indices:
                            arr_c = arrs[idx]
                            if not arr_c.flags["C_CONTIGUOUS"]:
                                arr_c = np.ascontiguousarray(arr_c, dtype=np.float32)
                            for dy0 in (0, 1):
                                for dx0 in (0, 1):
                                    if first_dh:
                                        first_dh = False
                                        continue
                                    def _mk_dh(a=arr_c, y0=dy0 - RESNET8_PAD, x0=dx0 - RESNET8_PAD):
                                        topaz_prep_zero_padded_s2d_8ch_bf16_fast(a, y0, x0, hs, ws, dh_u16)
                                        return dh_t_w
                                    t_chunks.append(_mk_dh)
                    else:
                        t_chunks = []
                        for idx in indices:
                            t_chunks.extend(self._prep_dense_outer_bf16(arrs[idx], h4, w4, hs, ws))
                    preds = self._forward_dense_hier_pipelined(t_chunks, hs, ws, h4, w4)
                    outer_phases = ((0, 0), (0, 1), (1, 0), (1, 1))
                    sub_phases = ((0, 0), (0, 1), (1, 0), (1, 1))
                    for k, idx in enumerate(indices):
                        out = np.empty((h4, w4), dtype=np.float32)
                        for o_i, (dy0, dx0) in enumerate(outer_phases):
                            p_arr = preds[k * 4 + o_i]
                            qh, qw = h4 // 4, w4 // 4
                            cy_off = (p_arr.shape[1] - qh) // 2
                            cx_off = (p_arr.shape[2] - qw) // 2
                            for s_i, (sy, sx) in enumerate(sub_phases):
                                out[dy0 + 2 * sy :: 4, dx0 + 2 * sx :: 4] = p_arr[s_i, cy_off : cy_off + qh, cx_off : cx_off + qw]
                        outputs[idx] = out[:h, :w]
                else:
                    sub_h = h4 + 2 * RESNET8_PAD - 3
                    sub_w = w4 + 2 * RESNET8_PAD - 3
                    phases: list[tuple[int, int]] = [(dy, dx) for dy in range(4) for dx in range(4)]
                    bs = max(1, min(16, int(phase_batch)))
                    all_chunks = []
                    for idx in indices:
                        x_pad = np.pad(arrs[idx], ((RESNET8_PAD, RESNET8_PAD), (RESNET8_PAD, RESNET8_PAD)), mode="constant")
                        if h4 != h or w4 != w:
                            x_pad = np.pad(x_pad, ((0, h4 - h), (0, w4 - w)), mode="constant")
                        for start in range(0, 16, bs):
                            chunk_ph = phases[start : start + bs]
                            batch = np.stack(
                                [x_pad[dy : dy + sub_h, dx : dx + sub_w] for dy, dx in chunk_ph],
                                axis=0,
                            )[:, None, :, :]
                            all_chunks.append(batch)
                    preds = self._forward_chunks_pipelined(all_chunks)
                    n_per = (16 + bs - 1) // bs
                    for k, idx in enumerate(indices):
                        out = np.empty((h4, w4), dtype=np.float32)
                        for c_i, start in enumerate(range(0, 16, bs)):
                            p_arr = preds[k * n_per + c_i]
                            for j, (dy, dx) in enumerate(phases[start : start + bs]):
                                out[dy::4, dx::4] = p_arr[j]
                        outputs[idx] = out[:h, :w]

        return outputs

def _collect_micrographs(micrographs: str | Path) -> list[Path]:
    """Collect .mrc micrograph paths from a directory, single file, or RELION STAR file."""
    src = Path(micrographs)
    if src.is_dir():
        return sorted(p for p in src.glob("*.mrc") if not p.name.endswith("_PS.mrc"))
    if src.suffix.lower() == ".star":
        blocks = read_star(src)
        block = blocks.get("micrographs") or next(iter(blocks.values()), None)
        if block is None:
            return []
        paths: list[Path] = []
        for row in block.rows:
            rel = str(row.get("_rlnMicrographName", ""))
            if not rel:
                continue
            p = Path(rel)
            if p.is_file():
                paths.append(p)
                continue
            for root in (src.parent, src.parent.parent, src.parent.parent.parent):
                cand = root / p
                if cand.is_file():
                    paths.append(cand)
                    break
        return paths
    if src.is_file():
        return [src]
    return sorted(Path(p) for p in glob.glob(str(micrographs)))


@dataclass
class PickResult:
    num_micrographs: int
    total_particles: int
    scale: int
    radius: int
    threshold: float
    model_name: str
    mode: str
    backend: str
    out_dir: str
    coord_files: list[str]
    elapsed_s: float
    aiclk_mhz: dict[str, int | None] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_micrographs": self.num_micrographs,
            "total_particles": self.total_particles,
            "scale": self.scale,
            "radius": self.radius,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "mode": self.mode,
            "backend": self.backend,
            "out_dir": self.out_dir,
            "coord_files": self.coord_files,
            "elapsed_s": round(self.elapsed_s, 4),
            "micrographs_per_sec": round(self.num_micrographs / max(self.elapsed_s, 1e-6), 2),
            "aiclk_mhz": self.aiclk_mhz,
        }


def pick_micrographs(
    micrographs: str | Path,
    out_dir: str | Path,
    *,
    scale: int = 4,
    threshold: float = 0.0,
    radius: int = 8,
    model_name: str = "resnet8_u64",
    mode: str = "strided",
    backend: str = "ttnn",
    chip: int = 0,
    weights_path: str | Path | None = None,
    device: Any = None,
) -> PickResult:
    """Run Topaz ResNet8 particle picking on micrographs and write RELION coordinate STAR files."""
    paths = _collect_micrographs(micrographs)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not paths:
        raise FileNotFoundError(f"No .mrc micrographs found at {micrographs}")

    coord_stride = 4 if mode == "strided" else 1
    coord_scale = float(scale * coord_stride)
    nms_radius = max(1, int(round(radius / coord_stride)))

    coord_files: list[str] = []
    total_particles = 0
    aiclk_summary: dict[str, int | None] | None = None

    if backend == "torch":
        net = load_torch_topaz(model_name, weights_path)
        t0 = time.perf_counter()
        for mp in paths:
            img, _ = read_mrc(mp)
            down = normalize_micrograph(downsample_micrograph(img, scale=scale))
            with torch.no_grad():
                sm = net(torch.from_numpy(down)[None, None], mode=mode)[0, 0].numpy()
            xy, scores = nms_2d(sm, radius=nms_radius, threshold=threshold)
            xy_full = xy * coord_scale
            rows = [
                {
                    "_rlnCoordinateX": float(x),
                    "_rlnCoordinateY": float(y),
                    "_rlnAutopickFigureOfMerit": float(s),
                }
                for (x, y), s in zip(xy_full, scores)
            ]
            block = StarBlock(
                name="",
                columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                rows=rows,
            )
            cpath = write_star(out / f"{mp.stem}_topaz.star", [block])
            coord_files.append(str(cpath))
            total_particles += len(rows)
        elapsed_s = time.perf_counter() - t0
    elif backend == "ttnn":
        import ttnn

        owns_dev = device is None
        dev = open_device(chip, l1_small_size=DEFAULT_L1_SMALL_SIZE, trace_region_size=DEFAULT_TRACE_REGION_SIZE) if owns_dev else device
        try:
            engine = TTNNTopazPicker(dev, model_name=model_name, weights_path=weights_path)
            with AiclkSampler(chip) as clk:
                t0 = time.perf_counter()
                for mp in paths:
                    img, _ = read_mrc(mp)
                    down = normalize_micrograph(downsample_micrograph(img, scale=scale))
                    sm = engine.score_micrograph(down, mode=mode)
                    xy, scores = nms_2d(sm, radius=nms_radius, threshold=threshold)
                    xy_full = xy * coord_scale
                    rows = [
                        {
                            "_rlnCoordinateX": float(x),
                            "_rlnCoordinateY": float(y),
                            "_rlnAutopickFigureOfMerit": float(s),
                        }
                        for (x, y), s in zip(xy_full, scores)
                    ]
                    block = StarBlock(
                        name="",
                        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                        rows=rows,
                    )
                    cpath = write_star(out / f"{mp.stem}_topaz.star", [block])
                    coord_files.append(str(cpath))
                    total_particles += len(rows)
                ttnn.synchronize_device(dev)
                elapsed_s = time.perf_counter() - t0
            aiclk_summary = clk.summary
        finally:
            if owns_dev:
                ttnn.close_device(dev)
    else:
        raise ValueError(f"Unsupported backend: {backend!r} (expected ttnn or torch)")

    return PickResult(
        num_micrographs=len(paths),
        total_particles=total_particles,
        scale=scale,
        radius=radius,
        threshold=threshold,
        model_name=model_name,
        mode=mode,
        backend=backend,
        out_dir=str(out),
        coord_files=coord_files,
        elapsed_s=elapsed_s,
        aiclk_mhz=aiclk_summary,
    )


def run_cli(args: Any) -> int:
    """CLI entry point for `tt-cryo pick`."""
    micrographs = getattr(args, "micrographs", None) or getattr(args, "input", None)
    out = getattr(args, "out", None)
    scale = int(getattr(args, "scale", 4))
    threshold = float(getattr(args, "threshold", 0.0))
    radius = int(getattr(args, "radius", 8))
    model_name = str(getattr(args, "model", "resnet8_u64"))
    mode = str(getattr(args, "mode", "strided"))
    backend = str(getattr(args, "backend", "ttnn"))
    chip = int(getattr(args, "chip", 0))
    as_json = bool(getattr(args, "json", False))

    res = pick_micrographs(
        micrographs,
        out,
        scale=scale,
        threshold=threshold,
        radius=radius,
        model_name=model_name,
        mode=mode,
        backend=backend,
        chip=chip,
    )
    from tt_cryo.ax import EXIT_OK, emit_output

    payload = {"status": "ok", "stage": "pick", **res.to_dict()}
    emit_output(
        "pick",
        payload,
        as_json=as_json,
        text_lines=[
            f"Topaz ({model_name}, {mode}, {backend}): picked {res.total_particles} particles "
            f"across {res.num_micrographs} micrograph(s) in {res.elapsed_s:.2f} s "
            f"({res.num_micrographs / max(res.elapsed_s, 1e-6):.2f} micrographs/s)"
        ],
        exit_code=EXIT_OK,
        args=args,
    )
    return EXIT_OK
