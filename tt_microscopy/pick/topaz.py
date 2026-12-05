"""Topaz ResNet8 particle picking on Tenstorrent Blackhole.

Commercial-safe standalone inference port of Topaz ResNet8 (`resnet8_u64` / `resnet8_u32`,
GPL-3.0 upstream weights from tbepler/topaz). Avoids the 4096x4096 Cin=1 tile-padding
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
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tt_microscopy.io.mrc import read_mrc
from tt_microscopy.io.star import StarBlock, read_star, write_star
from tt_microscopy.pick._common import (
    DEFAULT_L1_SMALL_SIZE,
    DEFAULT_TRACE_REGION_SIZE,
    bf16_torch_to_float32,
    float32_to_bf16_torch,
    AiclkSampler,
    TTNNConv2dOp,
    ensure_weight,
    fold_stride2_conv_weights_2x2,
    make_compute_config,
    space_to_depth_2x2,
    space_to_depth_2x2_nhwc,
)
from tt_microscopy.primitives.device import (
    from_device_row_major_wide,
    open_device,
    to_device_row_major_wide,
    wide_row_major_shape,
)

TOPAZ_MODELS: dict[str, tuple[str, int]] = {
    "resnet8_u64": (
        "https://raw.githubusercontent.com/tbepler/topaz/master/topaz/pretrained/detector/resnet8_u64.sav",
        64,
    ),
    "resnet8_u32": (
        "https://raw.githubusercontent.com/tbepler/topaz/master/topaz/pretrained/detector/resnet8_u32.sav",
        32,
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
    url, units = TOPAZ_MODELS[model_name]
    path = (
        Path(weights_path)
        if weights_path is not None
        else ensure_weight(url, f"topaz/{model_name}.sav")
    )
    sd = torch.load(path, map_location="cpu", weights_only=False)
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


class TTNNTopazPicker:
    """Blackhole ttnn execution engine for Topaz ResNet8 with 2x2 space-to-depth conv0."""

    def __init__(
        self,
        device: Any,
        model_name: str = "resnet8_u64",
        weights_path: str | Path | None = None,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> None:
        self.device = device
        self.model_name = model_name
        self._trace_enabled: bool = True
        self._traces: dict[tuple[int, int, int], tuple[int, Any, Any, int, int]] = {}
        self.compute_config = make_compute_config(device)
        if state_dict is not None:
            sd = state_dict
            self.units = int(sd["features.features.0.conv.weight"].shape[0])
        else:
            sd, self.units = load_topaz_state_dict(model_name, weights_path)

        # Exact 2x2 space-to-depth fold on conv0: (u, 1, 7, 7, s=2) -> (u, 4, 4, 4, s=1)
        w0_folded = fold_stride2_conv_weights_2x2(sd["features.features.0.conv.weight"])
        self.conv0_s2d = TTNNConv2dOp.from_torch(
            w0_folded,
            sd["features.features.0.conv.bias"],
            stride=1,
            padding=0,
            activation="relu",
        )
        self.res1_conv0 = TTNNConv2dOp.from_torch(
            sd["features.features.1.conv0.weight"],
            sd["features.features.1.conv0.bias"],
            stride=1,
            padding=0,
            dilation=1,
            activation="relu",
        )
        self.res1_conv1 = TTNNConv2dOp.from_torch(
            sd["features.features.1.conv1.weight"],
            sd["features.features.1.conv1.bias"],
            stride=1,
            padding=0,
            dilation=2,
            activation=None,
        )
        self.res2_conv0 = TTNNConv2dOp.from_torch(
            sd["features.features.2.conv0.weight"],
            sd["features.features.2.conv0.bias"],
            stride=1,
            padding=0,
            dilation=1,
            activation="relu",
        )
        self.res2_conv1 = TTNNConv2dOp.from_torch(
            sd["features.features.2.conv1.weight"],
            sd["features.features.2.conv1.bias"],
            stride=2,
            padding=0,
            dilation=2,
            activation=None,
        )
        self.res2_proj = TTNNConv2dOp.from_torch(
            sd["features.features.2.proj.weight"],
            None,
            stride=2,
            padding=0,
            dilation=1,
            activation=None,
        )
        self.res3_conv0 = TTNNConv2dOp.from_torch(
            sd["features.features.3.conv0.weight"],
            sd["features.features.3.conv0.bias"],
            stride=1,
            padding=0,
            dilation=1,
            activation="relu",
        )
        self.res3_conv1 = TTNNConv2dOp.from_torch(
            sd["features.features.3.conv1.weight"],
            sd["features.features.3.conv1.bias"],
            stride=1,
            padding=0,
            dilation=2,
            activation=None,
        )
        self.conv4 = TTNNConv2dOp.from_torch(
            sd["features.features.4.conv.weight"],
            sd["features.features.4.conv.bias"],
            stride=1,
            padding=0,
            dilation=1,
            activation="relu",
        )
        self.classifier = TTNNConv2dOp.from_torch(
            sd["classifier.weight"],
            sd["classifier.bias"],
            stride=1,
            padding=0,
            dilation=1,
            activation=None,
        )

    @staticmethod
    def _crop_border_nhwc(x: Any, b: int, h: int, w: int, c: int, edge: int) -> tuple[Any, int, int]:
        import ttnn

        rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        rm = ttnn.reshape(rm, (b, h, w, c))
        cropped = ttnn.slice(rm, [0, edge, edge, 0], [b, h - edge, w - edge, c])
        ch = h - 2 * edge
        cw = w - 2 * edge
        return cropped, ch, cw

    def release_traces(self) -> None:
        import ttnn

        for tid, *_ in self._traces.values():
            try:
                ttnn.release_trace(self.device, tid)
            except Exception:
                pass
        self._traces.clear()

    def _run_strided_graph(self, x: Any, b: int, hs: int, ws: int) -> tuple[Any, int, int]:
        import ttnn

        u = self.units
        relu_act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]

        # conv0 via space-to-depth
        h, hh, hw = self.conv0_s2d(x, self.device, self.compute_config, b, hs, ws)

        # res1
        r, rh, rw = self.res1_conv0(h, self.device, self.compute_config, b, hh, hw)
        r, rh, rw = self.res1_conv1(r, self.device, self.compute_config, b, rh, rw)
        skip, sh, sw = self._crop_border_nhwc(h, b, hh, hw, u, 3)
        skip = ttnn.to_layout(ttnn.reshape(skip, (1, 1, b * sh * sw, u)), ttnn.TILE_LAYOUT)
        h = ttnn.add(r, skip, activations=relu_act)
        hh, hw = rh, rw

        # res2 (stride=2 + 1x1 proj)
        r, rh, rw = self.res2_conv0(h, self.device, self.compute_config, b, hh, hw)
        r, rh, rw = self.res2_conv1(r, self.device, self.compute_config, b, rh, rw)
        skip, sh, sw = self._crop_border_nhwc(h, b, hh, hw, u, 3)
        p, ph, pw = self.res2_proj(skip, self.device, self.compute_config, b, sh, sw)
        h = ttnn.add(r, p, activations=relu_act)
        hh, hw = rh, rw

        # res3
        r, rh, rw = self.res3_conv0(h, self.device, self.compute_config, b, hh, hw)
        r, rh, rw = self.res3_conv1(r, self.device, self.compute_config, b, rh, rw)
        skip, sh, sw = self._crop_border_nhwc(h, b, hh, hw, 2 * u, 3)
        skip = ttnn.to_layout(ttnn.reshape(skip, (1, 1, b * sh * sw, 2 * u)), ttnn.TILE_LAYOUT)
        h = ttnn.add(r, skip, activations=relu_act)
        hh, hw = rh, rw

        # conv4 + classifier
        h, hh, hw = self.conv4(h, self.device, self.compute_config, b, hh, hw)
        y, yh, yw = self.classifier(h, self.device, self.compute_config, b, hh, hw)
        return ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT), yh, yw

    def _forward_strided_batch(self, x_nchw: np.ndarray) -> np.ndarray:
        """Run unfilled stride-4 ResNet8 on an `(B, 1, H, W)` batch via 2x2 space-to-depth."""
        import ttnn

        b, _, h_in, w_in = x_nchw.shape
        # Pad 1 trailing pixel if odd so 2x2 space-to-depth keeps all odd indices covered by k=7
        pad_h = h_in % 2
        pad_w = w_in % 2
        if pad_h or pad_w:
            x_nchw = np.pad(x_nchw, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="constant")
        # Exact 2x2 space-to-depth directly to NHWC (B, H//2, W//2, 4)
        x_nhwc = space_to_depth_2x2_nhwc(np.asarray(x_nchw, dtype=np.float32))
        hs, ws = int(x_nhwc.shape[1]), int(x_nhwc.shape[2])

        key = (b, hs, ws)
        wide = wide_row_major_shape((b, hs, ws, 4))
        t_host = float32_to_bf16_torch(x_nhwc)
        t_in = t_host.reshape(wide).contiguous() if wide is not None else t_host.contiguous()
        exp_h = (h_in - RESNET8_RECEPTIVE_FIELD) // 4 + 1
        exp_w = (w_in - RESNET8_RECEPTIVE_FIELD) // 4 + 1

        if self._trace_enabled:
            entry = self._traces.get(key)
            if entry is not None:
                tid, x_dev, out_w, yh, yw = entry
                xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
                ttnn.copy_host_to_device_tensor(xh, x_dev)
                ttnn.execute_trace(self.device, tid, cq_id=0, blocking=False)
                out = bf16_torch_to_float32(ttnn.to_torch(out_w)).reshape(b, yh, yw)
                return out[:, :exp_h, :exp_w]

            xh = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            x_dev = ttnn.allocate_tensor_on_device(xh.spec, self.device)
            ttnn.copy_host_to_device_tensor(xh, x_dev)
            x_4d = ttnn.reshape(x_dev, (b, hs, ws, 4)) if wide is not None else x_dev
            y_rm, yh, yw = self._run_strided_graph(x_4d, b, hs, ws)
            out_wide = wide_row_major_shape((b, yh, yw, 1))
            out_w = ttnn.reshape(y_rm, out_wide) if out_wide is not None else y_rm
            ttnn.synchronize_device(self.device)
            out = bf16_torch_to_float32(ttnn.to_torch(out_w)).reshape(b, yh, yw)
            try:
                tid = ttnn.begin_trace_capture(self.device, cq_id=0)
                x_4d_t = ttnn.reshape(x_dev, (b, hs, ws, 4)) if wide is not None else x_dev
                y_rm_t, yh_t, yw_t = self._run_strided_graph(x_4d_t, b, hs, ws)
                out_w_t = ttnn.reshape(y_rm_t, out_wide) if out_wide is not None else y_rm_t
                ttnn.end_trace_capture(self.device, tid, cq_id=0)
                ttnn.synchronize_device(self.device)
                self._traces[key] = (tid, x_dev, out_w_t, yh_t, yw_t)
            except RuntimeError:
                self._trace_enabled = False
            return out[:, :exp_h, :exp_w]

        x = to_device_row_major_wide(t_host, self.device, target_shape=(b, hs, ws, 4))
        y_rm, yh, yw = self._run_strided_graph(x, b, hs, ws)
        out = bf16_torch_to_float32(from_device_row_major_wide(y_rm, target_shape=(b, yh, yw)))
        return out[:, :exp_h, :exp_w]

    def score_micrograph(
        self,
        image: np.ndarray,
        *,
        mode: str = "dense",
        phase_batch: int = 4,
    ) -> np.ndarray:
        """Score a normalized 2D micrograph `(H, W)` on Blackhole.

        - `mode="dense"`: exact `model.fill()` output of shape `(H, W)` via 4x4 polyphase
          decomposition (zero dilation=4/8 kernels).
        - `mode="strided"`: fast stride-4 score map of shape `(ceil(H/4), ceil(W/4))`.
        """
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D micrograph, got shape {arr.shape}")
        h, w = arr.shape
        x_pad = np.pad(arr, ((RESNET8_PAD, RESNET8_PAD), (RESNET8_PAD, RESNET8_PAD)), mode="constant")

        if mode == "strided":
            return self._forward_strided_batch(x_pad[None, None, :, :])[0]

        if mode != "dense":
            raise ValueError(f"Unknown Topaz mode {mode!r} (expected dense or strided)")

        # Pad to multiple of 4 so all 16 polyphase slices have identical shape for clean batching
        h4 = ((h + 3) // 4) * 4
        w4 = ((w + 3) // 4) * 4
        if h4 != h or w4 != w:
            x_pad = np.pad(x_pad, ((0, h4 - h), (0, w4 - w)), mode="constant")

        sub_h = h4 + 2 * RESNET8_PAD - 3
        sub_w = w4 + 2 * RESNET8_PAD - 3
        phases: list[tuple[int, int]] = [(dy, dx) for dy in range(4) for dx in range(4)]
        out = np.empty((h4, w4), dtype=np.float32)

        bs = max(1, min(16, int(phase_batch)))
        for start in range(0, 16, bs):
            chunk = phases[start : start + bs]
            batch = np.stack(
                [x_pad[dy : dy + sub_h, dx : dx + sub_w] for dy, dx in chunk],
                axis=0,
            )[:, None, :, :]
            preds = self._forward_strided_batch(batch)
            for idx, (dy, dx) in enumerate(chunk):
                out[dy::4, dx::4] = preds[idx]
        return out[:h, :w]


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
    """CLI entry point for `tt-microscopy pick`."""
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
    payload = {"status": "ok", "stage": "pick", **res.to_dict()}
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Topaz ({model_name}, {mode}, {backend}): picked {res.total_particles} particles "
            f"across {res.num_micrographs} micrograph(s) in {res.elapsed_s:.2f} s "
            f"({res.num_micrographs / max(res.elapsed_s, 1e-6):.2f} micrographs/s)"
        )
    return 0
