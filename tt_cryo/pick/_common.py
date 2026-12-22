"""Shared weight caching, AICLK sampling, and ttnn 2D CNN helpers for tt_cryo.pick."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tt_cryo.primitives.device import aiclk, guard_concat, pin

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "tt-cryo" / "weights"
DEFAULT_L1_SMALL_SIZE = 131072
DEFAULT_TRACE_REGION_SIZE = 96 * 1024 * 1024
DEFAULT_NUM_COMMAND_QUEUES = 2
BATCH_PAD_MULTIPLE = 32

_DEVICE_MULTI_CQ: dict[int, bool] = {}


def open_device(
    chip: int = 0,
    *,
    l1_small_size: int = DEFAULT_L1_SMALL_SIZE,
    trace_region_size: int = DEFAULT_TRACE_REGION_SIZE,
    num_command_queues: int = DEFAULT_NUM_COMMAND_QUEUES,
) -> Any:
    """Open a single Blackhole chip configured for pick/denoise/rank (2-CQ by default)."""
    pin(chip)
    import ttnn

    guard_concat(ttnn)
    kw: dict[str, Any] = {}
    if l1_small_size > 0:
        kw["l1_small_size"] = l1_small_size
    if trace_region_size > 0:
        kw["trace_region_size"] = trace_region_size
    if num_command_queues > 0:
        kw["num_command_queues"] = int(num_command_queues)
    dev = ttnn.open_device(device_id=0, **kw)
    _DEVICE_MULTI_CQ[id(dev)] = int(num_command_queues) >= 2
    return dev


def has_multi_cq(device: Any) -> bool:
    """Return True if `device` was opened with >= 2 hardware command queues."""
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


def clear_multi_cq_cache(device: Any | None = None) -> None:
    """Clear cached 2-CQ probe state (call after closing a device if reusing the process)."""
    if device is None:
        _DEVICE_MULTI_CQ.clear()
    else:
        _DEVICE_MULTI_CQ.pop(id(device), None)


def cache_root() -> Path:
    env = os.environ.get("TT_CRYO_WEIGHTS_DIR")
    if env:
        return Path(env)
    cache_env = os.environ.get("TT_CRYO_CACHE_DIR")
    if cache_env:
        return Path(cache_env) / "weights"
    return DEFAULT_CACHE_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_weight(
    url: str,
    rel_path: str,
    *,
    sha256: str | None = None,
    gunzip: bool = False,
) -> Path:
    """Return a cached local weight file, downloading it on first use."""
    dest = cache_root() / rel_path
    if dest.is_file() and dest.stat().st_size > 0:
        if sha256 is not None and not gunzip:
            got = sha256_file(dest)
            if not got.startswith(sha256):
                raise RuntimeError(
                    f"Cached weight checksum mismatch for {dest}: expected {sha256}, got {got}. "
                    f"Delete {dest} to re-download."
                )
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    dl_path = dest.with_suffix(dest.suffix + ".gz.tmp") if gunzip else tmp

    try:
        urllib.request.urlretrieve(url, dl_path)
    except (urllib.error.URLError, OSError) as exc:
        dl_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download model weights from {url}: {exc}. "
            f"For offline hosts, place the weight file at {dest} or set TT_CRYO_CACHE_DIR."
        ) from exc
    if sha256 is not None:
        got = sha256_file(dl_path)
        if not got.startswith(sha256):
            dl_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Weight checksum mismatch for {url}: expected {sha256}, got {got}"
            )

    if gunzip:
        with gzip.open(dl_path, "rb") as f_in, tmp.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        dl_path.unlink(missing_ok=True)

    tmp.replace(dest)
    return dest


def pad_multiple(n: int, multiple: int = BATCH_PAD_MULTIPLE) -> int:
    """Round a positive integer up to a multiple of `multiple`."""
    if n <= 0:
        return multiple
    rem = n % multiple
    return n if rem == 0 else n + (multiple - rem)


def pad_batch_array(arr: np.ndarray, multiple: int = BATCH_PAD_MULTIPLE) -> tuple[np.ndarray, int]:
    """Pad axis 0 of `arr` to a multiple of `multiple` using zeros. Returns (padded, orig_n)."""
    orig_n = int(arr.shape[0])
    target = pad_multiple(orig_n, multiple)
    if target == orig_n:
        return arr, orig_n
    pad_spec = [(0, target - orig_n)] + [(0, 0)] * (arr.ndim - 1)
    return np.pad(arr, pad_spec, mode="constant"), orig_n


def compute_pcc(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation coefficient between two arrays (float64)."""
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if af.size == 0 or af.size != bf.size:
        return 0.0
    a0 = af - af.mean()
    b0 = bf - bf.mean()
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(a0, b0) / denom)


def space_to_depth_2x2(x: np.ndarray) -> np.ndarray:
    """Exact 2x2 space-to-depth on NCHW `(N, 1, H, W)` -> `(N, 4, H//2, W//2)`.

    Channel order: `(y%2=0,x%2=0), (y%2=0,x%2=1), (y%2=1,x%2=0), (y%2=1,x%2=1)`.
    """
    n, c, h, w = x.shape
    if c != 1:
        raise ValueError(f"Expected Cin=1, got {c}")
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    x = x[:, :, :h2, :w2]
    return np.concatenate(
        [
            x[:, :, 0::2, 0::2],
            x[:, :, 0::2, 1::2],
            x[:, :, 1::2, 0::2],
            x[:, :, 1::2, 1::2],
        ],
        axis=1,
    )


def space_to_depth_2x2_nhwc(x: np.ndarray) -> np.ndarray:
    """Exact 2x2 space-to-depth on NCHW `(N, 1, H, W)` -> NHWC `(N, H//2, W//2, 4)`."""
    n, c, h, w = x.shape
    if c != 1:
        raise ValueError(f"Expected Cin=1, got {c}")
    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    view = x[:, 0, :h2, :w2].reshape(n, h2 // 2, 2, w2 // 2, 2)
    return np.ascontiguousarray(view.transpose(0, 1, 3, 2, 4).reshape(n, h2 // 2, w2 // 2, 4))


def fold_stride2_conv_weights_2x2(weight: torch.Tensor) -> torch.Tensor:
    """Fold a `(Cout, 1, kH, kW)` stride-2 conv into an exact `(Cout, 4, kH2, kW2)` stride-1 conv.

    With `kH2 = (kH + 1) // 2` and `kW2 = (kW + 1) // 2`, applying this weight with
    `stride=1` to `space_to_depth_2x2(x)` is algebraically identical to applying
    `weight` with `stride=2` to `x` (when `x` has even H, W >= kH, kW and zero-padded odd tail).
    """
    cout, cin, kh, kw = weight.shape
    if cin != 1:
        raise ValueError(f"Expected Cin=1, got {cin}")
    kh2 = (kh + 1) // 2
    kw2 = (kw + 1) // 2
    out = torch.zeros((cout, 4, kh2, kw2), dtype=weight.dtype)
    for py in range(2):
        for px in range(2):
            sub = weight[:, 0, py::2, px::2]
            out[:, py * 2 + px, : sub.shape[1], : sub.shape[2]] = sub
    return out


class AiclkSampler:
    """Sample sysfs AICLK (MHz) in a background thread DURING timed device runs."""

    def __init__(self, chip: int, interval_s: float = 0.02) -> None:
        self.chip = chip
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(aiclk(self.chip))
            except OSError:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "AiclkSampler":
        try:
            self.samples.append(aiclk(self.chip))
        except OSError:
            pass
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        try:
            self.samples.append(aiclk(self.chip))
        except OSError:
            pass

    @property
    def summary(self) -> dict[str, int | None]:
        if not self.samples:
            return {"min_mhz": None, "max_mhz": None, "median_mhz": None, "n_samples": 0}
        s = sorted(self.samples)
        return {
            "min_mhz": s[0],
            "max_mhz": s[-1],
            "median_mhz": s[len(s) // 2],
            "n_samples": len(s),
        }


def make_compute_config(
    device: Any,
    *,
    math_fidelity: str = "HiFi4",
    fp32_dest_acc_en: bool = True,
) -> Any:
    """Standard compute config for high-PCC Blackhole CNNs."""
    import ttnn

    fid = getattr(ttnn.MathFidelity, math_fidelity)
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fid,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=True,
    )


@dataclass
class TTNNConv2dOp:
    """Cached-weight ttnn.conv2d wrapper for NHWC activations."""

    weight_host: Any
    bias_host: Any
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, int]
    stride: tuple[int, int] = (1, 1)
    padding: tuple[int, int] | tuple[int, int, int, int] = (0, 0)
    dilation: tuple[int, int] = (1, 1)
    activation: str | None = None  # None, "relu", or "leaky_relu"
    leaky_relu_slope: float = 0.1
    output_layout: str | None = None  # None (TILE) or "row_major"
    weights_dtype: str = "bfloat16"  # "bfloat16" or "bfloat8_b"
    output_dtype: str = "bfloat16"  # "bfloat16" or "bfloat8_b"
    l1_full: bool = False
    shard_layout: str | None = None  # None, "height", or "block"
    deallocate_activation: bool = False
    reshard_if_not_optimal: bool = False
    reallocate_halo_output: bool = False
    act_block_h_override: int = 0
    enable_weights_double_buffer: bool = False
    enable_act_double_buffer: bool = False
    dram_min_slices: int = 0
    dram_slice_pixels: int = 0
    force_split_reader: bool = False
    core_grid: Any = None

    def __post_init__(self) -> None:
        self._prepared: dict[tuple[int, int, int], tuple[Any, Any]] = {}

    @classmethod
    def from_torch(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] | tuple[int, int, int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        activation: str | None = None,
        leaky_relu_slope: float = 0.1,
        output_layout: str | None = None,
        weights_dtype: str = "bfloat16",
        output_dtype: str = "bfloat16",
        l1_full: bool = False,
        shard_layout: str | None = None,
        deallocate_activation: bool = False,
        reshard_if_not_optimal: bool = False,
        reallocate_halo_output: bool = False,
        act_block_h_override: int = 0,
        enable_weights_double_buffer: bool = False,
        enable_act_double_buffer: bool = False,
        dram_min_slices: int = 0,
        dram_slice_pixels: int = 0,
        force_split_reader: bool = False,
        core_grid: Any = None,
    ) -> "TTNNConv2dOp":
        import ttnn

        cout, cin, kh, kw = weight.shape
        s = (stride, stride) if isinstance(stride, int) else tuple(stride)
        p = (padding, padding) if isinstance(padding, int) else tuple(padding)
        d = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
        w_tt = ttnn.from_torch(weight.detach().float().contiguous(), dtype=ttnn.bfloat16)
        b_tt = (
            ttnn.from_torch(
                bias.detach().float().contiguous().reshape(1, 1, 1, cout),
                dtype=ttnn.bfloat16,
            )
            if bias is not None
            else None
        )
        return cls(
            weight_host=w_tt,
            bias_host=b_tt,
            in_channels=cin,
            out_channels=cout,
            kernel_size=(kh, kw),
            stride=s,
            padding=p,
            dilation=d,
            activation=activation,
            leaky_relu_slope=leaky_relu_slope,
            output_layout=output_layout,
            weights_dtype=weights_dtype,
            output_dtype=output_dtype,
            l1_full=l1_full,
            shard_layout=shard_layout,
            deallocate_activation=deallocate_activation,
            reshard_if_not_optimal=reshard_if_not_optimal,
            reallocate_halo_output=reallocate_halo_output,
            act_block_h_override=act_block_h_override,
            enable_weights_double_buffer=enable_weights_double_buffer,
            enable_act_double_buffer=enable_act_double_buffer,
            dram_min_slices=dram_min_slices,
            dram_slice_pixels=dram_slice_pixels,
            force_split_reader=force_split_reader,
            core_grid=core_grid,
        )

    def __call__(
        self,
        x: Any,
        device: Any,
        compute_config: Any,
        batch_size: int,
        input_height: int,
        input_width: int,
    ) -> tuple[Any, int, int]:
        import ttnn

        act_cfg = None
        if self.activation == "relu":
            act_cfg = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
        elif self.activation == "leaky_relu":
            act_cfg = ttnn.UnaryWithParam(ttnn.UnaryOpType.LEAKY_RELU, float(self.leaky_relu_slope))
        if self.weights_dtype == "bfloat8_b":
            w_dt = ttnn.bfloat8_b
        elif self.weights_dtype == "bfloat4_b":
            w_dt = ttnn.bfloat4_b
        else:
            w_dt = ttnn.bfloat16
        out_dt = ttnn.bfloat8_b if self.output_dtype == "bfloat8_b" else ttnn.bfloat16
        cfg_kw: dict[str, Any] = {
            "weights_dtype": w_dt,
            "activation": act_cfg,
            "deallocate_activation": self.deallocate_activation,
        }
        if self.output_layout == "row_major":
            cfg_kw["output_layout"] = ttnn.ROW_MAJOR_LAYOUT
        if self.shard_layout == "height":
            cfg_kw["shard_layout"] = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        elif self.shard_layout == "block":
            cfg_kw["shard_layout"] = ttnn.TensorMemoryLayout.BLOCK_SHARDED
        elif self.shard_layout == "width":
            cfg_kw["shard_layout"] = ttnn.TensorMemoryLayout.WIDTH_SHARDED
        if self.reshard_if_not_optimal:
            cfg_kw["reshard_if_not_optimal"] = True
        if self.reallocate_halo_output:
            cfg_kw["reallocate_halo_output"] = True
        if self.act_block_h_override > 0:
            cfg_kw["act_block_h_override"] = self.act_block_h_override
        if self.enable_weights_double_buffer:
            cfg_kw["enable_weights_double_buffer"] = True
        if self.enable_act_double_buffer:
            cfg_kw["enable_act_double_buffer"] = True
        if self.force_split_reader:
            cfg_kw["force_split_reader"] = True
        if self.core_grid is not None:
            cfg_kw["override_sharding_config"] = True
            cfg_kw["core_grid"] = self.core_grid
        conv_cfg = ttnn.Conv2dConfig(**cfg_kw)
        extra_kw: dict[str, Any] = {}
        if self.l1_full:
            extra_kw["slice_config"] = ttnn.Conv2dL1FullSliceConfig
        elif self.dram_slice_pixels > 0 and input_height >= 256:
            n_sl = max(2, (batch_size * input_height * input_width + self.dram_slice_pixels - 1) // self.dram_slice_pixels)
            extra_kw["slice_config"] = ttnn.Conv2dSliceConfig(
                slice_type=ttnn.Conv2dDRAMSliceHeight,
                num_slices=n_sl,
            )
        elif self.dram_min_slices != 0 and input_height >= 256:
            n_sl = max(2, (batch_size * input_height * input_width * max(self.in_channels, 48)) // (48 * 49152)) if self.dram_min_slices < 0 else self.dram_min_slices
            extra_kw["slice_config"] = ttnn.Conv2dSliceConfig(
                slice_type=ttnn.Conv2dDRAMSliceHeight,
                num_slices=n_sl,
            )

        shape_key = (batch_size, input_height, input_width)
        cached = self._prepared.get(shape_key)
        if cached is not None:
            wd, bd = cached
            out, [oh, ow] = ttnn.conv2d(
                input_tensor=x,
                weight_tensor=wd,
                bias_tensor=bd,
                in_channels=self.in_channels,
                out_channels=self.out_channels,
                device=device,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                batch_size=batch_size,
                input_height=input_height,
                input_width=input_width,
                conv_config=conv_cfg,
                compute_config=compute_config,
                return_output_dim=True,
                dtype=out_dt,
                **extra_kw,
            )
            return out, int(oh), int(ow)

        out, [oh, ow], [wd, bd] = ttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.weight_host,
            bias_tensor=self.bias_host,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            device=device,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            batch_size=batch_size,
            input_height=input_height,
            input_width=input_width,
            conv_config=conv_cfg,
            compute_config=compute_config,
            return_output_dim=True,
            return_weights_and_bias=True,
            dtype=out_dt,
            **extra_kw,
        )
        self._prepared[shape_key] = (wd, bd)
        return out, int(oh), int(ow)


def float32_to_bf16_torch(arr: np.ndarray) -> torch.Tensor:
    """Convert float32 ndarray to torch.bfloat16 (bit-exact RNE) without OpenMP thread-pool spin."""
    buf = np.array(arr, dtype=np.float32, copy=True, order="C")
    u32 = buf.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u32 += np.uint32(0x7FFF)
    u32 += lsb
    u16 = np.ascontiguousarray(buf.view(np.uint16).reshape(-1, 2)[:, 1]).reshape(buf.shape)
    return torch.from_numpy(u16).view(torch.bfloat16)


def bf16_torch_to_float32(t: torch.Tensor) -> np.ndarray:
    """Convert torch.bfloat16 tensor to float32 ndarray without PyTorch OpenMP thread-pool spin."""
    if t.dtype == torch.bfloat16:
        u16 = t.contiguous().view(torch.uint16).numpy()
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return t.float().numpy()
