"""Commercial-safe cryo-EM movie motion correction (Blackhole, CPU, and RELION).

Provides two layers:
1. ``MotionCor3Engine`` / ``correct_movie``: a clean, MIT-licensed patch-based
   movie motion correction implementation (global iterative alignment, 5x5 local
   patch 2D polynomial motion model, Grant & Grigorieff 2015 dose weighting,
   Fourier cropping/binning) accelerated by ``FFT2DFP32`` on Tenstorrent
   Blackhole (or host CPU fallback).
2. ``build_motioncorr_command`` / ``run_motioncorr``: preserves the existing
   RELION ``--use_own`` host-CPU wrapper while routing ``backend="blackhole"``
   or ``backend="cpu"`` through ``MotionCor3Engine``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from tt_microscopy.io.eer import load_gain_ref, read_eer, read_eer_header
from tt_microscopy.io.mrc import read_mrc, write_mrc
from tt_microscopy.io.star import StarBlock, read_star, write_star
from tt_microscopy.primitives.fft2d_fp32 import FFT2DFP32, factor_length, find_subpixel_peak


@dataclass
class MotionCorrConfig:
    """Configuration for Blackhole / CPU patch-based movie motion correction."""

    patch_x: int = 5
    patch_y: int = 5
    bfactor: float = 150.0
    max_iter: int = 7
    tol_px: float = 0.5
    xcf_bin: int = 2
    bin_factor: int = 1
    pixel_size_angstrom: float = 1.0
    voltage_kv: float = 300.0
    dose_per_frame: float | None = None
    search_window: int = 128
    backend: str = "blackhole"  # "blackhole" | "cpu"
    device_id: int = 0
    eer_grouping: int | None = None
    eer_threads: int = 4
    align_precision: str = "fp32"  # "fp32" (accurate on low-SNR EER) | "fast"


@dataclass
class MotionCorrResult:
    """Outputs and diagnostics from correcting one cryo-EM movie."""

    sum_unweighted: np.ndarray
    sum_dose_weighted: np.ndarray | None
    global_shifts: np.ndarray  # (T, 2) float64, (dx, dy) in input pixels
    patch_shifts: np.ndarray | None  # (patch_y, patch_x, T, 2) float64
    patch_coeffs: np.ndarray | None  # (T, 2, 6) float64: [dx_poly, dy_poly]
    total_motion_px: float
    early_motion_px: float
    late_motion_px: float
    elapsed_s: float
    backend: str
    aiclk_mhz: float | None = None


def critical_dose_curve(freq_inv_angstrom: np.ndarray, voltage_kv: float = 300.0) -> np.ndarray:
    """Grant & Grigorieff (2015) critical electron dose N_e(k) in e-/A^2."""
    k = np.maximum(np.asarray(freq_inv_angstrom, dtype=np.float64), 1e-6)
    ne_300 = 0.245 * np.power(k, -1.665) + 2.81
    scale = 0.8 if voltage_kv <= 220.0 else 1.0
    return (ne_300 * scale).astype(np.float32)


def dose_weight_filter(
    h: int,
    w: int,
    n_frames: int,
    dose_per_frame: float,
    pixel_size_angstrom: float,
    voltage_kv: float = 300.0,
) -> np.ndarray:
    """Compute normalized per-frame RFFT2 dose weights of shape ``(T, H, W//2+1)``."""
    fy = np.fft.fftfreq(h, d=pixel_size_angstrom).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w, d=pixel_size_angstrom).astype(np.float32)[None, :]
    freq = np.sqrt(fx * fx + fy * fy)
    ne = critical_dose_curve(freq, voltage_kv=voltage_kv)

    # Cumulative dose at end of each frame t = 1..T
    doses = (np.arange(1, n_frames + 1, dtype=np.float32) * float(dose_per_frame))[:, None, None]
    weights = np.exp(-doses / (2.0 * ne[None, :, :])).astype(np.float32)
    # Preserve DC component unweighted
    weights[:, 0, 0] = 1.0
    norm = np.sqrt(np.maximum(np.sum(weights * weights, axis=0, keepdims=True), 1e-12))
    return (weights / norm).astype(np.float32)


def fourier_crop_rfft2(spec: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fourier-crop an RFFT2 spectrum ``(..., H, W//2+1)`` to ``(..., out_h, out_w//2+1)``."""
    in_h = spec.shape[-2]
    in_w_half = spec.shape[-1]
    out_w_half = out_w // 2 + 1
    if out_h > in_h or out_w_half > in_w_half:
        raise ValueError(
            f"Cannot Fourier-crop {(in_h, in_w_half)} up to {(out_h, out_w_half)}"
        )
    if out_h == in_h and out_w_half == in_w_half:
        return spec

    pos_h = (out_h + 1) // 2
    neg_h = out_h - pos_h
    top = spec[..., :pos_h, :out_w_half]
    if neg_h > 0:
        bot = spec[..., in_h - neg_h :, :out_w_half]
        cropped = np.concatenate([top, bot], axis=-2)
    else:
        cropped = top
    return np.ascontiguousarray(cropped, dtype=np.complex64)


def fourier_shift_rfft2(
    spec: np.ndarray,
    dx: float,
    dy: float,
    h: int,
    w: int,
) -> np.ndarray:
    """Shift a 2D image by ``(dx, dy)`` pixels via RFFT2 phase ramp.

    Positive ``(dx, dy)`` shifts content toward ``(+x, +y)`` (i.e. multiplies
    by ``exp(-2pi*i * (dx * fx + dy * fy))``).
    """
    if abs(dx) < 1e-7 and abs(dy) < 1e-7:
        return spec
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    phase = (-2.0 * np.pi) * (float(dx) * fx + float(dy) * fy)
    ramp = (np.cos(phase) + 1j * np.sin(phase)).astype(np.complex64)
    return spec * ramp


def fit_patch_polynomial(
    centers_xy: np.ndarray,
    shifts_xy: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray:
    """Fit a 2D quadratic polynomial ``c0 + c1*x + c2*y + c3*x^2 + c4*x*y + c5*y^2``.

    Coordinates are normalized to ``[-1, 1]`` around the frame center.
    Returns ``coeffs`` of shape ``(2, 6)`` for ``[dx_coeffs, dy_coeffs]``.
    """
    cx = (centers_xy[:, 0] - 0.5 * w) / max(0.5 * w, 1.0)
    cy = (centers_xy[:, 1] - 0.5 * h) / max(0.5 * h, 1.0)
    design = np.stack([np.ones_like(cx), cx, cy, cx * cx, cx * cy, cy * cy], axis=1)
    # Ridge-regularized least squares for numerical stability on noisy patches
    reg = 1e-6 * np.eye(6, dtype=np.float64)
    reg[0, 0] = 0.0
    ata = design.T @ design + reg
    coeff_x = np.linalg.solve(ata, design.T @ shifts_xy[:, 0])
    coeff_y = np.linalg.solve(ata, design.T @ shifts_xy[:, 1])
    return np.stack([coeff_x, coeff_y], axis=0)


def eval_patch_polynomial(
    coeffs: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    h: int,
    w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a ``(2, 6)`` quadratic displacement model on coordinate grids."""
    nx = (xs - 0.5 * w) / max(0.5 * w, 1.0)
    ny = (ys - 0.5 * h) / max(0.5 * h, 1.0)
    c = coeffs
    dx = c[0, 0] + c[0, 1] * nx + c[0, 2] * ny + c[0, 3] * nx * nx + c[0, 4] * nx * ny + c[0, 5] * ny * ny
    dy = c[1, 0] + c[1, 1] * nx + c[1, 2] * ny + c[1, 3] * nx * nx + c[1, 4] * nx * ny + c[1, 5] * ny * ny
    return dx.astype(np.float32), dy.astype(np.float32)


def warp_frame_bilinear(frame: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Apply a per-pixel displacement ``(dx, dy)`` via float32 bilinear sampling.

    Output pixel ``(y, x)`` samples input at ``(y - dy[y, x], x - dx[y, x])``,
    matching the Fourier shift sign convention where positive ``(dx, dy)``
    translates features toward ``(+x, +y)``.
    Uses ``torch.nn.functional.grid_sample`` when ``torch`` is available
    (~3x faster on multi-core CPU than pure NumPy indexing).
    """
    h, w = frame.shape
    try:
        import torch
        import torch.nn.functional as F

        f_t = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))[None, None, :, :]
        yy = torch.arange(h, dtype=torch.float32)[:, None]
        xx = torch.arange(w, dtype=torch.float32)[None, :]
        sx = (xx - torch.from_numpy(np.asarray(dx, dtype=np.float32))).clamp_(0.0, float(w - 1))
        sy = (yy - torch.from_numpy(np.asarray(dy, dtype=np.float32))).clamp_(0.0, float(h - 1))
        gx = sx * (2.0 / max(w - 1, 1)) - 1.0
        gy = sy * (2.0 / max(h - 1, 1)) - 1.0
        grid = torch.stack([gx, gy], dim=-1)[None, :, :, :]
        out = F.grid_sample(f_t, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out[0, 0].numpy()
    except Exception:
        pass

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sx = np.clip(xx - dx, 0.0, float(w - 1))
    sy = np.clip(yy - dy, 0.0, float(h - 1))

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = sx - x0
    wy = sy - y0
    f = np.asarray(frame, dtype=np.float32)
    top = f[y0, x0] * (1.0 - wx) + f[y0, x1] * wx
    bot = f[y1, x0] * (1.0 - wx) + f[y1, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _box_downsample(frames: np.ndarray, factor: int) -> np.ndarray:
    """Fast box-average downsampling of ``(T, H, W)`` float32 frames by ``factor``."""
    if factor <= 1:
        return frames
    n_frames, h, w = frames.shape
    out_h = h // factor
    out_w = w // factor
    if h % factor == 0 and w % factor == 0:
        from tt_microscopy.preprocess._motioncorr_fast import box_downsample_fast

        fast = box_downsample_fast(frames, factor)
        if fast is not None:
            return fast
    try:
        import torch
        import torch.nn.functional as F

        src = frames[:, : out_h * factor, : out_w * factor]
        if not (src.dtype == np.float32 and src.flags.c_contiguous):
            src = np.ascontiguousarray(src, dtype=np.float32)
        t = torch.from_numpy(src).unsqueeze(1)
        return F.avg_pool2d(t, kernel_size=factor, stride=factor).squeeze(1).numpy()
    except Exception:
        return frames[:, : out_h * factor, : out_w * factor].reshape(
            n_frames, out_h, factor, out_w, factor
        ).mean(axis=(2, 4))


def _make_torch_poly_warper(
    frames: np.ndarray,
    global_shifts: np.ndarray,
    patch_coeffs: np.ndarray,
) -> Any | None:
    """Return a per-frame callable ``warp(t) -> np.ndarray`` using in-place torch grid."""
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return None

    _, h, w = frames.shape
    nx = (torch.arange(w, dtype=torch.float32) - 0.5 * w) / max(0.5 * w, 1.0)
    ny = (torch.arange(h, dtype=torch.float32) - 0.5 * h) / max(0.5 * h, 1.0)
    nx2 = nx * nx
    ny2 = ny * ny
    scale_x = 2.0 / max(w - 1, 1)
    scale_y = 2.0 / max(h - 1, 1)
    base_x_s = torch.arange(w, dtype=torch.float32) * scale_x - 1.0
    base_y_s = torch.arange(h, dtype=torch.float32) * scale_y - 1.0

    def _warp_one(t_idx: int) -> np.ndarray:
        c = patch_coeffs[t_idx]
        gx0 = float(global_shifts[t_idx, 0])
        gy0 = float(global_shifts[t_idx, 1])
        ax = ((float(c[0, 0]) + gx0) + float(c[0, 2]) * ny + float(c[0, 5]) * ny2) * (-scale_x)
        bx = (float(c[0, 1]) + float(c[0, 4]) * ny) * (-scale_x)
        cx = (float(c[0, 3]) * (-scale_x)) * nx2 + base_x_s

        ay = ((float(c[1, 0]) + gy0) + float(c[1, 2]) * ny + float(c[1, 5]) * ny2) * (-scale_y) + base_y_s
        by = (float(c[1, 1]) + float(c[1, 4]) * ny) * (-scale_y)
        cy = (float(c[1, 3]) * (-scale_y)) * nx2

        grid = torch.empty((1, h, w, 2), dtype=torch.float32)
        torch.add(ax[:, None], cx[None, :], out=grid[0, :, :, 0])
        grid[0, :, :, 0].addcmul_(bx[:, None], nx[None, :])
        grid[0, :, :, 0].clamp_(-1.0, 1.0)
        torch.add(ay[:, None], cy[None, :], out=grid[0, :, :, 1])
        grid[0, :, :, 1].addcmul_(by[:, None], nx[None, :])
        grid[0, :, :, 1].clamp_(-1.0, 1.0)

        fr = frames[t_idx]
        if not (fr.dtype == np.float32 and fr.flags.c_contiguous):
            fr = np.ascontiguousarray(fr, dtype=np.float32)
        f_t = torch.from_numpy(fr)[None, None, :, :]
        return F.grid_sample(
            f_t, grid, mode="bilinear", padding_mode="border", align_corners=True
        )[0, 0].numpy()

    return _warp_one


def _iter_warped_frames_poly(
    frames: np.ndarray,
    global_shifts: np.ndarray,
    patch_coeffs: np.ndarray,
    *,
    max_workers: int = 4,
    as_bf16: bool = False,
) -> Iterable[np.ndarray]:
    """Stream warped frames in order, overlapping CPU warping with device consumers."""
    n_frames, h, w = frames.shape
    from tt_microscopy.preprocess._motioncorr_fast import warp_frame_poly_bf16_fast, warp_frame_poly_fast

    warp_fn = warp_frame_poly_bf16_fast if as_bf16 else warp_frame_poly_fast
    if n_frames > 0:
        first = warp_fn(
            frames[0], patch_coeffs[0], float(global_shifts[0, 0]), float(global_shifts[0, 1])
        )
        if first is not None:
            yield first
            for t in range(1, n_frames):
                warped = warp_fn(
                    frames[t], patch_coeffs[t], float(global_shifts[t, 0]), float(global_shifts[t, 1])
                )
                assert warped is not None
                yield warped
            return

    warp_one = _make_torch_poly_warper(frames, global_shifts, patch_coeffs)
    if warp_one is not None:
        if n_frames >= 4 and h * w >= 1024 * 1024 and max_workers > 1:
            import torch

            prev_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(max(1, prev_threads // 2))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    # Bounded prefetch window keeps peak RAM modest while saturating CPU
                    pending = []
                    prefetch = min(max_workers * 2, n_frames)
                    next_submit = 0
                    while next_submit < prefetch:
                        pending.append(pool.submit(warp_one, next_submit))
                        next_submit += 1
                    while pending:
                        fut = pending.pop(0)
                        if next_submit < n_frames:
                            pending.append(pool.submit(warp_one, next_submit))
                            next_submit += 1
                        yield fut.result()
            finally:
                torch.set_num_threads(prev_threads)
            return
        for t in range(n_frames):
            yield warp_one(t)
        return

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    for t in range(n_frames):
        ldx, ldy = eval_patch_polynomial(patch_coeffs[t], xx, yy, h, w)
        ldx += np.float32(global_shifts[t, 0])
        ldy += np.float32(global_shifts[t, 1])
        yield warp_frame_bilinear(frames[t], ldx, ldy)


def _prefetch_iter(iterable: Iterable[np.ndarray], maxsize: int = 2) -> Iterable[np.ndarray]:
    """Overlap CPU frame generation (e.g., polynomial warping) with device execution."""
    import queue
    import threading

    q: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
    sentinel = object()
    err: list[BaseException] = []

    def _producer() -> None:
        try:
            for item in iterable:
                q.put(item)
        except BaseException as exc:
            err.append(exc)
        finally:
            q.put(sentinel)

    th = threading.Thread(target=_producer, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        yield item
    th.join()
    if err:
        raise err[0]


def _warp_frames_poly(
    frames: np.ndarray,
    global_shifts: np.ndarray,
    patch_coeffs: np.ndarray,
) -> np.ndarray:
    """Apply combined global + 2D quadratic polynomial warp to all ``T`` frames."""
    n_frames, h, w = frames.shape
    out = np.empty((n_frames, h, w), dtype=np.float32)
    for t, warped in enumerate(_iter_warped_frames_poly(frames, global_shifts, patch_coeffs)):
        out[t] = warped
    return out


class MotionCor3Engine:
    """Reusable, persistent-device movie motion correction engine."""

    def __init__(self, config: MotionCorrConfig | None = None, *, device: Any = None) -> None:
        self.config = config or MotionCorrConfig()
        self._owns_device = False
        self.device = device
        if self.device is None and self.config.backend == "blackhole":
            from tt_microscopy.primitives.device import open_device

            self.device = open_device(self.config.device_id)
            self._owns_device = True
        # Fast-mode FP32 HiFi4 for 4k full-res accumulation (~3x faster than
        # 4-slice Ozaki FP32 with >=0.99999 PCC); optional fp32 FFT for XCF
        # alignment so low-SNR real EER movies hit <0.003 px shift parity.
        self.fft = FFT2DFP32(device=self.device, precision="fast")
        if self.device is not None and self.config.align_precision == "fp32":
            self.fft_align = FFT2DFP32(device=self.device, precision="fp32")
        else:
            self.fft_align = self.fft

    def close(self) -> None:
        if self._owns_device and self.device is not None:
            import ttnn

            ttnn.close_device(self.device)
            self.device = None
            self._owns_device = False

    def __enter__(self) -> MotionCor3Engine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _align_spectra_iterative(
        self,
        spectra: np.ndarray,
        h: int,
        w: int,
        *,
        bfactor: float,
        max_iter: int,
        tol_px: float,
        search_window: int,
    ) -> np.ndarray:
        """Iterative self-subtracting Fourier cross-correlation alignment.

        ``spectra`` has shape ``(T, H, W//2+1)`` complex64.
        Returns shifts ``(T, 2)`` float64 where ``shifts[t] = (dx, dy)`` is the
        correction shift needed to align frame ``t`` onto the reference frame.
        """
        n_frames = spectra.shape[0]
        shifts = np.zeros((n_frames, 2), dtype=np.float64)
        if n_frames <= 1:
            return shifts

        fy = np.fft.fftfreq(h).astype(np.float32)
        fx = np.fft.rfftfreq(w).astype(np.float32)
        # Scale B-factor cleanly to normalized frequency grid (MotionCor3 convention)
        lowpass = np.exp(
            -0.25 * float(bfactor) * (fx[None, :] * fx[None, :] + fy[:, None] * fy[:, None])
        ).astype(np.float32)
        lowpass[0, 0] = 0.0

        # Fast device-resident iterative alignment for tile-aligned XCF grids
        if (
            self.device is not None
            and h % 32 == 0
            and w % 32 == 0
            and h * w <= 1024 * 1024
            and n_frames * h * w <= 64 * 1024 * 1024
        ):
            return self._align_spectra_on_device(
                spectra,
                h,
                w,
                fx,
                fy,
                lowpass,
                max_iter=max_iter,
                tol_px=tol_px,
                search_window=search_window,
            )

        lp3 = lowpass[None, :, :]
        for _ in range(max_iter):
            dx_arr = shifts[:, 0].astype(np.float32)[:, None]
            dy_arr = shifts[:, 1].astype(np.float32)[:, None]
            # Separable 1D complex ramps avoid 2D cos/sin over (T, H, W//2+1)
            px = (-2.0 * np.pi) * (dx_arr * fx[None, :])
            py = (-2.0 * np.pi) * (dy_arr * fy[None, :])
            rx = (np.cos(px) + 1j * np.sin(px)).astype(np.complex64)[:, None, :]
            ry = (np.cos(py) + 1j * np.sin(py)).astype(np.complex64)[:, :, None]
            shifted = (spectra * ry) * rx
            sum_spec = np.sum(shifted, axis=0, keepdims=True)
            ref_spec = sum_spec - shifted
            xcorr_batch = ref_spec * np.conj(shifted) * lp3
            # Single batched IFFT across all T frames
            surfs = self.fft.irfft2(xcorr_batch, s=(h, w))

            max_delta = 0.0
            deltas = np.zeros((n_frames, 2), dtype=np.float64)
            for t in range(n_frames):
                dx, dy = find_subpixel_peak(surfs[t], search_window=search_window)
                deltas[t, 0] = dx
                deltas[t, 1] = dy
                step = float(np.hypot(dx, dy))
                if step > max_delta:
                    max_delta = step

            shifts += deltas
            # Anchor relative to frame 0
            shifts -= shifts[0:1, :]
            if max_delta < tol_px:
                break

        return shifts

    def _align_frames_on_device(
        self,
        frames: np.ndarray,
        *,
        bfactor: float,
        max_iter: int,
        tol_px: float,
        search_window: int,
        pre_shifts: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Run batched rfft2 + iterative alignment fully on Blackhole (zero spectra D2H/H2D)."""
        n_frames, h, w = frames.shape
        if n_frames <= 1:
            return np.zeros((n_frames, 2), dtype=np.float64)
        fft_a = self.fft_align
        ttnn = fft_a._ttnn
        fx = np.fft.rfftfreq(w).astype(np.float32)
        fy = np.fft.fftfreq(h).astype(np.float32)
        r2 = fy[:, None] ** 2 + fx[None, :] ** 2
        lowpass = np.exp(-0.25 * float(bfactor) * r2).astype(np.float32)
        lowpass[0, 0] = 0.0

        max_chunk = max(1, (16 * 1024 * 1024) // (h * w))
        sr_parts, si_parts = [], []
        use_bf16_align = fft_a.precision == "fast" and (h % 32 == 0) and (w % 32 == 0)
        from tt_microscopy.preprocess._motioncorr_fast import f32_to_bf16_fast
        torch_mod = fft_a._torch
        for i0 in range(0, n_frames, max_chunk):
            i1 = min(i0 + max_chunk, n_frames)
            cb = i1 - i0
            # Remove per-frame DC mean before FFT (lowpass[0,0]=0 discards DC anyway);
            # prevents large positive electron-count DC offsets from swamping AC signal in BF16.
            sub_f = np.ascontiguousarray(frames[i0:i1], dtype=np.float32)
            sub_f = sub_f - sub_f.mean(axis=(1, 2), keepdims=True)
            if use_bf16_align:
                u16 = f32_to_bf16_fast(sub_f)
                t_bf = (
                    torch_mod.from_numpy(u16).view(torch_mod.bfloat16)
                    if u16 is not None
                    else torch_mod.from_numpy(sub_f).to(torch_mod.bfloat16)
                )
                rm_bf = ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
                xr_tt = ttnn.tilize(rm_bf)
                ttnn.deallocate(rm_bf)
            else:
                xr_tt = fft_a._to_tt(sub_f, tile=True)
            yr_tt, yi_tt = fft_a.rfft2_device_batched(xr_tt, cb, h, w, keep_padded=True)
            ttnn.deallocate(xr_tt)
            sr_parts.append(yr_tt)
            si_parts.append(yi_tt)
        if len(sr_parts) == 1:
            spec_r, spec_i = sr_parts[0], si_parts[0]
        else:
            spec_r = ttnn.concat(sr_parts, dim=0)
            spec_i = ttnn.concat(si_parts, dim=0)
            for t in sr_parts:
                ttnn.deallocate(t)
            for t in si_parts:
                ttnn.deallocate(t)

        w_half = w // 2 + 1
        w_pad = int(spec_r.shape[2])
        fx_pad = np.zeros((w_pad,), dtype=np.float32)
        fx_pad[:w_half] = fx

        if pre_shifts is not None:
            res_gx, res_gy = pre_shifts
            px = (-2.0 * np.pi) * (res_gx.astype(np.float32)[:, None] * fx_pad[None, :])
            py = (-2.0 * np.pi) * (res_gy.astype(np.float32)[:, None] * fy[None, :])
            cx = fft_a._to_tt(np.cos(px)[:, None, :], tile=True)
            sx = fft_a._to_tt(np.sin(px)[:, None, :], tile=True)
            cy = fft_a._to_tt(np.cos(py)[:, :, None], tile=True)
            sy = fft_a._to_tt(np.sin(py)[:, :, None], tile=True)
            tr = ttnn.sub(ttnn.mul(spec_r, cx), ttnn.mul(spec_i, sx))
            ti = ttnn.add(ttnn.mul(spec_r, sx), ttnn.mul(spec_i, cx))
            ttnn.deallocate(spec_r)
            ttnn.deallocate(spec_i)
            ttnn.deallocate(cx)
            ttnn.deallocate(sx)
            spec_r = ttnn.sub(ttnn.mul(tr, cy), ttnn.mul(ti, sy))
            spec_i = ttnn.add(ttnn.mul(tr, sy), ttnn.mul(ti, cy))
            ttnn.deallocate(tr)
            ttnn.deallocate(ti)
            ttnn.deallocate(cy)
            ttnn.deallocate(sy)

        return self._align_spectra_on_device(
            None,
            h,
            w,
            fx,
            fy,
            lowpass,
            max_iter=max_iter,
            tol_px=tol_px,
            search_window=search_window,
            spec_tt=(spec_r, spec_i),
        )

    def _align_spectra_on_device(
        self,
        spectra: np.ndarray | None,
        h: int,
        w: int,
        fx: np.ndarray,
        fy: np.ndarray,
        lowpass: np.ndarray,
        *,
        max_iter: int,
        tol_px: float,
        search_window: int,
        spec_tt: tuple[Any, Any] | None = None,
    ) -> np.ndarray:
        """Keep ``(T, H, W_pad)`` spectra resident on Blackhole across alignment iterations."""
        fft_a = self.fft_align
        ttnn = fft_a._ttnn
        w_half = w // 2 + 1
        if spec_tt is not None:
            spec_r, spec_i = spec_tt
            n_frames = int(spec_r.shape[0])
            w_pad = int(spec_r.shape[2])
        else:
            assert spectra is not None
            n_frames = spectra.shape[0]
            w_pad = min(w, ((w_half + 31) // 32) * 32)
            sr_np = np.zeros((n_frames, h, w_pad), dtype=np.float32)
            si_np = np.zeros((n_frames, h, w_pad), dtype=np.float32)
            sr_np[:, :, :w_half] = spectra.real
            si_np[:, :, :w_half] = spectra.imag
            spec_r = fft_a._to_tt(sr_np, tile=True)
            spec_i = fft_a._to_tt(si_np, tile=True)

        shifts = np.zeros((n_frames, 2), dtype=np.float64)
        lp_np = np.zeros((1, h, w_pad), dtype=np.float32)
        lp_np[0, :, :w_half] = lowpass
        fx_pad = np.zeros((w_pad,), dtype=np.float32)
        fx_pad[:w_half] = fx

        lp_tt = fft_a._to_tt(lp_np, tile=True)
        max_chunk = max(1, (16 * 1024 * 1024) // (h * w))

        # Tile-aligned corner windowing reduces D2H by up to 16x on 1024x1024
        sw = min(int(search_window), h // 2, w // 2)
        sw_pad = ((sw + 31) // 32) * 32
        crop_corners = (2 * sw_pad < h) and (2 * sw_pad < w)

        def _tree_sum_dim0(x_tt: Any) -> Any:
            """Exact FP32 reduction along dim=0 (ttnn.sum dim=0 truncates to BF16)."""
            cur = x_tt
            owns = False
            n = n_frames
            while n > 1:
                half = n // 2
                a = ttnn.slice(cur, [0, 0, 0], [half, h, w_pad])
                b = ttnn.slice(cur, [half, 0, 0], [2 * half, h, w_pad])
                s = ttnn.add(a, b)
                ttnn.deallocate(a)
                ttnn.deallocate(b)
                if n % 2 == 1:
                    tail = ttnn.slice(cur, [2 * half, 0, 0], [n, h, w_pad])
                    nxt = ttnn.concat([s, tail], dim=0)
                    ttnn.deallocate(s)
                    ttnn.deallocate(tail)
                else:
                    nxt = s
                if owns:
                    ttnn.deallocate(cur)
                cur = nxt
                owns = True
                n = (n + 1) // 2
            return cur

        try:
            for it in range(max_iter):
                if it == 0:
                    sh_r, sh_i = spec_r, spec_i
                    owns_sh = False
                else:
                    dx_arr = shifts[:, 0].astype(np.float32)[:, None]
                    dy_arr = shifts[:, 1].astype(np.float32)[:, None]
                    px = (-2.0 * np.pi) * (dx_arr * fx_pad[None, :])
                    py = (-2.0 * np.pi) * (dy_arr * fy[None, :])
                    cx = fft_a._to_tt(np.cos(px)[:, None, :], tile=True)
                    sx = fft_a._to_tt(np.sin(px)[:, None, :], tile=True)
                    cy = fft_a._to_tt(np.cos(py)[:, :, None], tile=True)
                    sy = fft_a._to_tt(np.sin(py)[:, :, None], tile=True)
                    tr = ttnn.sub(ttnn.mul(spec_r, cx), ttnn.mul(spec_i, sx))
                    ti = ttnn.add(ttnn.mul(spec_r, sx), ttnn.mul(spec_i, cx))
                    ttnn.deallocate(cx)
                    ttnn.deallocate(sx)
                    sh_r = ttnn.sub(ttnn.mul(tr, cy), ttnn.mul(ti, sy))
                    sh_i = ttnn.add(ttnn.mul(tr, sy), ttnn.mul(ti, cy))
                    ttnn.deallocate(tr)
                    ttnn.deallocate(ti)
                    ttnn.deallocate(cy)
                    ttnn.deallocate(sy)
                    owns_sh = True

                sum_r = _tree_sum_dim0(sh_r)
                sum_i = _tree_sum_dim0(sh_i)
                ref_r = ttnn.sub(sum_r, sh_r)
                ref_i = ttnn.sub(sum_i, sh_i)
                ttnn.deallocate(sum_r)
                ttnn.deallocate(sum_i)

                # xcorr = ref * conj(sh) * lowpass
                xc_r = ttnn.mul(ttnn.add(ttnn.mul(ref_r, sh_r), ttnn.mul(ref_i, sh_i)), lp_tt)
                xc_i = ttnn.mul(ttnn.sub(ttnn.mul(ref_i, sh_r), ttnn.mul(ref_r, sh_i)), lp_tt)
                ttnn.deallocate(ref_r)
                ttnn.deallocate(ref_i)
                if owns_sh:
                    ttnn.deallocate(sh_r)
                    ttnn.deallocate(sh_i)

                # Batched half-spectrum IFFT on device in chunks
                surfs_list = []
                for i0 in range(0, n_frames, max_chunk):
                    i1 = min(i0 + max_chunk, n_frames)
                    cb = i1 - i0
                    if cb == n_frames:
                        sub_r, sub_i = xc_r, xc_i
                        owns_sub = False
                    else:
                        sub_r = ttnn.slice(xc_r, [i0, 0, 0], [i1, h, w_pad])
                        sub_i = ttnn.slice(xc_i, [i0, 0, 0], [i1, h, w_pad])
                        owns_sub = True
                    yr = fft_a.irfft2_device_batched(
                        sub_r, sub_i, cb, h, w, corner_rows=sw_pad if crop_corners else None
                    )
                    if owns_sub:
                        ttnn.deallocate(sub_r)
                        ttnn.deallocate(sub_i)
                    if crop_corners:
                        h_c = 2 * sw_pad
                        left = ttnn.slice(yr, [0, 0, 0], [cb, h_c, sw_pad])
                        right = ttnn.slice(yr, [0, 0, w - sw_pad], [cb, h_c, w])
                        ttnn.deallocate(yr)
                        small = ttnn.concat([left, right], dim=2)
                        ttnn.deallocate(left)
                        ttnn.deallocate(right)
                        surfs_list.append(fft_a._from_tt(small))
                        ttnn.deallocate(small)
                    else:
                        surfs_list.append(fft_a._from_tt(yr))
                        ttnn.deallocate(yr)
                ttnn.deallocate(xc_r)
                ttnn.deallocate(xc_i)

                surfs = surfs_list[0] if len(surfs_list) == 1 else np.concatenate(surfs_list, axis=0)
                max_delta = 0.0
                deltas = np.zeros((n_frames, 2), dtype=np.float64)
                for t in range(n_frames):
                    dx, dy = find_subpixel_peak(surfs[t], search_window=search_window)
                    deltas[t, 0] = dx
                    deltas[t, 1] = dy
                    step = float(np.hypot(dx, dy))
                    if step > max_delta:
                        max_delta = step

                shifts += deltas
                shifts -= shifts[0:1, :]
                if max_delta < tol_px:
                    break
            return shifts
        finally:
            ttnn.deallocate(spec_r)
            ttnn.deallocate(spec_i)
            ttnn.deallocate(lp_tt)

    def _accumulate_fourier_on_device(
        self,
        frames: np.ndarray | Iterable[np.ndarray],
        shifts: np.ndarray | None,
        out_h: int,
        out_w: int,
        *,
        dose_per_frame: float | None,
        pixel_size_angstrom: float,
        voltage_kv: float,
        bin_factor: int,
        frame_shape: tuple[int, int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Stream frames through Blackhole ``rfft2_device``, apply separable
        on-device phase shifts and Grant & Grigorieff dose weighting, and run
        final ``irfft2_device`` on device so only the 1-2 summed micrographs
        transfer back to host.
        """
        ttnn = self.fft._ttnn
        if frame_shape is not None:
            n_frames, h, w = frame_shape
        else:
            assert isinstance(frames, np.ndarray)
            n_frames, h, w = frames.shape
        w_half = w // 2 + 1
        out_w_half = out_w // 2 + 1
        crop_scale = float(out_h * out_w) / float(h * w)
        do_crop = (out_h != h) or (out_w != w)
        pos_h = (out_h + 1) // 2
        neg_h = out_h - pos_h

        # Keep tile-aligned padded width across the entire loop to avoid 40 unaligned slices
        use_padded = (not do_crop) and (h % 32 == 0) and (w % 32 == 0)
        use_4d_native = use_padded and self.fft._is_4d_tile_aligned(h, w)
        w_work = self.fft.rfft2_padded_width(h, w) if use_padded else w_half
        out_w_work = w_work if use_padded else out_w_half

        fx_tt: Any = None
        fy_tt: Any = None
        if use_4d_native:
            h1, h2 = factor_length(h)
            w1, w2 = factor_length(w)
            w2_keep = min(w2, (w_half + w1 - 1) // w1)
            fy_4d = np.fft.fftfreq(h).astype(np.float32).reshape(1, 1, h2, h1)
            fx_4d = np.zeros((w_work,), dtype=np.float32)
            fx_4d[:w_half] = np.fft.rfftfreq(w).astype(np.float32)
            fx_4d = fx_4d.reshape(w2_keep, w1, 1, 1)
            if shifts is not None:
                fx_tt = self.fft._to_tt(fx_4d, tile=True)
                fy_tt = self.fft._to_tt(fy_4d, tile=True)
        else:
            h1 = h2 = w1 = w2 = w2_keep = 0
            fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
            fx_full = np.zeros((1, w_work), dtype=np.float32)
            fx_full[0, :w_half] = np.fft.rfftfreq(w).astype(np.float32)
            if shifts is not None:
                fx_tt = self.fft._to_tt(fx_full, tile=True)
                fy_tt = self.fft._to_tt(fy, tile=True)

        use_dw = dose_per_frame is not None and dose_per_frame > 0.0
        step_w_tt: Any = None
        wt_tt: Any = None
        inv_norm_tt: Any = None
        if use_dw:
            assert dose_per_frame is not None
            from tt_microscopy.preprocess._motioncorr_fast import dose_weight_step_invnorm_fast

            fast_dw = dose_weight_step_invnorm_fast(
                out_h,
                out_w,
                n_frames,
                float(dose_per_frame),
                float(pixel_size_angstrom) * float(bin_factor),
                float(voltage_kv),
                out_w_work,
                use_4d=use_4d_native,
                h1=h1,
                h2=h2,
                w1=w1,
                w2_keep=w2_keep,
            )
            if fast_dw is not None:
                step_w_arr, inv_norm_arr = fast_dw
                step_w_tt = self.fft._to_tt(step_w_arr, tile=True)
                inv_norm_tt = self.fft._to_tt(inv_norm_arr, tile=True)
            else:
                dfy = np.fft.fftfreq(out_h, d=pixel_size_angstrom * bin_factor).astype(np.float32)[:, None]
                dfx = np.fft.rfftfreq(out_w, d=pixel_size_angstrom * bin_factor).astype(np.float32)[None, :]
                freq = np.sqrt(dfx * dfx + dfy * dfy)
                ne = critical_dose_curve(freq, voltage_kv=voltage_kv)
                neg_inv_2ne = (-1.0 / (2.0 * ne)).astype(np.float64)
                neg_inv_2ne[0, 0] = 0.0  # exp(0) = 1.0 preserves DC
                step_w_64 = np.exp(float(dose_per_frame) * neg_inv_2ne)
                r = step_w_64 * step_w_64
                omr = 1.0 - r
                sum_w2 = np.where(omr > 1e-7, r * (1.0 - np.power(r, n_frames)) / np.where(omr > 1e-7, omr, 1.0), float(n_frames))
                step_w = step_w_64.astype(np.float32)
                inv_norm = (1.0 / np.sqrt(np.maximum(sum_w2, 1e-12))).astype(np.float32)

                if out_w_work > out_w_half:
                    step_w_pad = np.zeros((out_h, out_w_work), dtype=np.float32)
                    step_w_pad[:, :out_w_half] = step_w
                    inv_norm_pad = np.zeros((out_h, out_w_work), dtype=np.float32)
                    inv_norm_pad[:, :out_w_half] = inv_norm
                else:
                    step_w_pad = step_w
                    inv_norm_pad = inv_norm

                if use_4d_native:
                    step_w_4d = np.ascontiguousarray(step_w_pad.reshape(h2, h1, w2_keep, w1).transpose(2, 3, 0, 1))
                    inv_norm_4d = np.ascontiguousarray(inv_norm_pad.reshape(h2, h1, w2_keep, w1).transpose(2, 3, 0, 1))
                    step_w_tt = self.fft._to_tt(step_w_4d, tile=True)
                    inv_norm_tt = self.fft._to_tt(inv_norm_4d, tile=True)
                else:
                    step_w_tt = self.fft._to_tt(step_w_pad, tile=True)
                    inv_norm_tt = self.fft._to_tt(inv_norm_pad, tile=True)

        sum_r: Any = None
        sum_i: Any = None
        dw_r: Any = None
        dw_i: Any = None

        use_bf16_h2d = (
            self.fft.precision == "fast"
            and use_4d_native
            and (h * w) >= 1024 * 1024
        )
        torch_mod = self.fft._torch
        from tt_microscopy.preprocess._motioncorr_fast import f32_to_bf16_fast

        def _iter_bf16_frames() -> Iterable[Any]:
            for f in frames:
                if isinstance(f, np.ndarray) and f.dtype == np.uint16 and f.flags.c_contiguous:
                    t_bf = torch_mod.from_numpy(f).view(torch_mod.bfloat16).reshape(h, w1, w2)
                else:
                    u16 = f32_to_bf16_fast(f)
                    if u16 is not None:
                        t_bf = torch_mod.from_numpy(u16).view(torch_mod.bfloat16).reshape(h, w1, w2)
                    else:
                        t_f32 = torch_mod.from_numpy(np.ascontiguousarray(f, dtype=np.float32))
                        t_bf = t_f32.reshape(h, w1, w2).to(torch_mod.bfloat16)
                yield ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        if use_bf16_h2d:
            frame_iter: Iterable[Any] = (
                _prefetch_iter(_iter_bf16_frames(), maxsize=2)
                if isinstance(frames, np.ndarray)
                else _iter_bf16_frames()
            )
        else:
            frame_iter = frames

        rm_bf_dev: Any = None
        try:
            for t, frame in enumerate(frame_iter):
                if use_bf16_h2d:
                    if rm_bf_dev is None:
                        rm_bf_dev = frame.to(self.device)
                    else:
                        ttnn.copy_host_to_device_tensor(frame, rm_bf_dev)
                    tl_bf = ttnn.tilize(rm_bf_dev)
                    yr, yi = self.fft.rfft2_device_4d(tl_bf, h, w)
                    ttnn.deallocate(tl_bf)
                elif use_4d_native:
                    xr3 = self.fft._to_tt(frame.reshape(h, w1, w2), tile=True)
                    yr, yi = self.fft.rfft2_device_4d(xr3, h, w)
                    ttnn.deallocate(xr3)
                else:
                    xr = self.fft._to_tt(frame, tile=True)
                    yr, yi = self.fft.rfft2_device(xr, h, w, keep_padded=use_padded)
                    ttnn.deallocate(xr)

                if shifts is not None:
                    dx = float(shifts[t, 0])
                    dy = float(shifts[t, 1])
                    if abs(dx) >= 1e-7 or abs(dy) >= 1e-7:
                        px_ang = ttnn.mul(fx_tt, float(-2.0 * np.pi * dx))
                        py_ang = ttnn.mul(fy_tt, float(-2.0 * np.pi * dy))
                        cx = ttnn.cos(px_ang)
                        sx = ttnn.sin(px_ang)
                        ttnn.deallocate(px_ang)
                        cy = ttnn.cos(py_ang)
                        sy = ttnn.sin(py_ang)
                        ttnn.deallocate(py_ang)
                        tr = ttnn.mul(yr, cx)
                        m1 = ttnn.mul(yi, sx)
                        ttnn.sub_(tr, m1)
                        ttnn.deallocate(m1)
                        ti = ttnn.mul(yr, sx)
                        ttnn.deallocate(yr)
                        m2 = ttnn.mul(yi, cx)
                        ttnn.deallocate(yi)
                        ttnn.add_(ti, m2)
                        ttnn.deallocate(m2)
                        ttnn.deallocate(cx)
                        ttnn.deallocate(sx)
                        yr = ttnn.mul(tr, cy)
                        m3 = ttnn.mul(ti, sy)
                        ttnn.sub_(yr, m3)
                        ttnn.deallocate(m3)
                        yi = ttnn.mul(tr, sy)
                        ttnn.deallocate(tr)
                        m4 = ttnn.mul(ti, cy)
                        ttnn.deallocate(ti)
                        ttnn.add_(yi, m4)
                        ttnn.deallocate(m4)
                        ttnn.deallocate(cy)
                        ttnn.deallocate(sy)

                if do_crop:
                    top_r = ttnn.slice(yr, [0, 0], [pos_h, out_w_half])
                    top_i = ttnn.slice(yi, [0, 0], [pos_h, out_w_half])
                    if neg_h > 0:
                        bot_r = ttnn.slice(yr, [h - neg_h, 0], [h, out_w_half])
                        bot_i = ttnn.slice(yi, [h - neg_h, 0], [h, out_w_half])
                        sr = ttnn.concat([top_r, bot_r], dim=0)
                        si = ttnn.concat([top_i, bot_i], dim=0)
                        ttnn.deallocate(top_r)
                        ttnn.deallocate(top_i)
                        ttnn.deallocate(bot_r)
                        ttnn.deallocate(bot_i)
                    else:
                        sr, si = top_r, top_i
                    ttnn.deallocate(yr)
                    ttnn.deallocate(yi)
                else:
                    sr, si = yr, yi

                if sum_r is None:
                    sum_r, sum_i = sr, si
                    if use_dw:
                        wt_tt = ttnn.clone(step_w_tt)
                        dw_r = ttnn.mul(sr, wt_tt)
                        dw_i = ttnn.mul(si, wt_tt)
                else:
                    ttnn.add_(sum_r, sr)
                    ttnn.add_(sum_i, si)
                    if use_dw:
                        ttnn.multiply_(wt_tt, step_w_tt)
                        ttnn.multiply_(sr, wt_tt)
                        ttnn.multiply_(si, wt_tt)
                        ttnn.add_(dw_r, sr)
                        ttnn.add_(dw_i, si)
                    ttnn.deallocate(sr)
                    ttnn.deallocate(si)

            # Final inverse FFT directly on device when tile-aligned
            if use_4d_native:
                unw_tt = self.fft.irfft2_device_4d(sum_r, sum_i, out_h, out_w)
                ttnn.deallocate(sum_r)
                ttnn.deallocate(sum_i)
                sum_unweighted = (self.fft._from_tt(unw_tt) * crop_scale).astype(np.float32, copy=False)
                ttnn.deallocate(unw_tt)

                sum_dw: np.ndarray | None = None
                if use_dw and dw_r is not None and dw_i is not None:
                    ttnn.multiply_(dw_r, inv_norm_tt)
                    ttnn.multiply_(dw_i, inv_norm_tt)
                    dw_tt = self.fft.irfft2_device_4d(dw_r, dw_i, out_h, out_w)
                    ttnn.deallocate(dw_r)
                    ttnn.deallocate(dw_i)
                    sum_dw = (self.fft._from_tt(dw_tt) * crop_scale).astype(np.float32, copy=False)
                    ttnn.deallocate(dw_tt)
                return sum_unweighted, sum_dw

            if use_padded and out_h % 32 == 0 and out_w % 32 == 0:
                unw_tt = self.fft.irfft2_device(sum_r, sum_i, out_h, out_w)
                ttnn.deallocate(sum_r)
                ttnn.deallocate(sum_i)
                sum_unweighted = (self.fft._from_tt(unw_tt) * crop_scale).astype(np.float32, copy=False)
                ttnn.deallocate(unw_tt)

                sum_dw = None
                if use_dw and dw_r is not None and dw_i is not None:
                    ttnn.multiply_(dw_r, inv_norm_tt)
                    ttnn.multiply_(dw_i, inv_norm_tt)
                    dw_tt = self.fft.irfft2_device(dw_r, dw_i, out_h, out_w)
                    ttnn.deallocate(dw_r)
                    ttnn.deallocate(dw_i)
                    sum_dw = (self.fft._from_tt(dw_tt) * crop_scale).astype(np.float32, copy=False)
                    ttnn.deallocate(dw_tt)
                return sum_unweighted, sum_dw

            sum_spec = (self.fft._from_tt(sum_r) + 1j * self.fft._from_tt(sum_i)).astype(np.complex64, copy=False)
            ttnn.deallocate(sum_r)
            ttnn.deallocate(sum_i)
            sum_unweighted = (self.fft.irfft2(sum_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)

            sum_dw = None
            if use_dw and dw_r is not None and dw_i is not None:
                dw_rn = ttnn.mul(dw_r, inv_norm_tt)
                dw_in = ttnn.mul(dw_i, inv_norm_tt)
                ttnn.deallocate(dw_r)
                ttnn.deallocate(dw_i)
                dw_spec = (self.fft._from_tt(dw_rn) + 1j * self.fft._from_tt(dw_in)).astype(np.complex64, copy=False)
                ttnn.deallocate(dw_rn)
                ttnn.deallocate(dw_in)
                sum_dw = (self.fft.irfft2(dw_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)
            return sum_unweighted, sum_dw
        finally:
            if rm_bf_dev is not None:
                ttnn.deallocate(rm_bf_dev)
            for _ft in (fx_tt, fy_tt):
                if _ft is not None:
                    ttnn.deallocate(_ft)
            if wt_tt is not None and wt_tt is not step_w_tt:
                ttnn.deallocate(wt_tt)
            if step_w_tt is not None:
                ttnn.deallocate(step_w_tt)
            if inv_norm_tt is not None:
                ttnn.deallocate(inv_norm_tt)

    def correct(
        self,
        movie: np.ndarray,
        *,
        gain_ref: np.ndarray | None = None,
    ) -> MotionCorrResult:
        """Run full motion correction on a ``(T, H, W)`` float32 movie stack."""
        t0 = time.perf_counter()
        cfg = self.config
        frames = np.asarray(movie, dtype=np.float32)
        if frames.ndim != 3:
            raise ValueError(f"Expected 3D movie stack (T, H, W), got shape {frames.shape}")
        n_frames, h, w = frames.shape

        if gain_ref is not None:
            frames = frames * np.asarray(gain_ref, dtype=np.float32)[None, :, :]

        # 1. Global iterative alignment on downsampled / Fourier-cropped XCF grid
        xcf_bin = max(1, int(cfg.xcf_bin))
        if h >= 3072 and w >= 3072 and xcf_bin < 4:
            xcf_bin = 4
        if h // xcf_bin < 64 or w // xcf_bin < 64:
            xcf_bin = 1
        xcf_h = (h // xcf_bin) & ~1
        xcf_w = (w // xcf_bin) & ~1

        frame_specs: np.ndarray | None = None
        pre_ds2: np.ndarray | None = None
        if xcf_bin > 1 and h % xcf_bin == 0 and w % xcf_bin == 0:
            # Fast box-downsampled XCF avoids T full-res 4k FFTs before alignment;
            # in patch mode with xcf_bin==4, build 2x first and reuse it for patch XCF.
            if xcf_bin == 4 and (cfg.patch_x > 1 or cfg.patch_y > 1) and h >= 1024 and w >= 1024:
                pre_ds2 = _box_downsample(frames, 2)
                xcf_frames = _box_downsample(pre_ds2, 2)
            else:
                xcf_frames = _box_downsample(frames, xcf_bin)
                if xcf_bin == 2 and (cfg.patch_x > 1 or cfg.patch_y > 1):
                    pre_ds2 = xcf_frames
            if self.device is not None and xcf_h % 32 == 0 and xcf_w % 32 == 0:
                xcf_shifts = self._align_frames_on_device(
                    xcf_frames,
                    bfactor=cfg.bfactor,
                    max_iter=cfg.max_iter,
                    tol_px=cfg.tol_px / float(xcf_bin),
                    search_window=cfg.search_window,
                )
            else:
                xcf_specs = self.fft.rfft2(xcf_frames)
                xcf_shifts = self._align_spectra_iterative(
                    xcf_specs,
                    xcf_h,
                    xcf_w,
                    bfactor=cfg.bfactor,
                    max_iter=cfg.max_iter,
                    tol_px=cfg.tol_px / float(xcf_bin),
                    search_window=cfg.search_window,
                )
        else:
            if self.device is not None and xcf_bin == 1 and h % 32 == 0 and w % 32 == 0 and h <= 2048 and w <= 2048:
                xcf_shifts = self._align_frames_on_device(
                    frames,
                    bfactor=cfg.bfactor,
                    max_iter=cfg.max_iter,
                    tol_px=cfg.tol_px / float(xcf_bin),
                    search_window=cfg.search_window,
                )
            else:
                frame_specs = self.fft.rfft2(frames)
                xcf_specs = fourier_crop_rfft2(frame_specs, xcf_h, xcf_w)
                xcf_shifts = self._align_spectra_iterative(
                    xcf_specs,
                    xcf_h,
                    xcf_w,
                    bfactor=cfg.bfactor,
                    max_iter=cfg.max_iter,
                    tol_px=cfg.tol_px / float(xcf_bin),
                    search_window=cfg.search_window,
                )
        global_shifts = np.empty_like(xcf_shifts)
        global_shifts[:, 0] = xcf_shifts[:, 0] * (float(w) / float(xcf_w))
        global_shifts[:, 1] = xcf_shifts[:, 1] * (float(h) / float(xcf_h))

        # 2. Optional 5x5 local patch alignment + polynomial motion model
        use_patches = cfg.patch_x > 1 or cfg.patch_y > 1
        patch_shifts: np.ndarray | None = None
        patch_coeffs: np.ndarray | None = None

        out_h = (h // max(1, int(cfg.bin_factor))) & ~1
        out_w = (w // max(1, int(cfg.bin_factor))) & ~1
        crop_scale = float(out_h * out_w) / float(h * w)

        if not use_patches:
            if self.device is not None:
                sum_unweighted, sum_dw = self._accumulate_fourier_on_device(
                    frames,
                    global_shifts,
                    out_h,
                    out_w,
                    dose_per_frame=cfg.dose_per_frame,
                    pixel_size_angstrom=cfg.pixel_size_angstrom,
                    voltage_kv=cfg.voltage_kv,
                    bin_factor=max(1, int(cfg.bin_factor)),
                )
            else:
                if frame_specs is None:
                    frame_specs = self.fft.rfft2(frames)
                sum_spec = np.zeros((out_h, out_w // 2 + 1), dtype=np.complex64)
                dw_weights = (
                    dose_weight_filter(out_h, out_w, n_frames, cfg.dose_per_frame, cfg.pixel_size_angstrom * cfg.bin_factor, cfg.voltage_kv)
                    if cfg.dose_per_frame is not None and cfg.dose_per_frame > 0.0
                    else None
                )
                dw_spec = np.zeros_like(sum_spec) if dw_weights is not None else None

                for t in range(n_frames):
                    s_full = fourier_shift_rfft2(frame_specs[t], global_shifts[t, 0], global_shifts[t, 1], h, w)
                    s_out = fourier_crop_rfft2(s_full, out_h, out_w)
                    sum_spec += s_out
                    if dw_spec is not None and dw_weights is not None:
                        dw_spec += s_out * dw_weights[t]

                sum_unweighted = (self.fft.irfft2(sum_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)
                sum_dw = (
                    (self.fft.irfft2(dw_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)
                    if dw_spec is not None
                    else None
                )
        else:
            # Crop tile-aligned patches directly from raw frames at integer-rounded
            # global shifts (avoiding T redundant full-res 4k IFFTs), then apply
            # the sub-pixel global residual in patch Fourier space.
            py, px = int(cfg.patch_y), int(cfg.patch_x)
            raw_ph = max(64, (h // py) & ~1)
            raw_pw = max(64, (w // px) & ~1)
            patch_h = 512 if raw_ph >= 512 else (raw_ph & ~31 if raw_ph >= 128 else raw_ph)
            patch_w = 512 if raw_pw >= 512 else (raw_pw & ~31 if raw_pw >= 128 else raw_pw)
            ys = np.linspace(0, h - patch_h, py).round().astype(int)
            xs = np.linspace(0, w - patch_w, px).round().astype(int)

            # Downsample 512x512 patches 2x -> 256x256 for patch XCF (MotionCor3 FtBin=2)
            p_bin = 2 if (patch_h >= 512 and patch_w >= 512) else 1
            pxh, pxw = patch_h // p_bin, patch_w // p_bin

            g_pbin_x = global_shifts[:, 0] / float(p_bin)
            g_pbin_y = global_shifts[:, 1] / float(p_bin)
            if p_bin > 1 and h % p_bin == 0 and w % p_bin == 0:
                ds_frames = pre_ds2 if (p_bin == 2 and pre_ds2 is not None) else _box_downsample(frames, p_bin)
                ds_h, ds_w = ds_frames.shape[1], ds_frames.shape[2]
                int_gx = np.rint(g_pbin_x).astype(int)
                int_gy = np.rint(g_pbin_y).astype(int)
            else:
                ds_frames = None
                ds_h, ds_w = h, w
                int_gx = np.rint(global_shifts[:, 0]).astype(int)
                int_gy = np.rint(global_shifts[:, 1]).astype(int)

            pfy = np.fft.fftfreq(pxh).astype(np.float32)[None, :, None]
            pfx = np.fft.rfftfreq(pxw).astype(np.float32)[None, None, :]

            patch_shifts = np.zeros((py, px, n_frames, 2), dtype=np.float64)
            centers = np.zeros((py * px, 2), dtype=np.float64)
            idx = 0
            patch_buf = np.empty((n_frames, pxh, pxw), dtype=np.float32)
            patch_res_gx = np.empty(n_frames, dtype=np.float32)
            patch_res_gy = np.empty(n_frames, dtype=np.float32)
            for iy, y0 in enumerate(ys):
                for ix, x0 in enumerate(xs):
                    centers[idx, 0] = x0 + 0.5 * patch_w
                    centers[idx, 1] = y0 + 0.5 * patch_h
                    idx += 1
                    if ds_frames is not None:
                        dy0 = int(y0 // p_bin)
                        dx0 = int(x0 // p_bin)
                        for t in range(n_frames):
                            sy0 = int(np.clip(dy0 - int_gy[t], 0, ds_h - pxh))
                            sx0 = int(np.clip(dx0 - int_gx[t], 0, ds_w - pxw))
                            patch_buf[t] = ds_frames[t, sy0 : sy0 + pxh, sx0 : sx0 + pxw]
                            patch_res_gx[t] = float(g_pbin_x[t] - (dx0 - sx0))
                            patch_res_gy[t] = float(g_pbin_y[t] - (dy0 - sy0))
                    else:
                        for t in range(n_frames):
                            sy0 = int(np.clip(y0 - int_gy[t], 0, h - patch_h))
                            sx0 = int(np.clip(x0 - int_gx[t], 0, w - patch_w))
                            crop = frames[t, sy0 : sy0 + patch_h, sx0 : sx0 + patch_w]
                            if p_bin > 1:
                                patch_buf[t] = crop.reshape(pxh, p_bin, pxw, p_bin).mean(axis=(1, 3))
                            else:
                                patch_buf[t] = crop
                            patch_res_gx[t] = float((global_shifts[t, 0] - (x0 - sx0)) / float(p_bin))
                            patch_res_gy[t] = float((global_shifts[t, 1] - (y0 - sy0)) / float(p_bin))
                    patch_search = max(4, min(cfg.search_window, 16, pxh // 4, pxw // 4))
                    # Match physical resolution cutoff between global (xcf_bin) and patch (p_bin) grids:
                    # r^2 in pixel^-2 scales as (p_bin / xcf_bin)^2, so bfactor in pixel^2 scales as (xcf_bin / p_bin)^2.
                    patch_bfactor = float(cfg.bfactor) * (float(xcf_bin) / float(p_bin)) ** 2
                    if self.device is not None and pxh % 32 == 0 and pxw % 32 == 0:
                        local_sh = self._align_frames_on_device(
                            patch_buf,
                            bfactor=patch_bfactor,
                            max_iter=max(3, cfg.max_iter - 2),
                            tol_px=cfg.tol_px / float(p_bin),
                            search_window=patch_search,
                            pre_shifts=(patch_res_gx, patch_res_gy),
                        )
                    else:
                        res_phase = (-2.0 * np.pi) * (
                            patch_res_gx[:, None, None] * pfx + patch_res_gy[:, None, None] * pfy
                        )
                        res_ramp = (np.cos(res_phase) + 1j * np.sin(res_phase)).astype(np.complex64)
                        patch_specs = self.fft.rfft2(patch_buf) * res_ramp
                        local_sh = self._align_spectra_iterative(
                            patch_specs,
                            pxh,
                            pxw,
                            bfactor=patch_bfactor,
                            max_iter=max(3, cfg.max_iter - 2),
                            tol_px=cfg.tol_px / float(p_bin),
                            search_window=patch_search,
                        )
                    patch_shifts[iy, ix] = local_sh * float(p_bin)

            # Fit 2D quadratic polynomial per frame (local residual on top of global)
            patch_coeffs = np.zeros((n_frames, 2, 6), dtype=np.float64)
            for t in range(n_frames):
                flat_sh = patch_shifts[:, :, t, :].reshape(py * px, 2)
                patch_coeffs[t] = fit_patch_polynomial(centers, flat_sh, h, w)

            # Single combined warp (global + local polynomial) directly from raw frames
            need_fourier = cfg.bin_factor > 1 or (cfg.dose_per_frame is not None and cfg.dose_per_frame > 0.0)
            if not need_fourier:
                sum_unweighted = np.zeros((h, w), dtype=np.float32)
                for warped_fr in _iter_warped_frames_poly(frames, global_shifts, patch_coeffs):
                    sum_unweighted += warped_fr
                sum_dw = None
            elif self.device is not None:
                warp_bf16 = (
                    self.fft.precision == "fast"
                    and (out_h == h)
                    and (out_w == w)
                    and (h % 32 == 0)
                    and (w % 32 == 0)
                    and (h * w) >= 1024 * 1024
                    and self.fft._is_4d_tile_aligned(h, w)
                )
                sum_unweighted, sum_dw = self._accumulate_fourier_on_device(
                    _prefetch_iter(
                        _iter_warped_frames_poly(frames, global_shifts, patch_coeffs, as_bf16=warp_bf16),
                        maxsize=2,
                    ),
                    None,
                    out_h,
                    out_w,
                    dose_per_frame=cfg.dose_per_frame,
                    pixel_size_angstrom=cfg.pixel_size_angstrom,
                    voltage_kv=cfg.voltage_kv,
                    bin_factor=max(1, int(cfg.bin_factor)),
                    frame_shape=(n_frames, h, w),
                )
            else:
                warped_stack = _warp_frames_poly(frames, global_shifts, patch_coeffs)
                dw_weights = (
                    dose_weight_filter(out_h, out_w, n_frames, cfg.dose_per_frame, cfg.pixel_size_angstrom * cfg.bin_factor, cfg.voltage_kv)
                    if cfg.dose_per_frame is not None and cfg.dose_per_frame > 0.0
                    else None
                )
                sum_spec = np.zeros((out_h, out_w // 2 + 1), dtype=np.complex64)
                dw_spec = np.zeros((out_h, out_w // 2 + 1), dtype=np.complex64) if dw_weights is not None else None
                for t in range(n_frames):
                    s_out = fourier_crop_rfft2(self.fft.rfft2(warped_stack[t]), out_h, out_w)
                    sum_spec += s_out
                    if dw_spec is not None and dw_weights is not None:
                        dw_spec += s_out * dw_weights[t]
                sum_unweighted = (self.fft.irfft2(sum_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)
                sum_dw = (
                    (self.fft.irfft2(dw_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)
                    if dw_spec is not None
                    else None
                )

        # 4. Motion summary statistics
        steps = np.hypot(np.diff(global_shifts[:, 0]), np.diff(global_shifts[:, 1])) if n_frames > 1 else np.zeros(0)
        total_motion = float(np.sum(steps))
        split = min(3, len(steps))
        early_motion = float(np.sum(steps[:split]))
        late_motion = float(np.sum(steps[split:]))

        aiclk_mhz: float | None = None
        if self.device is not None:
            try:
                from tt_microscopy.primitives.device import aiclk

                aiclk_mhz = float(aiclk(cfg.device_id))
            except Exception:
                aiclk_mhz = None

        return MotionCorrResult(
            sum_unweighted=sum_unweighted,
            sum_dose_weighted=sum_dw,
            global_shifts=global_shifts,
            patch_shifts=patch_shifts,
            patch_coeffs=patch_coeffs,
            total_motion_px=total_motion,
            early_motion_px=early_motion,
            late_motion_px=late_motion,
            elapsed_s=time.perf_counter() - t0,
            backend="blackhole" if self.device is not None else "cpu",
            aiclk_mhz=aiclk_mhz,
        )


def _discover_movies(input_path: str | Path) -> list[Path]:
    """Resolve an input MRC/EER movie, directory of movies, or RELION movies STAR."""
    p = Path(input_path)
    if p.is_dir():
        return sorted(
            list(p.glob("*.eer")) + list(p.glob("*.mrc")) + list(p.glob("*.mrcs"))
        )
    if p.suffix.lower() == ".star":
        blocks = read_star(p)
        movies: list[Path] = []
        for blk in blocks.values():
            if not blk.is_loop:
                continue
            for col in ("_rlnMicrographMovieName", "_rlnMicrographName"):
                if col in blk.columns:
                    for row in blk.rows:
                        mp = Path(str(row[col]))
                        if not mp.is_absolute():
                            mp = p.parent / mp
                        movies.append(mp)
                    return movies
        return movies
    return [p]


def _load_movie_for_motioncorr(
    movie_path: Path,
    *,
    gain_path: str | Path | None = None,
    gain_cache: dict[tuple[str, tuple[int, int] | None, bool], np.ndarray] | None = None,
    eer_grouping: int | None = None,
    eer_threads: int = 4,
) -> tuple[np.ndarray, float | None, np.ndarray | None, dict[str, float]]:
    """Load an MRC or EER movie plus optional gain reference with stage timings.

    For ``.eer`` inputs, gain correction (inverted Falcon 4 convention) is fused
    directly into the C EER decoder so the returned ``gain_ref`` for the engine
    is ``None``.
    """
    timings: dict[str, float] = {"disk_read_s": 0.0, "decode_gain_s": 0.0}
    if movie_path.suffix.lower() == ".eer":
        gain_mult: np.ndarray | None = None
        if gain_path is not None:
            hdr = read_eer_header(movie_path)
            target_shape = (hdr.height, hdr.width)
            key = (str(gain_path), target_shape, True)
            if gain_cache is not None and key in gain_cache:
                gain_mult = gain_cache[key]
            else:
                gain_mult = load_gain_ref(gain_path, target_shape=target_shape, invert=True)
                if gain_cache is not None:
                    gain_cache[key] = gain_mult
        data, _ = read_eer(
            movie_path,
            eer_grouping=eer_grouping,
            gain_ref=gain_mult,
            invert_gain=False,
            threads=eer_threads,
            timings=timings,
        )
        return data, None, None, timings

    t0 = time.perf_counter()
    data, hdr = read_mrc(movie_path)
    timings["disk_read_s"] = time.perf_counter() - t0
    if data.ndim == 2:
        data = data[None, :, :]
    gain_ref: np.ndarray | None = None
    if gain_path is not None:
        target_shape = (int(data.shape[1]), int(data.shape[2]))
        key = (str(gain_path), target_shape, False)
        if gain_cache is not None and key in gain_cache:
            gain_ref = gain_cache[key]
        else:
            gain_ref = load_gain_ref(gain_path, target_shape=target_shape, invert=False)
            if gain_cache is not None:
                gain_cache[key] = gain_ref
    return data, hdr.voxel_size[0], gain_ref, timings


def correct_movie(
    movie_path: str | Path,
    out_dir: str | Path,
    *,
    config: MotionCorrConfig | None = None,
    gain_path: str | Path | None = None,
    engine: MotionCor3Engine | None = None,
    gain_cache: dict[tuple[str, tuple[int, int] | None, bool], np.ndarray] | None = None,
    preloaded: tuple[np.ndarray, float | None, np.ndarray | None, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Correct one MRC or EER movie file and write corrected sum(s) + shift metadata."""
    mp = Path(movie_path)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    cfg = config or MotionCorrConfig()
    if preloaded is not None:
        data, vox_from_hdr, gain_ref, io_timings = preloaded
    else:
        data, vox_from_hdr, gain_ref, io_timings = _load_movie_for_motioncorr(
            mp,
            gain_path=gain_path,
            gain_cache=gain_cache,
            eer_grouping=cfg.eer_grouping,
            eer_threads=cfg.eer_threads,
        )
    if data.ndim == 2:
        data = data[None, :, :]
    if cfg.pixel_size_angstrom <= 0.0 and vox_from_hdr is not None:
        cfg.pixel_size_angstrom = vox_from_hdr

    owns = engine is None
    eng = engine if engine is not None else MotionCor3Engine(cfg)
    try:
        res = eng.correct(data, gain_ref=gain_ref)
    finally:
        if owns:
            eng.close()

    stem = mp.stem
    if stem.lower().endswith(".mrc"):
        stem = stem[:-4]
    out_vox = cfg.pixel_size_angstrom * max(1, int(cfg.bin_factor))
    t_wr0 = time.perf_counter()
    sum_path = od / f"{stem}_aligned.mrc"
    write_mrc(sum_path, res.sum_unweighted, voxel_size=out_vox)

    dw_path: Path | None = None
    if res.sum_dose_weighted is not None:
        dw_path = od / f"{stem}_aligned_DW.mrc"
        write_mrc(dw_path, res.sum_dose_weighted, voxel_size=out_vox)
    mrc_write_s = time.perf_counter() - t_wr0

    stage_timings = {
        "disk_read_s": round(float(io_timings.get("disk_read_s", 0.0)), 4),
        "decode_gain_s": round(float(io_timings.get("decode_gain_s", 0.0)), 4),
        "compute_s": round(float(res.elapsed_s), 4),
        "mrc_write_s": round(float(mrc_write_s), 4),
    }

    meta = {
        "movie": str(mp),
        "frames": int(data.shape[0]),
        "shape": [int(data.shape[1]), int(data.shape[2])],
        "output_shape": [int(res.sum_unweighted.shape[0]), int(res.sum_unweighted.shape[1])],
        "backend": res.backend,
        "elapsed_s": res.elapsed_s,
        "stage_timings_s": stage_timings,
        "aiclk_mhz": res.aiclk_mhz,
        "total_motion_px": res.total_motion_px,
        "early_motion_px": res.early_motion_px,
        "late_motion_px": res.late_motion_px,
        "global_shifts_px": res.global_shifts.tolist(),
        "sum_mrc": str(sum_path),
        "dose_weighted_mrc": str(dw_path) if dw_path is not None else None,
        "config": asdict(cfg),
    }
    (od / f"{stem}_shifts.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_motioncorr_command(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    threads: int = 4,
    ranks: int = 1,
    patch_x: int = 5,
    patch_y: int = 5,
    bfactor: float = 150.0,
    dose_per_frame: float | None = None,
    bin_factor: int = 1,
    relion_bin: str | None = None,
    mpirun: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the command to run RELION's built-in CPU MotionCorr implementation."""
    default_bin = "relion_run_motioncorr_mpi" if ranks > 1 else "relion_run_motioncorr"
    exe = relion_bin or shutil.which(default_bin) or default_bin
    out_str = str(out_dir).rstrip("/") + "/"

    cmd: list[str] = []
    if ranks > 1:
        cmd.extend([mpirun or shutil.which("mpirun") or "mpirun", "-n", str(ranks)])
    cmd.extend(
        [
            str(exe),
            "--i",
            str(input_star),
            "--o",
            out_str,
            "--use_own",
            "--j",
            str(threads),
            "--patch_x",
            str(patch_x),
            "--patch_y",
            str(patch_y),
            "--bfactor",
            str(bfactor),
            "--bin_factor",
            str(bin_factor),
        ]
    )
    if dose_per_frame is not None:
        cmd.extend(["--dose_weighting", "--dose_per_frame", str(dose_per_frame)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def run_motioncorr(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    backend: str = "relion",
    dry_run: bool = False,
    child_stdout: Any = None,
    patch_x: int = 5,
    patch_y: int = 5,
    bfactor: float = 150.0,
    dose_per_frame: float | None = None,
    bin_factor: int = 1,
    pixel_size_angstrom: float = 1.0,
    voltage_kv: float = 300.0,
    device_id: int = 0,
    gain_path: str | Path | None = None,
    eer_grouping: int | None = None,
    eer_threads: int = 4,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute (or dry-run) motion correction on Blackhole, CPU, or RELION."""
    if backend in ("blackhole", "cpu"):
        try:
            movies = _discover_movies(input_star)
        except FileNotFoundError:
            if not dry_run:
                raise
            movies = []
        cfg = MotionCorrConfig(
            patch_x=patch_x,
            patch_y=patch_y,
            bfactor=bfactor,
            dose_per_frame=dose_per_frame,
            bin_factor=bin_factor,
            pixel_size_angstrom=pixel_size_angstrom,
            voltage_kv=voltage_kv,
            backend=backend,
            device_id=device_id,
            eer_grouping=eer_grouping,
            eer_threads=eer_threads,
        )
        result: dict[str, Any] = {
            "stage": "motioncorr",
            "backend": backend,
            "status": "dry-run" if dry_run else "ok",
            "input": str(input_star),
            "out": str(out_dir),
            "movies_found": len(movies),
            "config": asdict(cfg),
        }
        if dry_run:
            return result
        if not movies:
            result["status"] = "error"
            result["error"] = f"No MRC or EER movies found at {input_star}"
            return result

        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []
        gain_cache: dict[tuple[str, tuple[int, int] | None, bool], np.ndarray] = {}
        with MotionCor3Engine(cfg) as eng:
            if len(movies) > 1:
                # Overlap CPU disk read + EER decode + gain correction for movie i+1
                # with Blackhole compute + MRC write for movie i.
                with ThreadPoolExecutor(max_workers=1) as io_pool:
                    fut = io_pool.submit(
                        _load_movie_for_motioncorr,
                        movies[0],
                        gain_path=gain_path,
                        gain_cache=gain_cache,
                        eer_grouping=cfg.eer_grouping,
                        eer_threads=cfg.eer_threads,
                    )
                    for idx, mp in enumerate(movies):
                        preloaded = fut.result()
                        if idx + 1 < len(movies):
                            fut = io_pool.submit(
                                _load_movie_for_motioncorr,
                                movies[idx + 1],
                                gain_path=gain_path,
                                gain_cache=gain_cache,
                                eer_grouping=cfg.eer_grouping,
                                eer_threads=cfg.eer_threads,
                            )
                        records.append(
                            correct_movie(
                                mp,
                                out_dir,
                                config=cfg,
                                gain_path=gain_path,
                                engine=eng,
                                gain_cache=gain_cache,
                                preloaded=preloaded,
                            )
                        )
            else:
                records.append(
                    correct_movie(
                        movies[0],
                        out_dir,
                        config=cfg,
                        gain_path=gain_path,
                        engine=eng,
                        gain_cache=gain_cache,
                    )
                )

        # Write RELION-compatible corrected_micrographs.star
        star_rows = [
            {
                "_rlnMicrographName": r["dose_weighted_mrc"] or r["sum_mrc"],
                "_rlnAccumMotionTotal": f"{r['total_motion_px']:.3f}",
                "_rlnAccumMotionEarly": f"{r['early_motion_px']:.3f}",
                "_rlnAccumMotionLate": f"{r['late_motion_px']:.3f}",
            }
            for r in records
        ]
        star_path = Path(out_dir) / "corrected_micrographs.star"
        write_star(
            star_path,
            [
                StarBlock(
                    name="micrographs",
                    columns=[
                        "_rlnMicrographName",
                        "_rlnAccumMotionTotal",
                        "_rlnAccumMotionEarly",
                        "_rlnAccumMotionLate",
                    ],
                    rows=star_rows,
                )
            ],
        )
        result["movies"] = records
        result["output_star"] = str(star_path)
        result["elapsed_s"] = time.perf_counter() - t0
        return result

    cmd = build_motioncorr_command(
        input_star,
        out_dir,
        patch_x=patch_x,
        patch_y=patch_y,
        bfactor=bfactor,
        dose_per_frame=dose_per_frame,
        bin_factor=bin_factor,
        **kwargs,
    )
    result = {
        "stage": "motioncorr",
        "status": "dry-run" if dry_run else "ok",
        "input": str(input_star),
        "out": str(out_dir),
        "command": cmd,
    }
    if dry_run:
        return result
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    try:
        rc = subprocess.call(cmd, stdout=child_stdout)
    except FileNotFoundError:
        result["status"] = "error"
        result["returncode"] = 127
        result["error"] = f"Executable not found: {cmd[0]}. Install RELION or check PATH."
        return result
    result["returncode"] = rc
    if rc != 0:
        result["status"] = "error"
    return result
