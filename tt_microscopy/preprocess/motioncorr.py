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
from typing import Any

import numpy as np

from tt_microscopy.io.mrc import read_mrc, write_mrc
from tt_microscopy.io.star import StarBlock, read_star, write_star
from tt_microscopy.primitives.fft2d_fp32 import FFT2DFP32, find_subpixel_peak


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


def _warp_frames_poly(
    frames: np.ndarray,
    global_shifts: np.ndarray,
    patch_coeffs: np.ndarray,
) -> np.ndarray:
    """Apply combined global + 2D quadratic polynomial warp to all ``T`` frames.

    Uses 1D-factored quadratic evaluation in ``torch`` + ``F.grid_sample``
    (~10x faster than per-frame NumPy meshgrid evaluation), with an exact
    NumPy fallback when ``torch`` is unavailable.
    """
    n_frames, h, w = frames.shape
    try:
        import torch
        import torch.nn.functional as F

        nx = (torch.arange(w, dtype=torch.float32) - 0.5 * w) / max(0.5 * w, 1.0)
        ny = (torch.arange(h, dtype=torch.float32) - 0.5 * h) / max(0.5 * h, 1.0)
        nx2 = nx * nx
        ny2 = ny * ny
        base_x = torch.arange(w, dtype=torch.float32)[None, :]
        base_y = torch.arange(h, dtype=torch.float32)[:, None]
        scale_x = 2.0 / max(w - 1, 1)
        scale_y = 2.0 / max(h - 1, 1)

        out = np.empty((n_frames, h, w), dtype=np.float32)
        for t in range(n_frames):
            c = patch_coeffs[t]
            gx0 = float(global_shifts[t, 0])
            gy0 = float(global_shifts[t, 1])
            ax = (float(c[0, 0]) + gx0) + float(c[0, 2]) * ny + float(c[0, 5]) * ny2
            bx = float(c[0, 1]) + float(c[0, 4]) * ny
            cx = float(c[0, 3]) * nx2
            dx = ax[:, None] + bx[:, None] * nx[None, :] + cx[None, :]

            ay = (float(c[1, 0]) + gy0) + float(c[1, 2]) * ny + float(c[1, 5]) * ny2
            by = float(c[1, 1]) + float(c[1, 4]) * ny
            cy = float(c[1, 3]) * nx2
            dy = ay[:, None] + by[:, None] * nx[None, :] + cy[None, :]

            sx = (base_x - dx).clamp_(0.0, float(w - 1)).mul_(scale_x).sub_(1.0)
            sy = (base_y - dy).clamp_(0.0, float(h - 1)).mul_(scale_y).sub_(1.0)
            grid = torch.stack([sx, sy], dim=-1)[None, :, :, :]
            f_t = torch.from_numpy(np.ascontiguousarray(frames[t], dtype=np.float32))[None, None, :, :]
            out[t] = F.grid_sample(f_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0].numpy()
        return out
    except Exception:
        pass

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    out = np.empty((n_frames, h, w), dtype=np.float32)
    for t in range(n_frames):
        ldx, ldy = eval_patch_polynomial(patch_coeffs[t], xx, yy, h, w)
        ldx += np.float32(global_shifts[t, 0])
        ldy += np.float32(global_shifts[t, 1])
        out[t] = warp_frame_bilinear(frames[t], ldx, ldy)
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
        # Fast-mode FP32 HiFi4 achieves <0.02 px shift error and >=0.999 PCC
        # at ~3x higher throughput than 4-slice Ozaki FP32.
        self.fft = FFT2DFP32(device=self.device, precision="fast")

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

        fy = np.fft.fftfreq(h).astype(np.float32)[None, :, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, None, :]
        # Scale B-factor cleanly to normalized frequency grid (MotionCor3 convention)
        lowpass = np.exp(-0.25 * float(bfactor) * (fx * fx + fy * fy)).astype(np.float32)
        lowpass[0, 0, 0] = 0.0

        for _ in range(max_iter):
            dx_arr = shifts[:, 0].astype(np.float32)[:, None, None]
            dy_arr = shifts[:, 1].astype(np.float32)[:, None, None]
            phase = (-2.0 * np.pi) * (dx_arr * fx + dy_arr * fy)
            ramp = (np.cos(phase) + 1j * np.sin(phase)).astype(np.complex64)
            shifted = spectra * ramp
            sum_spec = np.sum(shifted, axis=0, keepdims=True)
            ref_spec = sum_spec - shifted
            xcorr_batch = ref_spec * np.conj(shifted) * lowpass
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

    def _accumulate_fourier_on_device(
        self,
        frames: np.ndarray,
        shifts: np.ndarray | None,
        out_h: int,
        out_w: int,
        *,
        dose_per_frame: float | None,
        pixel_size_angstrom: float,
        voltage_kv: float,
        bin_factor: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Stream frames through Blackhole ``rfft2_device``, apply separable
        on-device phase shifts and Grant & Grigorieff dose weighting, and
        transfer only the final 1–2 summed micrographs back to host.
        """
        ttnn = self.fft._ttnn
        n_frames, h, w = frames.shape
        w_half = w // 2 + 1
        out_w_half = out_w // 2 + 1
        crop_scale = float(out_h * out_w) / float(h * w)
        do_crop = (out_h != h) or (out_w != w)
        pos_h = (out_h + 1) // 2
        neg_h = out_h - pos_h

        fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]

        use_dw = dose_per_frame is not None and dose_per_frame > 0.0
        neg_inv_2ne_tt: Any = None
        inv_norm_tt: Any = None
        if use_dw:
            assert dose_per_frame is not None
            dfy = np.fft.fftfreq(out_h, d=pixel_size_angstrom * bin_factor).astype(np.float32)[:, None]
            dfx = np.fft.rfftfreq(out_w, d=pixel_size_angstrom * bin_factor).astype(np.float32)[None, :]
            freq = np.sqrt(dfx * dfx + dfy * dfy)
            ne = critical_dose_curve(freq, voltage_kv=voltage_kv)
            neg_inv_2ne = (-1.0 / (2.0 * ne)).astype(np.float32)
            neg_inv_2ne[0, 0] = 0.0  # exp(0) = 1.0 preserves DC
            # Compute normalization 1 / sqrt(sum_t w_t^2) once on host
            doses = (np.arange(1, n_frames + 1, dtype=np.float32) * float(dose_per_frame))[:, None, None]
            w_all = np.exp(doses * neg_inv_2ne[None, :, :]).astype(np.float32)
            inv_norm = (1.0 / np.sqrt(np.maximum(np.sum(w_all * w_all, axis=0), 1e-12))).astype(np.float32)
            neg_inv_2ne_tt = self.fft._to_tt(neg_inv_2ne, tile=True)
            inv_norm_tt = self.fft._to_tt(inv_norm, tile=True)

        sum_r: Any = None
        sum_i: Any = None
        dw_r: Any = None
        dw_i: Any = None

        try:
            for t in range(n_frames):
                xr = self.fft._to_tt(frames[t], tile=True)
                yr, yi = self.fft.rfft2_device(xr, h, w)
                ttnn.deallocate(xr)

                if shifts is not None:
                    dx = float(shifts[t, 0])
                    dy = float(shifts[t, 1])
                    if abs(dx) >= 1e-7 or abs(dy) >= 1e-7:
                        px_ang = (-2.0 * np.pi * dx) * fx
                        py_ang = (-2.0 * np.pi * dy) * fy
                        cx = self.fft._to_tt(np.cos(px_ang), tile=True)
                        sx = self.fft._to_tt(np.sin(px_ang), tile=True)
                        cy = self.fft._to_tt(np.cos(py_ang), tile=True)
                        sy = self.fft._to_tt(np.sin(py_ang), tile=True)
                        tr = ttnn.sub(ttnn.mul(yr, cx), ttnn.mul(yi, sx))
                        ti = ttnn.add(ttnn.mul(yr, sx), ttnn.mul(yi, cx))
                        ttnn.deallocate(yr)
                        ttnn.deallocate(yi)
                        ttnn.deallocate(cx)
                        ttnn.deallocate(sx)
                        yr = ttnn.sub(ttnn.mul(tr, cy), ttnn.mul(ti, sy))
                        yi = ttnn.add(ttnn.mul(tr, sy), ttnn.mul(ti, cy))
                        ttnn.deallocate(tr)
                        ttnn.deallocate(ti)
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
                        assert dose_per_frame is not None
                        wt = ttnn.exp(ttnn.mul(neg_inv_2ne_tt, float((t + 1) * dose_per_frame)))
                        dw_r = ttnn.mul(sr, wt)
                        dw_i = ttnn.mul(si, wt)
                        ttnn.deallocate(wt)
                else:
                    nxt_r = ttnn.add(sum_r, sr)
                    nxt_i = ttnn.add(sum_i, si)
                    ttnn.deallocate(sum_r)
                    ttnn.deallocate(sum_i)
                    sum_r, sum_i = nxt_r, nxt_i
                    if use_dw:
                        assert dose_per_frame is not None
                        wt = ttnn.exp(ttnn.mul(neg_inv_2ne_tt, float((t + 1) * dose_per_frame)))
                        wr = ttnn.mul(sr, wt)
                        wi = ttnn.mul(si, wt)
                        ttnn.deallocate(wt)
                        nxt_dr = ttnn.add(dw_r, wr)
                        nxt_di = ttnn.add(dw_i, wi)
                        ttnn.deallocate(dw_r)
                        ttnn.deallocate(dw_i)
                        ttnn.deallocate(wr)
                        ttnn.deallocate(wi)
                        dw_r, dw_i = nxt_dr, nxt_di
                    ttnn.deallocate(sr)
                    ttnn.deallocate(si)

            sum_spec = (self.fft._from_tt(sum_r) + 1j * self.fft._from_tt(sum_i)).astype(np.complex64, copy=False)
            ttnn.deallocate(sum_r)
            ttnn.deallocate(sum_i)
            sum_unweighted = (self.fft.irfft2(sum_spec, s=(out_h, out_w)) * crop_scale).astype(np.float32)

            sum_dw: np.ndarray | None = None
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
            if neg_inv_2ne_tt is not None:
                ttnn.deallocate(neg_inv_2ne_tt)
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
        if xcf_bin > 1 and h % xcf_bin == 0 and w % xcf_bin == 0 and (self.device is not None or cfg.patch_x > 1 or cfg.patch_y > 1):
            # Fast box-downsampled XCF avoids T full-res 4k FFTs before alignment
            xcf_frames = frames.reshape(n_frames, xcf_h, xcf_bin, xcf_w, xcf_bin).mean(axis=(2, 4))
            xcf_specs = self.fft.rfft2(xcf_frames)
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

            int_gx = np.rint(global_shifts[:, 0]).astype(int)
            int_gy = np.rint(global_shifts[:, 1]).astype(int)
            res_gx = ((global_shifts[:, 0] - int_gx) / float(p_bin)).astype(np.float32)
            res_gy = ((global_shifts[:, 1] - int_gy) / float(p_bin)).astype(np.float32)
            pfy = np.fft.fftfreq(pxh).astype(np.float32)[None, :, None]
            pfx = np.fft.rfftfreq(pxw).astype(np.float32)[None, None, :]
            res_phase = (-2.0 * np.pi) * (res_gx[:, None, None] * pfx + res_gy[:, None, None] * pfy)
            res_ramp = (np.cos(res_phase) + 1j * np.sin(res_phase)).astype(np.complex64)

            patch_shifts = np.zeros((py, px, n_frames, 2), dtype=np.float64)
            centers = np.zeros((py * px, 2), dtype=np.float64)
            idx = 0
            patch_buf = np.empty((n_frames, pxh, pxw), dtype=np.float32)
            for iy, y0 in enumerate(ys):
                for ix, x0 in enumerate(xs):
                    centers[idx, 0] = x0 + 0.5 * patch_w
                    centers[idx, 1] = y0 + 0.5 * patch_h
                    idx += 1
                    for t in range(n_frames):
                        sy0 = int(np.clip(y0 - int_gy[t], 0, h - patch_h))
                        sx0 = int(np.clip(x0 - int_gx[t], 0, w - patch_w))
                        crop = frames[t, sy0 : sy0 + patch_h, sx0 : sx0 + patch_w]
                        if p_bin > 1:
                            patch_buf[t] = crop.reshape(pxh, p_bin, pxw, p_bin).mean(axis=(1, 3))
                        else:
                            patch_buf[t] = crop
                    patch_specs = self.fft.rfft2(patch_buf) * res_ramp
                    local_sh = self._align_spectra_iterative(
                        patch_specs,
                        pxh,
                        pxw,
                        bfactor=cfg.bfactor,
                        max_iter=max(3, cfg.max_iter - 2),
                        tol_px=cfg.tol_px / float(p_bin),
                        search_window=min(cfg.search_window, pxh // 2, pxw // 2),
                    )
                    patch_shifts[iy, ix] = local_sh * float(p_bin)

            # Fit 2D quadratic polynomial per frame (local residual on top of global)
            patch_coeffs = np.zeros((n_frames, 2, 6), dtype=np.float64)
            for t in range(n_frames):
                flat_sh = patch_shifts[:, :, t, :].reshape(py * px, 2)
                patch_coeffs[t] = fit_patch_polynomial(centers, flat_sh, h, w)

            # Single combined warp (global + local polynomial) directly from raw frames
            need_fourier = cfg.bin_factor > 1 or (cfg.dose_per_frame is not None and cfg.dose_per_frame > 0.0)
            warped_stack = _warp_frames_poly(frames, global_shifts, patch_coeffs)
            if not need_fourier:
                sum_unweighted = np.sum(warped_stack, axis=0, dtype=np.float32)
                sum_dw = None
            elif self.device is not None:
                sum_unweighted, sum_dw = self._accumulate_fourier_on_device(
                    warped_stack,
                    None,
                    out_h,
                    out_w,
                    dose_per_frame=cfg.dose_per_frame,
                    pixel_size_angstrom=cfg.pixel_size_angstrom,
                    voltage_kv=cfg.voltage_kv,
                    bin_factor=max(1, int(cfg.bin_factor)),
                )
            else:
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
    """Resolve an input MRC movie, directory of MRC movies, or RELION movies STAR."""
    p = Path(input_path)
    if p.is_dir():
        return sorted(list(p.glob("*.mrc")) + list(p.glob("*.mrcs")))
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


def correct_movie(
    movie_path: str | Path,
    out_dir: str | Path,
    *,
    config: MotionCorrConfig | None = None,
    gain_path: str | Path | None = None,
    engine: MotionCor3Engine | None = None,
) -> dict[str, Any]:
    """Correct one MRC movie file and write corrected sum(s) + shift metadata."""
    mp = Path(movie_path)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    data, hdr = read_mrc(mp)
    if data.ndim == 2:
        data = data[None, :, :]
    cfg = config or MotionCorrConfig()
    if cfg.pixel_size_angstrom <= 0.0:
        cfg.pixel_size_angstrom = hdr.voxel_size[0]

    gain_ref: np.ndarray | None = None
    if gain_path is not None:
        gain_ref, _ = read_mrc(gain_path)

    owns = engine is None
    eng = engine if engine is not None else MotionCor3Engine(cfg)
    try:
        res = eng.correct(data, gain_ref=gain_ref)
    finally:
        if owns:
            eng.close()

    stem = mp.stem
    out_vox = cfg.pixel_size_angstrom * max(1, int(cfg.bin_factor))
    sum_path = od / f"{stem}_aligned.mrc"
    write_mrc(sum_path, res.sum_unweighted, voxel_size=out_vox)

    dw_path: Path | None = None
    if res.sum_dose_weighted is not None:
        dw_path = od / f"{stem}_aligned_DW.mrc"
        write_mrc(dw_path, res.sum_dose_weighted, voxel_size=out_vox)

    meta = {
        "movie": str(mp),
        "frames": int(data.shape[0]),
        "shape": [int(data.shape[1]), int(data.shape[2])],
        "output_shape": [int(res.sum_unweighted.shape[0]), int(res.sum_unweighted.shape[1])],
        "backend": res.backend,
        "elapsed_s": res.elapsed_s,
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
            result["error"] = f"No MRC movies found at {input_star}"
            return result

        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []
        with MotionCor3Engine(cfg) as eng:
            for mp in movies:
                records.append(correct_movie(mp, out_dir, config=cfg, gain_path=gain_path, engine=eng))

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
