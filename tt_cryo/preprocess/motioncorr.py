"""Commercial-safe cryo-EM movie motion correction (Blackhole, CPU, and RELION).

Provides two layers:
1. ``MotionCor3Engine`` / ``correct_movie``: a clean, MIT-licensed patch-based
   movie motion correction implementation (global iterative alignment, 5x5 local
   patch 2D polynomial motion model, Grant & Grigorieff 2015 dose weighting,
   following MotionCor2 by Zheng et al., Nat Methods 2017, and MotionCor3 by the
   CZ Imaging Institute,
   Fourier cropping/binning) accelerated by ``FFT2DFP32`` on Tenstorrent
   Blackhole (or host CPU fallback).
2. ``build_motioncorr_command`` / ``run_motioncorr``: preserves the existing
   RELION ``--use_own`` host-CPU wrapper while routing ``backend="blackhole"``
   or ``backend="cpu"`` through ``MotionCor3Engine``.
"""

from __future__ import annotations

import json
import multiprocessing as mp_mod
import os
import shutil
import subprocess
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tt_cryo.io.eer import (
    load_gain_ref,
    parse_fmint,
    read_eer,
    read_eer_bf16_ds2,
    read_tiff_movie,
)
from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.primitives.device import program_cache_for
from tt_cryo.primitives.fft2d_fp32 import FFT2DFP32, factor_length, find_subpixel_peak

_MOVIE_EXTENSIONS = {".mrc", ".mrcs", ".eer", ".tif", ".tiff"}


@dataclass
class MotionCorrConfig:
    """Configuration for Blackhole / CPU patch-based movie motion correction."""

    patch_x: int = 5
    patch_y: int = 5
    bfactor: float = 150.0
    max_iter: int = 15
    tol_px: float = 0.1
    xcf_bin: int = 2
    bin_factor: int = 1
    pixel_size_angstrom: float = 1.0
    voltage_kv: float = 300.0
    dose_per_frame: float | None = None
    search_window: int = 128
    backend: str = "blackhole"  # "blackhole" | "cpu"
    device_id: int = 0
    fm_ref: int | str = 0  # 0 (first frame), -1 (MotionCor3 native), "middle", or frame idx
    fmint_path: str | None = None
    eer_grouping: int | None = None
    eer_sampling: int = 1
    eer_threads: int = 4
    fold_eer_remainder: bool = True
    rot_gain: int = 0
    flip_gain: int = 0
    invert_gain: bool | None = None  # None = auto (True for .eer, False for .mrc/.tif)
    defect_file: str | None = None
    smooth_trajectory: bool = True
    align_precision: str = "fp32"  # "fp32" (Ozaki FP32 XCF) | "fast"
    frame_doses: list[float] | None = None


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


def _smooth_shifts_mc3(shifts: np.ndarray) -> np.ndarray:
    """Apply UCSF MotionCor3 2-pass endpoint-preserving 3-point temporal smoothing."""
    out = np.asarray(shifts, dtype=np.float64).copy()
    if out.shape[0] < 3:
        return out
    for w in (0.5, 0.4):
        hw = 0.5 * (1.0 - w)
        nxt = out.copy()
        nxt[1:-1] = w * out[1:-1] + hw * (out[:-2] + out[2:])
        out = nxt
    return out


def _resolve_fm_ref(fm_ref: int | str, n_frames: int, *, use_patches: bool) -> int | None:
    """Resolve MotionCor3 ``-FmRef`` reference frame index.

    - ``fm_ref == "middle"`` / ``"mid"`` -> ``n_frames // 2``
    - ``fm_ref < 0`` -> UCSF MotionCor3 native default (unanchored for global 1x1,
      middle frame ``n_frames // 2`` for patch alignment)
    - ``0 <= fm_ref < n_frames`` -> explicit 0-indexed reference frame
    """
    if n_frames <= 0:
        return None
    if isinstance(fm_ref, str):
        s = fm_ref.strip().lower()
        if s in ("middle", "mid"):
            return n_frames // 2
        val = int(s)
    else:
        val = int(fm_ref)
    if val < 0:
        return (n_frames // 2) if use_patches else None
    return min(max(0, val), n_frames - 1)


def _resolve_frame_doses(
    n_frames: int,
    dose_per_frame: float | None,
    frame_doses: Sequence[float] | None,
) -> np.ndarray | None:
    """Return a float64 vector of per-frame doses ``(T,)`` or None if disabled."""
    if frame_doses is not None and len(frame_doses) == n_frames:
        arr = np.asarray(frame_doses, dtype=np.float64)
        if np.any(arr > 0.0):
            return arr
    if dose_per_frame is not None and float(dose_per_frame) > 0.0:
        return np.full((n_frames,), float(dose_per_frame), dtype=np.float64)
    return None


def _tree_sum_dim0(ttnn: Any, x: Any) -> Any:
    """Pairwise FP32 binary-tree sum along ``dim=0`` of ``(T, H, W)``.

    Avoids ``ttnn.sum(..., dim=0)`` which internally accumulates in BF16 on
    Blackhole and introduces >0.1 px peak bias on sparse EER cross-correlations.
    """
    cur = x
    owns = False
    while int(cur.shape[0]) > 1:
        n = int(cur.shape[0])
        half = n // 2
        pair = ttnn.add(cur[:half], cur[half : 2 * half])
        if n % 2 == 1:
            rem = cur[2 * half :]
            nxt = ttnn.concat([pair, rem], dim=0)
            ttnn.deallocate(pair)
            ttnn.deallocate(rem)
        else:
            nxt = pair
        if owns:
            ttnn.deallocate(cur)
        cur = nxt
        owns = True
    return cur


def dose_weight_filter(
    h: int,
    w: int,
    n_frames: int,
    dose_per_frame: float,
    pixel_size_angstrom: float,
    voltage_kv: float = 300.0,
    frame_doses: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute normalized per-frame RFFT2 dose weights of shape ``(T, H, W//2+1)``."""
    fy = np.fft.fftfreq(h, d=pixel_size_angstrom).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w, d=pixel_size_angstrom).astype(np.float32)[None, :]
    freq = np.sqrt(fx * fx + fy * fy)
    ne = critical_dose_curve(freq, voltage_kv=voltage_kv)

    # Cumulative dose at end of each frame t = 1..T
    if frame_doses is not None and len(frame_doses) == n_frames:
        cum = np.cumsum(np.asarray(frame_doses, dtype=np.float64)).astype(np.float32)
        doses = cum[:, None, None]
    else:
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


def fit_patch_polynomial_3d(
    centers_xy: np.ndarray,
    patch_shifts: np.ndarray,
    h: int,
    w: int,
    *,
    ref_frame: int | None = None,
    max_abs_shift: float = 12.0,
) -> np.ndarray:
    """Fit a robust 3D spatial-temporal polynomial (Zheng et al. 2017 Eq. 3).

    Models local residual shifts as quadratic in ``(x, y)`` and cubic in time
    ``t - t_ref`` (18 parameters per axis) with Huber IRLS outlier rejection
    when ``n_frames >= 8``; falls back to Huber-weighted per-frame quadratic
    fitting for shorter stacks. Returns ``(T, 2, 6)`` per-frame spatial coeffs.
    """
    n_patches, n_frames, _ = patch_shifts.shape
    cx = (centers_xy[:, 0] - 0.5 * w) / max(0.5 * w, 1.0)
    cy = (centers_xy[:, 1] - 0.5 * h) / max(0.5 * h, 1.0)
    d_xy = np.stack([np.ones_like(cx), cx, cy, cx * cx, cx * cy, cy * cy], axis=1)  # (P, 6)
    clipped = np.clip(patch_shifts.astype(np.float64, copy=False), -max_abs_shift, max_abs_shift)

    if n_frames < 8 or n_patches < 6:
        coeffs = np.zeros((n_frames, 2, 6), dtype=np.float64)
        reg = 1e-4 * np.eye(6, dtype=np.float64)
        reg[0, 0] = 0.0
        for t in range(n_frames):
            y_t = clipped[:, t, :]
            wt = np.ones(n_patches, dtype=np.float64)
            c = np.zeros((6, 2), dtype=np.float64)
            for _ in range(4):
                dw = d_xy * wt[:, None]
                c = np.linalg.solve(dw.T @ d_xy + reg, dw.T @ y_t)
                err = np.hypot(*(y_t - d_xy @ c).T)
                scale = max(0.5, 1.4826 * float(np.median(err)))
                wt = np.where(err <= 2.0 * scale, 1.0, (2.0 * scale) / (err + 1e-12))
            coeffs[t] = c.T
        return coeffs

    t_ref = (n_frames // 2) if ref_frame is None else int(ref_frame)
    tt = (np.arange(n_frames, dtype=np.float64) - float(t_ref)) / max(float(n_frames), 1.0)
    t_basis = np.stack([tt, tt * tt, tt * tt * tt], axis=1)  # (T, 3)

    # Design matrix A of shape (P*T, 18)
    a_mat = (t_basis[None, :, :, None] * d_xy[:, None, None, :]).reshape(n_patches * n_frames, 18)
    y_mat = clipped.reshape(n_patches * n_frames, 2)
    reg18 = 1e-4 * np.eye(18, dtype=np.float64)
    wt = np.ones(n_patches * n_frames, dtype=np.float64)
    w_sol = np.zeros((18, 2), dtype=np.float64)
    for _ in range(5):
        aw = a_mat * wt[:, None]
        w_sol = np.linalg.solve(aw.T @ a_mat + reg18, aw.T @ y_mat)
        err = np.hypot(*(y_mat - a_mat @ w_sol).T)
        scale = max(0.4, 1.4826 * float(np.median(err)))
        wt = np.where(err <= 2.0 * scale, 1.0, (2.0 * scale) / (err + 1e-12))

    # Expand (18, 2) -> (T, 2, 6)
    w_3 = w_sol.reshape(3, 6, 2)  # (deg, spatial_k, axis)
    coeffs = np.einsum("td,dka->tak", t_basis, w_3)
    return np.ascontiguousarray(coeffs, dtype=np.float64)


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
        from tt_cryo.preprocess._motioncorr_fast import box_downsample_fast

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
    from tt_cryo.preprocess._motioncorr_fast import warp_frame_poly_bf16_fast, warp_frame_poly_fast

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



_MC3_KERNELS_VERSION = "v4_dw_only"

_BAND_EXTRACT_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t r_in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t i_in_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t i_out_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t frame_tile_off = get_common_arg_val<uint32_t>(4);

    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t KT2 = KT * 2u;

    constexpr auto r_in_args = TensorAccessorArgs<2>();
    constexpr auto i_in_args = TensorAccessorArgs<r_in_args.next_compile_time_args_offset()>();
    constexpr auto r_out_args = TensorAccessorArgs<i_in_args.next_compile_time_args_offset()>();
    constexpr auto i_out_args = TensorAccessorArgs<r_out_args.next_compile_time_args_offset()>();
    const auto s_rin = TensorAccessor(r_in_args, r_in_addr, 4096);
    const auto s_iin = TensorAccessor(i_in_args, i_in_addr, 4096);
    const auto s_rout = TensorAccessor(r_out_args, r_out_addr, 4096);
    const auto s_iout = TensorAccessor(i_out_args, i_out_addr, 4096);

    for (uint32_t k = 0; k < num_t; ++k) {
        const uint32_t idx = start_t + k;
        const uint32_t tr = idx / KT2;
        const uint32_t oc = idx - tr * KT2;
        const uint32_t ic = (oc < KT) ? oc : (HT - KT2 + oc);
        const uint32_t src_tile = tr * HT + ic;
        const uint32_t dst_tile = frame_tile_off + idx;

        cb_reserve_back(0, 2);
        const uint32_t l1 = get_write_ptr(0);
        noc_async_read_tile(src_tile, s_rin, l1);
        noc_async_read_tile(src_tile, s_iin, l1 + 4096u);
        noc_async_read_barrier();
        noc_async_write_tile(dst_tile, s_rout, l1);
        noc_async_write_tile(dst_tile, s_iout, l1 + 4096u);
        noc_async_writes_flushed();
        cb_push_back(0, 2);
        cb_pop_front(0, 2);
    }
    noc_async_write_barrier();
}
"""

_ACCUM_DW_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t sr_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t si_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t sum_r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t sum_i_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t step_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t dw_r_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t dw_i_addr = get_common_arg_val<uint32_t>(7);

    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr uint32_t HAS_SHIFT = get_compile_time_arg_val(0);
    constexpr uint32_t N_TC = get_compile_time_arg_val(1);
    constexpr uint32_t DW_ONLY = get_compile_time_arg_val(2);

    constexpr auto a0 = TensorAccessorArgs<3>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();
    constexpr auto a7 = TensorAccessorArgs<a6.next_compile_time_args_offset()>();

    const auto s_sr = TensorAccessor(a0, sr_addr, 4096);
    const auto s_si = TensorAccessor(a1, si_addr, 4096);
    const auto s_sumr = TensorAccessor(a2, sum_r_addr, 4096);
    const auto s_sumi = TensorAccessor(a3, sum_i_addr, 4096);
    const auto s_wt = TensorAccessor(a4, wt_addr, 4096);
    const auto s_step = TensorAccessor(a5, step_addr, 4096);
    const auto s_dwr = TensorAccessor(a6, dw_r_addr, 4096);
    const auto s_dwi = TensorAccessor(a7, dw_i_addr, 4096);

    if constexpr (HAS_SHIFT != 0) {
        const uint32_t cx_addr = get_common_arg_val<uint32_t>(8);
        const uint32_t sx_addr = get_common_arg_val<uint32_t>(9);
        const uint32_t cy_addr = get_common_arg_val<uint32_t>(10);
        const uint32_t sy_addr = get_common_arg_val<uint32_t>(11);
        constexpr auto a8 = TensorAccessorArgs<a7.next_compile_time_args_offset()>();
        constexpr auto a9 = TensorAccessorArgs<a8.next_compile_time_args_offset()>();
        constexpr auto a10 = TensorAccessorArgs<a9.next_compile_time_args_offset()>();
        constexpr auto a11 = TensorAccessorArgs<a10.next_compile_time_args_offset()>();
        const auto s_cx = TensorAccessor(a8, cx_addr, 4096);
        const auto s_sx = TensorAccessor(a9, sx_addr, 4096);
        const auto s_cy = TensorAccessor(a10, cy_addr, 4096);
        const auto s_sy = TensorAccessor(a11, sy_addr, 4096);

        for (uint32_t k = 0; k < num_t; ++k) {
            const uint32_t idx = start_t + k;
            const uint32_t tr = idx / N_TC;
            const uint32_t tc = idx - tr * N_TC;

            cb_reserve_back(0, 1); cb_reserve_back(1, 1);
            cb_reserve_back(2, 1); cb_reserve_back(3, 1);
            cb_reserve_back(4, 1); cb_reserve_back(5, 1);
            cb_reserve_back(6, 1); cb_reserve_back(7, 1);
            cb_reserve_back(8, 1); cb_reserve_back(9, 1);
            cb_reserve_back(10, 1); cb_reserve_back(11, 1);

            noc_async_read_tile(idx, s_sr, get_write_ptr(0));
            noc_async_read_tile(idx, s_si, get_write_ptr(1));
            noc_async_read_tile(idx, s_sumr, get_write_ptr(2));
            noc_async_read_tile(idx, s_sumi, get_write_ptr(3));
            noc_async_read_tile(idx, s_wt, get_write_ptr(4));
            noc_async_read_tile(idx, s_step, get_write_ptr(5));
            noc_async_read_tile(idx, s_dwr, get_write_ptr(6));
            noc_async_read_tile(idx, s_dwi, get_write_ptr(7));
            noc_async_read_tile(tr, s_cx, get_write_ptr(8));
            noc_async_read_tile(tr, s_sx, get_write_ptr(9));
            noc_async_read_tile(tc, s_cy, get_write_ptr(10));
            noc_async_read_tile(tc, s_sy, get_write_ptr(11));
            noc_async_read_barrier();

            cb_push_back(0, 1); cb_push_back(1, 1);
            cb_push_back(2, 1); cb_push_back(3, 1);
            cb_push_back(4, 1); cb_push_back(5, 1);
            cb_push_back(6, 1); cb_push_back(7, 1);
            cb_push_back(8, 1); cb_push_back(9, 1);
            cb_push_back(10, 1); cb_push_back(11, 1);
        }
    } else if constexpr (DW_ONLY != 0) {
        for (uint32_t k = 0; k < num_t; ++k) {
            const uint32_t idx = start_t + k;
            cb_reserve_back(0, 1); cb_reserve_back(1, 1);
            cb_reserve_back(4, 1); cb_reserve_back(5, 1);
            cb_reserve_back(6, 1); cb_reserve_back(7, 1);

            noc_async_read_tile(idx, s_sr, get_write_ptr(0));
            noc_async_read_tile(idx, s_si, get_write_ptr(1));
            noc_async_read_tile(idx, s_wt, get_write_ptr(4));
            noc_async_read_tile(idx, s_step, get_write_ptr(5));
            noc_async_read_tile(idx, s_dwr, get_write_ptr(6));
            noc_async_read_tile(idx, s_dwi, get_write_ptr(7));
            noc_async_read_barrier();

            cb_push_back(0, 1); cb_push_back(1, 1);
            cb_push_back(4, 1); cb_push_back(5, 1);
            cb_push_back(6, 1); cb_push_back(7, 1);
        }
    } else {
        for (uint32_t k = 0; k < num_t; ++k) {
            const uint32_t idx = start_t + k;
            cb_reserve_back(0, 1); cb_reserve_back(1, 1);
            cb_reserve_back(2, 1); cb_reserve_back(3, 1);
            cb_reserve_back(4, 1); cb_reserve_back(5, 1);
            cb_reserve_back(6, 1); cb_reserve_back(7, 1);

            noc_async_read_tile(idx, s_sr, get_write_ptr(0));
            noc_async_read_tile(idx, s_si, get_write_ptr(1));
            noc_async_read_tile(idx, s_sumr, get_write_ptr(2));
            noc_async_read_tile(idx, s_sumi, get_write_ptr(3));
            noc_async_read_tile(idx, s_wt, get_write_ptr(4));
            noc_async_read_tile(idx, s_step, get_write_ptr(5));
            noc_async_read_tile(idx, s_dwr, get_write_ptr(6));
            noc_async_read_tile(idx, s_dwi, get_write_ptr(7));
            noc_async_read_barrier();

            cb_push_back(0, 1); cb_push_back(1, 1);
            cb_push_back(2, 1); cb_push_back(3, 1);
            cb_push_back(4, 1); cb_push_back(5, 1);
            cb_push_back(6, 1); cb_push_back(7, 1);
        }
    }
}
"""

_ACCUM_DW_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t num_t = get_arg_val<uint32_t>(1);
    constexpr uint32_t HAS_SHIFT = get_compile_time_arg_val(0);
    constexpr uint32_t DW_ONLY = get_compile_time_arg_val(1);

    init_sfpu(0, 18);

    for (uint32_t k = 0; k < num_t; ++k) {
        cb_wait_front(0, 1); cb_wait_front(1, 1);
        if constexpr (DW_ONLY == 0) {
            cb_wait_front(2, 1); cb_wait_front(3, 1);
        }
        cb_wait_front(4, 1); cb_wait_front(5, 1);
        cb_wait_front(6, 1); cb_wait_front(7, 1);

        uint32_t zr_cb = 0;
        uint32_t zi_cb = 1;
        if constexpr (HAS_SHIFT != 0) {
            cb_wait_front(8, 1); cb_wait_front(9, 1);
            cb_wait_front(10, 1); cb_wait_front(11, 1);
            cb_reserve_back(12, 1); cb_reserve_back(13, 1);

            tile_regs_acquire();
            copy_tile_to_dst_init_short(8);
            copy_tile(8, 0, 0);   // cx
            copy_tile_to_dst_init_short(10);
            copy_tile(10, 0, 1);  // cy
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0); // cx*cy

            copy_tile_to_dst_init_short(9);
            copy_tile(9, 0, 2);   // sx
            copy_tile_to_dst_init_short(11);
            copy_tile(11, 0, 3);  // sy
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2); // sx*sy
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0); // dst0 = c = cx*cy - sx*sy

            copy_tile_to_dst_init_short(9);
            copy_tile(9, 0, 1);   // sx
            copy_tile_to_dst_init_short(10);
            copy_tile(10, 0, 2);  // cy
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1); // sx*cy

            copy_tile_to_dst_init_short(8);
            copy_tile(8, 0, 2);   // cx
            copy_tile_to_dst_init_short(11);
            copy_tile(11, 0, 3);  // sy
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2); // cx*sy
            add_binary_tile_init();
            add_binary_tile(1, 2, 1); // dst1 = s = sx*cy + cx*sy

            copy_tile_to_dst_init_short(0);
            copy_tile(0, 0, 2);   // yr
            mul_binary_tile_init();
            mul_binary_tile(2, 0, 2); // yr*c
            copy_tile_to_dst_init_short(1);
            copy_tile(1, 0, 3);   // yi
            mul_binary_tile_init();
            mul_binary_tile(3, 1, 3); // yi*s
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 2); // dst2 = zr = yr*c - yi*s

            copy_tile_to_dst_init_short(0);
            copy_tile(0, 0, 3);   // yr
            mul_binary_tile_init();
            mul_binary_tile(3, 1, 3); // yr*s
            copy_tile_to_dst_init_short(1);
            copy_tile(1, 0, 1);   // yi
            mul_binary_tile_init();
            mul_binary_tile(1, 0, 1); // yi*c
            add_binary_tile_init();
            add_binary_tile(3, 1, 3); // dst3 = zi = yr*s + yi*c

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, 12);
            pack_tile(3, 13);
            tile_regs_release();

            cb_pop_front(8, 1); cb_pop_front(9, 1);
            cb_pop_front(10, 1); cb_pop_front(11, 1);
            cb_push_back(12, 1); cb_push_back(13, 1);
            cb_wait_front(12, 1); cb_wait_front(13, 1);
            zr_cb = 12;
            zi_cb = 13;
        }

        // Phase A: sum_r += zr, sum_i += zi
        if constexpr (DW_ONLY == 0) {
            cb_reserve_back(16, 1); cb_reserve_back(17, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(2);
            copy_tile(2, 0, 0);
            copy_tile_to_dst_init_short(zr_cb);
            copy_tile(zr_cb, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);

            copy_tile_to_dst_init_short(3);
            copy_tile(3, 0, 2);
            copy_tile_to_dst_init_short(zi_cb);
            copy_tile(zi_cb, 0, 3);
            add_binary_tile_init();
            add_binary_tile(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 16);
            pack_tile(2, 17);
            tile_regs_release();
            cb_push_back(16, 1); cb_push_back(17, 1);
        }

        // Phase B: wt *= step; dw_r += zr*wt; dw_i += zi*wt
        cb_reserve_back(18, 1); cb_reserve_back(19, 1); cb_reserve_back(20, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(4);
        copy_tile(4, 0, 0);
        copy_tile_to_dst_init_short(5);
        copy_tile(5, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0); // dst0 = wt_new

        copy_tile_to_dst_init_short(zr_cb);
        copy_tile(zr_cb, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1); // zr * wt_new
        copy_tile_to_dst_init_short(6);
        copy_tile(6, 0, 2);
        add_binary_tile_init();
        add_binary_tile(2, 1, 2); // dst2 = dw_r_new

        copy_tile_to_dst_init_short(zi_cb);
        copy_tile(zi_cb, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1); // zi * wt_new
        copy_tile_to_dst_init_short(7);
        copy_tile(7, 0, 3);
        add_binary_tile_init();
        add_binary_tile(3, 1, 3); // dst3 = dw_i_new

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 18);
        pack_tile(2, 19);
        pack_tile(3, 20);
        tile_regs_release();
        cb_push_back(18, 1); cb_push_back(19, 1); cb_push_back(20, 1);

        if constexpr (HAS_SHIFT != 0) {
            cb_pop_front(12, 1); cb_pop_front(13, 1);
        }
        cb_pop_front(0, 1); cb_pop_front(1, 1);
        if constexpr (DW_ONLY == 0) {
            cb_pop_front(2, 1); cb_pop_front(3, 1);
        }
        cb_pop_front(4, 1); cb_pop_front(5, 1);
        cb_pop_front(6, 1); cb_pop_front(7, 1);
    }
}
"""

_ACCUM_DW_WRITER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t sum_r_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t sum_i_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t dw_r_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t dw_i_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr uint32_t DW_ONLY = get_compile_time_arg_val(0);
    constexpr auto a0 = TensorAccessorArgs<1>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    const auto s_sumr = TensorAccessor(a0, sum_r_addr, 4096);
    const auto s_sumi = TensorAccessor(a1, sum_i_addr, 4096);
    const auto s_wt = TensorAccessor(a2, wt_addr, 4096);
    const auto s_dwr = TensorAccessor(a3, dw_r_addr, 4096);
    const auto s_dwi = TensorAccessor(a4, dw_i_addr, 4096);

    for (uint32_t k = 0; k < num_t; ++k) {
        const uint32_t idx = start_t + k;
        if constexpr (DW_ONLY == 0) {
            cb_wait_front(16, 1); cb_wait_front(17, 1);
        }
        cb_wait_front(18, 1); cb_wait_front(19, 1); cb_wait_front(20, 1);

        if constexpr (DW_ONLY == 0) {
            noc_async_write_tile(idx, s_sumr, get_read_ptr(16));
            noc_async_write_tile(idx, s_sumi, get_read_ptr(17));
        }
        noc_async_write_tile(idx, s_wt, get_read_ptr(18));
        noc_async_write_tile(idx, s_dwr, get_read_ptr(19));
        noc_async_write_tile(idx, s_dwi, get_read_ptr(20));
        noc_async_writes_flushed();

        if constexpr (DW_ONLY == 0) {
            cb_pop_front(16, 1); cb_pop_front(17, 1);
        }
        cb_pop_front(18, 1); cb_pop_front(19, 1); cb_pop_front(20, 1);
    }
    noc_async_write_barrier();
}
"""


def _ensure_mc3_kernels() -> tuple[str, str, str, str]:
    base = Path.home() / ".cache" / "tt-cryo" / "kernels"
    kdir = base / f"mc3_fused_{_MC3_KERNELS_VERSION}"
    kdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in (
        ("band_extract.cpp", _BAND_EXTRACT_READER_SRC),
        ("accum_dw_reader.cpp", _ACCUM_DW_READER_SRC),
        ("accum_dw_compute.cpp", _ACCUM_DW_COMPUTE_SRC),
        ("accum_dw_writer.cpp", _ACCUM_DW_WRITER_SRC),
    ):
        fp = kdir / name
        if not fp.exists() or fp.read_text(encoding="utf-8") != content:
            fp.write_text(content, encoding="utf-8")
        paths.append(str(fp))
    return paths[0], paths[1], paths[2], paths[3]


_MALLOC_TUNED = False
_PREPROCESS_KERNELS_SRC = Path(__file__).resolve().parent / "kernels"


def _configure_host_malloc() -> None:
    """Keep large host frame staging buffers in glibc heap to avoid per-frame mmap/page-fault stalls."""
    global _MALLOC_TUNED
    if _MALLOC_TUNED:
        return
    _MALLOC_TUNED = True
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        libc.mallopt(-3, 128 * 1024 * 1024)  # M_MMAP_THRESHOLD = 128 MB
        libc.mallopt(-1, -1)                 # M_TRIM_THRESHOLD = disabled
    except Exception:
        pass


def _preprocess_kernel_dir(name: str) -> Path:
    """Return a stable content-hashed cache path for `tt_cryo/preprocess/kernels/<name>`."""
    import hashlib
    import shutil
    import tempfile

    src_dir = _PREPROCESS_KERNELS_SRC / name
    root_env = os.environ.get("TT_CRYO_KERNEL_CACHE")
    if root_env is None:
        root_env = os.environ.get("TT_RELION_KERNEL_CACHE", "1")
    if root_env in ("", "0"):
        return src_dir
    root = Path("~/.cache/tt-cryo/kernels" if root_env == "1" else root_env).expanduser()
    files = sorted(fp for fp in src_dir.iterdir() if fp.is_file())
    h = hashlib.sha256()
    for fp in files:
        h.update(fp.name.encode() + b"\0" + fp.read_bytes() + b"\0")
    dst = root / h.hexdigest()[:20] / name
    if dst.is_dir():
        return dst
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=dst.parent, prefix=".new-"))
        for fp in files:
            shutil.copyfile(fp, tmp / fp.name)
        os.chmod(tmp, 0o755)
        try:
            os.rename(tmp, dst)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
    except OSError:
        pass
    return dst if dst.is_dir() else src_dir


def default_num_command_queues() -> int:
    """Return configured command queue count (TT_CRYO_NUM_CQS, default 2; 1 forces 1-CQ fallback)."""
    raw = os.environ.get("TT_CRYO_NUM_CQS", "2").strip()
    try:
        v = int(raw)
        return 1 if v <= 1 else 2
    except ValueError:
        return 2


def has_multi_cq(device: Any) -> bool:
    """Return True if `device` was opened with >= 2 command queues and TT_CRYO_NUM_CQS != 1."""
    if device is None or default_num_command_queues() < 2:
        return False
    fn = getattr(device, "num_hw_cqs", None)
    if callable(fn):
        try:
            return int(fn()) >= 2
        except Exception:
            pass
    try:
        import ttnn

        ev = ttnn.record_event(device, 1)
        ttnn.event_synchronize(ev)
        return True
    except Exception:
        return False


def open_device_2cq(chip: int = 0, *, num_command_queues: int | None = None) -> Any:
    """Open one Blackhole chip with 2 command queues by default (graceful 1-CQ fallback)."""
    from tt_cryo.primitives.device import guard_concat, pin

    _configure_host_malloc()
    pin(chip)
    import ttnn

    guard_concat(ttnn)
    req_cqs = default_num_command_queues() if num_command_queues is None else int(num_command_queues)
    if req_cqs >= 2:
        try:
            return ttnn.open_device(device_id=0, num_command_queues=2)
        except Exception:
            pass
    return ttnn.open_device(device_id=0)


def _iter_bf16_host_tensors(
    frames: Iterable[np.ndarray],
    h: int,
    w: int,
    torch_mod: Any,
    ttnn: Any,
    *,
    n_ring: int = 4,
) -> Iterable[Any]:
    """Convert float32/u16-bf16 frames into ROW_MAJOR bf16 host tensors using a reusable ring buffer."""
    from tt_cryo.preprocess._motioncorr_fast import f32_to_bf16_fast

    ring: list[np.ndarray] = [np.empty((h, w), dtype=np.uint16) for _ in range(max(2, n_ring))]
    slot = 0
    for f in frames:
        if isinstance(f, np.ndarray) and f.dtype == np.uint16 and f.flags.c_contiguous:
            t_bf = torch_mod.from_numpy(f).view(torch_mod.bfloat16).reshape(h, w)
        else:
            buf = ring[slot]
            slot = (slot + 1) % len(ring)
            u16 = f32_to_bf16_fast(f, out=buf)
            if u16 is not None:
                t_bf = torch_mod.from_numpy(u16).view(torch_mod.bfloat16).reshape(h, w)
            else:
                t_bf = torch_mod.from_numpy(np.ascontiguousarray(f, dtype=np.float32)).reshape(h, w).to(torch_mod.bfloat16)
        yield ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)


class MotionCor3Engine:
    """Reusable, persistent-device movie motion correction engine."""

    def __init__(self, config: MotionCorrConfig | None = None, *, device: Any = None) -> None:
        _configure_host_malloc()
        self.config = config or MotionCorrConfig()
        self._owns_device = False
        self.device = device
        if self.device is None and self.config.backend == "blackhole":
            self.device = open_device_2cq(self.config.device_id)
            self._owns_device = True
        self._multi_cq = has_multi_cq(self.device)
        self._mc3_kernel_paths: tuple[str, str, str, str] | None = (
            _ensure_mc3_kernels() if self.device is not None else None
        )
        # Fast-mode HiFi4 4k FFTs for forward/inverse transform throughput;
        # Ozaki FP32 for XCF alignment to eliminate TF32 peak bias on sparse EER.
        self.fft = FFT2DFP32(device=self.device, precision="fast")
        self.fft_align = (
            FFT2DFP32(device=self.device, precision="fp32")
            if (self.device is not None and self.config.align_precision == "fp32")
            else self.fft
        )
        self._corner_dft_cache: dict[tuple[int, int, int, int], tuple[Any, Any, Any, Any]] = {}
        self._sp_freq_cache: dict[tuple[int, int, int], tuple[Any, ...]] = {}
        self._sp_dw_cache: dict[tuple[Any, ...], tuple[Any, dict[float, Any]]] = {}
        self._acc_freq_cache: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self._acc_dw_cache: dict[tuple[Any, ...], tuple[Any, Any, dict[float, Any]]] = {}
        self._prog_meta_cache: dict[tuple[Any, ...], Any] = {}
        self._lp_cache: dict[tuple[Any, ...], Any] = {}

    def close(self) -> None:
        if self.device is not None:
            ttnn = self.fft._ttnn
            for entry in self._corner_dft_cache.values():
                for sl_tuple in entry:
                    if isinstance(sl_tuple, tuple):
                        for t in sl_tuple:
                            ttnn.deallocate(t)
                    else:
                        ttnn.deallocate(sl_tuple)
            self._corner_dft_cache.clear()
            for tup in self._sp_freq_cache.values():
                for t_c in tup:
                    ttnn.deallocate(t_c)
            self._sp_freq_cache.clear()
            for inv_t, sw_map in self._sp_dw_cache.values():
                ttnn.deallocate(inv_t)
                for st in sw_map.values():
                    ttnn.deallocate(st)
            self._sp_dw_cache.clear()
            for fx_t, fy_t in self._acc_freq_cache.values():
                ttnn.deallocate(fx_t)
                ttnn.deallocate(fy_t)
            self._acc_freq_cache.clear()
            for sw_t, inv_t, sw_map in self._acc_dw_cache.values():
                if sw_t is not None:
                    ttnn.deallocate(sw_t)
                if inv_t is not None:
                    ttnn.deallocate(inv_t)
                for st in sw_map.values():
                    if st is not sw_t:
                        ttnn.deallocate(st)
            self._acc_dw_cache.clear()
            for t_lp in self._lp_cache.values():
                ttnn.deallocate(t_lp)
            self._lp_cache.clear()
        if self._owns_device and self.device is not None:
            import ttnn

            ttnn.close_device(self.device)
            self.device = None
            self._owns_device = False

    def __enter__(self) -> MotionCor3Engine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _extract_band_into_slot(
        self,
        r2d: Any,
        i2d: Any,
        band_r_tt: Any,
        band_i_tt: Any,
        t: int,
        h: int,
        k_band: int,
    ) -> None:
        """Copy corner band tiles from `(w_keep, h)` directly into frame `t` of `(n_frames, k_band, 2*k_band)`."""
        ttnn = self.fft._ttnn
        from tt_cryo.primitives import core_split

        assert self._mc3_kernel_paths is not None
        band_path = self._mc3_kernel_paths[0]
        ht = h // 32
        kt = k_band // 32
        n_tiles = kt * (2 * kt)
        frame_tile_off = t * n_tiles
        mkey = ("extract_band", n_tiles)
        meta = self._prog_meta_cache.get(mkey)
        if meta is None:
            grid_sz = self.device.compute_with_storage_grid_size()
            _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(grid_sz, n_tiles, 0)
            cb0 = ttnn.CBDescriptor(
                total_size=4 * 4096,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)],
            )
            rt = ttnn.RuntimeArgs()
            first = 0
            for group, per in ((cg1, w1), (cg2, w2)):
                for cr in group.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            rt[cx][cy] = [first, per]
                            first += per
            meta = (grid, cb0, rt)
            self._prog_meta_cache[mkey] = meta
        grid, cb0, rt = meta
        ct = (
            [ht, kt]
            + list(ttnn.TensorAccessorArgs(r2d).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(i2d).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(band_r_tt).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(band_i_tt).get_compile_time_args())
        )
        k_r = ttnn.KernelDescriptor(
            kernel_source=band_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct,
            common_runtime_args=[
                r2d.buffer_address(),
                i2d.buffer_address(),
                band_r_tt.buffer_address(),
                band_i_tt.buffer_address(),
                frame_tile_off,
            ],
            runtime_args=rt,
            config=ttnn.ReaderConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r], semaphores=[], cbs=[cb0])
        ttnn.generic_op([r2d, i2d, band_r_tt, band_i_tt], prog)

    def _accum_dw_fused(
        self,
        sr: Any,
        si: Any,
        sum_r: Any,
        sum_i: Any,
        wt: Any,
        step: Any,
        dw_r: Any,
        dw_i: Any,
        *,
        cx: Any | None = None,
        sx: Any | None = None,
        cy: Any | None = None,
        sy: Any | None = None,
        n_tc: int = 1,
        dw_only: bool = False,
    ) -> None:
        """Fused FP32 in-place `(optional phase shift) + sum += z; wt *= step; dw += z * wt`."""
        ttnn = self.fft._ttnn
        from tt_cryo.primitives import core_split

        assert self._mc3_kernel_paths is not None
        _, r_path, c_path, w_path = self._mc3_kernel_paths
        has_shift = 1 if (cx is not None and sx is not None and cy is not None and sy is not None) else 0
        vol = 1
        for d in sr.shape:
            vol *= int(d)
        n_tiles = vol // 1024
        mkey = ("accum_dw_fused", n_tiles, has_shift)
        meta = self._prog_meta_cache.get(mkey)
        if meta is None:
            grid_sz = self.device.compute_with_storage_grid_size()
            _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(grid_sz, n_tiles, 0)

            def _cb(idx: int, depth: int = 2) -> Any:
                return ttnn.CBDescriptor(
                    total_size=depth * 4096,
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)],
                )

            cbs = [_cb(i, 2) for i in range(8)] + [_cb(i, 2) for i in (16, 17, 18, 19, 20)]
            if has_shift:
                cbs += [_cb(i, 2) for i in (8, 9, 10, 11)] + [_cb(12, 1), _cb(13, 1)]

            rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            first = 0
            for group, per in ((cg1, w1), (cg2, w2)):
                for cr in group.ranges():
                    for cx_i in range(cr.start.x, cr.end.x + 1):
                        for cy_i in range(cr.start.y, cr.end.y + 1):
                            rt_r[cx_i][cy_i] = [first, per]
                            rt_c[cx_i][cy_i] = [first, per]
                            rt_w[cx_i][cy_i] = [first, per]
                            first += per
            c_cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
            c_modes = [ttnn.UnpackToDestMode.Default] * 64
            for _ci in range(21):
                c_modes[_ci] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c_cfg.unpack_to_dest_mode = c_modes
            meta = (grid, cbs, rt_r, rt_c, rt_w, c_cfg)
            self._prog_meta_cache[mkey] = meta
        grid, cbs, rt_r, rt_c, rt_w, c_cfg = meta

        in_tensors = [sr, si, sum_r, sum_i, wt, step, dw_r, dw_i]
        if has_shift:
            in_tensors += [cx, sx, cy, sy]
        acc_tensors = in_tensors if has_shift else (in_tensors + [sr, sr, sr, sr])

        dw_flag = 1 if dw_only else 0
        ct_r = [has_shift, n_tc, dw_flag]
        for ten in acc_tensors:
            ct_r += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())
        common_r = [ten.buffer_address() for ten in acc_tensors]

        out_tensors = [sum_r, sum_i, wt, dw_r, dw_i]
        ct_w: list[int] = [dw_flag]
        for ten in out_tensors:
            ct_w += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())
        common_w = [ten.buffer_address() for ten in out_tensors]

        k_r = ttnn.KernelDescriptor(
            kernel_source=r_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=common_r,
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=c_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[has_shift, dw_flag],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=c_cfg,
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=w_path,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_w,
            common_runtime_args=common_w,
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs)
        ttnn.generic_op(in_tensors, prog)

    def _iter_tilized_frames_device(
        self,
        host_iter: Iterable[Any],
        h: int,
        w1: int,
        w2: int,
    ) -> Iterable[Any]:
        """Yield tilized `(h, w1, w2)` bf16 device tensors, overlapping H2D on CQ1 when 2-CQ is active."""
        ttnn = self.fft._ttnn
        if not self._multi_cq:
            rm_bf_dev: Any = None
            try:
                for rm_host in host_iter:
                    if rm_bf_dev is None:
                        rm_bf_dev = rm_host.to(self.device)
                    else:
                        ttnn.copy_host_to_device_tensor(rm_host, rm_bf_dev)
                    yield ttnn.tilize(ttnn.reshape(rm_bf_dev, (h, w1, w2)))
            finally:
                if rm_bf_dev is not None:
                    ttnn.deallocate(rm_bf_dev)
            return

        it = iter(host_iter)
        try:
            first_host = next(it)
        except StopIteration:
            return

        bufs: list[Any] = [
            ttnn.allocate_tensor_on_device(
                first_host.shape,
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.device,
                ttnn.DRAM_MEMORY_CONFIG,
            ),
            ttnn.allocate_tensor_on_device(
                first_host.shape,
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                self.device,
                ttnn.DRAM_MEMORY_CONFIG,
            ),
        ]
        ev_h2d: list[Any] = [None, None]
        ev_tilize: list[Any] = [None, None]
        try:
            ttnn.copy_host_to_device_tensor(first_host, bufs[0], cq_id=1)
            ev_h2d[0] = ttnn.record_event(self.device, 1)

            cur = 0
            while True:
                ttnn.wait_for_event(0, ev_h2d[cur])
                tl_bf = ttnn.tilize(ttnn.reshape(bufs[cur], (h, w1, w2)))
                ev_tilize[cur] = ttnn.record_event(self.device, 0)

                nxt = 1 - cur
                has_nxt = True
                try:
                    nxt_host = next(it)
                except StopIteration:
                    has_nxt = False

                if has_nxt:
                    if ev_tilize[nxt] is not None:
                        ttnn.wait_for_event(1, ev_tilize[nxt])
                    ttnn.copy_host_to_device_tensor(nxt_host, bufs[nxt], cq_id=1)
                    ev_h2d[nxt] = ttnn.record_event(self.device, 1)

                yield tl_bf
                if not has_nxt:
                    break
                cur = nxt
        finally:
            ttnn.synchronize_device(self.device)
            for b in bufs:
                ttnn.deallocate(b)

    def _box_downsample_2x_device(
        self,
        src_rm: Any,
        dst_tl: Any,
        h: int,
        w: int,
        w1_ds2: int,
        w2_ds2: int,
    ) -> None:
        """2x2 box downsample `src_rm (H, W)` bf16 ROW_MAJOR -> `dst_tl (H/2, w1_ds2, w2_ds2)` bf16 TILE."""
        ttnn = self.fft._ttnn
        from tt_cryo.primitives import core_split

        kdir = _preprocess_kernel_dir("box_downsample_2x")
        h2 = h // 2
        tpr = (w1_ds2 // 32) * (w2_ds2 // 32)
        grid_sz = self.device.compute_with_storage_grid_size()
        _, grid, cg1, cg2, r1, r2 = core_split.split_work_to_cores(grid_sz, h2, 0)

        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * 2048,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
            )
            for i in (0, 1, 2, 3, 16)
        ]
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * (w * 2),
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat16, page_size=w * 2)],
            )
        )
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        y_off = 0
        for grp, per in ((cg1, r1), (cg2, r2)):
            for cr in grp.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [y_off, per]
                        rt_c[cx][cy] = [y_off * tpr, per * tpr]
                        rt_w[cx][cy] = [y_off * tpr, per * tpr]
                        y_off += per

        ct_r = [h, w, w1_ds2, w2_ds2] + list(ttnn.TensorAccessorArgs(src_rm).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(dst_tl).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[src_rm.buffer_address()],
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_w,
                    common_runtime_args=[dst_tl.buffer_address()],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([src_rm, dst_tl], prog)

    def _box_downsample_tl_to_rm_device(
        self,
        ds2_tl: Any,
        dst_rm: Any,
        h4: int,
        w4: int,
        w1_ds2: int,
        w2_ds2: int,
    ) -> None:
        """2x2 box downsample `ds2_tl (2*h4, w1_ds2, w2_ds2)` bf16 TILE -> `dst_rm (h4, w4)` bf16 ROW_MAJOR."""
        ttnn = self.fft._ttnn
        from tt_cryo.primitives import core_split

        kdir = _preprocess_kernel_dir("box_downsample_tl_to_rm")
        tpr2 = (w1_ds2 // 32) * (w2_ds2 // 32)
        otpr = w4 // 1024
        grid_sz = self.device.compute_with_storage_grid_size()
        _, grid, cg1, cg2, r1, r2 = core_split.split_work_to_cores(grid_sz, h4, 0)

        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * 2048,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
            )
            for i in (0, 1, 2, 3, 16)
        ]
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * tpr2 * 2048,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat16, page_size=2048)],
            )
        )
        if otpr > 1:
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=w4 * 2,
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.bfloat16, page_size=w4 * 2)],
                )
            )
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        y_off = 0
        for grp, per in ((cg1, r1), (cg2, r2)):
            for cr in grp.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx][cy] = [y_off, per]
                        rt_c[cx][cy] = [y_off * otpr, per * otpr]
                        rt_w[cx][cy] = [y_off, per]
                        y_off += per

        ct_r = [w1_ds2, w2_ds2] + list(ttnn.TensorAccessorArgs(ds2_tl).get_compile_time_args())
        ct_w = [w4] + list(ttnn.TensorAccessorArgs(dst_rm).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[ds2_tl.buffer_address()],
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_w,
                    common_runtime_args=[dst_rm.buffer_address()],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([ds2_tl, dst_rm], prog)

    def _box_downsample_4x_device(
        self,
        src_rm: Any,
        dst_tl: Any,
        dst_rm: Any,
        h: int,
        w: int,
        w1_ds4: int,
        w2_ds4: int,
    ) -> None:
        """Fused 4x4 box downsample `(H, W)` bf16 RM -> `(H/4, w1_ds4, w2_ds4)` bf16 TILE + `(H/4, W/4)` bf16 RM."""
        ttnn = self.fft._ttnn
        from tt_cryo.primitives import core_split

        h4, w4 = h // 4, w // 4
        mkey = ("box_downsample_4x", h, w, w1_ds4, w2_ds4)
        meta = self._prog_meta_cache.get(mkey)
        if meta is None:
            kdir = _preprocess_kernel_dir("box_downsample_4x")
            tpr = (w1_ds4 // 32) * (w2_ds4 // 32)
            grid_sz = self.device.compute_with_storage_grid_size()
            _, grid, cg1, cg2, r1, r2 = core_split.split_work_to_cores(grid_sz, h4, 0)
            cbs = [
                ttnn.CBDescriptor(
                    total_size=2 * 2048,
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
                )
                for i in (0, 1, 2, 3, 16)
            ]
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=4 * (w * 2),
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=4, data_format=ttnn.bfloat16, page_size=w * 2)],
                )
            )
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=w4 * 2,
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.bfloat16, page_size=w4 * 2)],
                )
            )
            rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            y_off = 0
            for grp, per in ((cg1, r1), (cg2, r2)):
                for cr in grp.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            rt_r[cx][cy] = [y_off, per]
                            rt_c[cx][cy] = [y_off * tpr, per * tpr]
                            rt_w[cx][cy] = [y_off, per]
                            y_off += per
            meta = (kdir, grid, cbs, rt_r, rt_c, rt_w)
            self._prog_meta_cache[mkey] = meta
        kdir, grid, cbs, rt_r, rt_c, rt_w = meta

        ct_r = [h, w, w1_ds4, w2_ds4] + list(ttnn.TensorAccessorArgs(src_rm).get_compile_time_args())
        ct_w = (
            [w4, w1_ds4, w2_ds4]
            + list(ttnn.TensorAccessorArgs(dst_tl).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(dst_rm).get_compile_time_args())
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[src_rm.buffer_address()],
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_w,
                    common_runtime_args=[dst_tl.buffer_address(), dst_rm.buffer_address()],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([src_rm, dst_tl, dst_rm], prog)

    def _warp_frame_poly_device(
        self,
        src_rm: Any,
        dst_tl: Any,
        h: int,
        w: int,
        w1: int,
        w2: int,
        coeffs: np.ndarray,
        gx0: float,
        gy0: float,
    ) -> None:
        """On-device 2D quadratic polynomial bilinear frame warp: `(H, W)` bf16 RM -> `(H, w1, w2)` bf16 TILE."""
        ttnn = self.fft._ttnn
        from tt_cryo.primitives import core_split

        mkey = ("warp_frame_poly", h, w, w1, w2)
        meta = self._prog_meta_cache.get(mkey)
        if meta is None:
            kdir = _preprocess_kernel_dir("warp_frame_poly")
            tpr = (w1 // 32) * (w2 // 32)
            grid_sz = self.device.compute_with_storage_grid_size()
            _, grid, cg1, cg2, r1, r2 = core_split.split_work_to_cores(grid_sz, h, 0)
            cbs = [
                ttnn.CBDescriptor(
                    total_size=2 * 2048,
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
                )
                for i in (0, 1, 2, 3, 4, 5, 16)
            ]
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=2048,
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=6, data_format=ttnn.bfloat16, page_size=2048)],
                )
            )
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=16 * (w * 2),
                    core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=7, data_format=ttnn.bfloat16, page_size=w * 2)],
                )
            )
            rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            y_off = 0
            for grp, per in ((cg1, r1), (cg2, r2)):
                for cr in grp.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            rt_r[cx][cy] = [y_off, per]
                            rt_c[cx][cy] = [y_off * tpr, per * tpr]
                            rt_w[cx][cy] = [y_off * tpr, per * tpr]
                            y_off += per
            meta = (kdir, grid, cbs, rt_r, rt_c, rt_w)
            self._prog_meta_cache[mkey] = meta
        kdir, grid, cbs, rt_r, rt_c, rt_w = meta

        def _i32_u32(val: float) -> int:
            return int(round(val)) & 0xFFFFFFFF

        half_h = max(0.5 * float(h), 1.0)
        half_w = max(0.5 * float(w), 1.0)
        inv_hh = 1.0 / half_h
        inv_hw = 1.0 / half_w
        c0 = coeffs[0]
        c1 = coeffs[1]
        a_args = [
            _i32_u32(float(c0[0] + gx0) * (1 << 16)),
            _i32_u32(float(c0[1]) * inv_hw * (1 << 20)),
            _i32_u32(float(c0[2]) * inv_hh * (1 << 20)),
            _i32_u32(float(c0[3]) * inv_hw * inv_hw * (1 << 30)),
            _i32_u32(float(c0[4]) * inv_hw * inv_hh * (1 << 30)),
            _i32_u32(float(c0[5]) * inv_hh * inv_hh * (1 << 30)),
            _i32_u32(float(c1[0] + gy0) * (1 << 16)),
            _i32_u32(float(c1[1]) * inv_hw * (1 << 20)),
            _i32_u32(float(c1[2]) * inv_hh * (1 << 20)),
            _i32_u32(float(c1[3]) * inv_hw * inv_hw * (1 << 30)),
            _i32_u32(float(c1[4]) * inv_hw * inv_hh * (1 << 30)),
            _i32_u32(float(c1[5]) * inv_hh * inv_hh * (1 << 30)),
        ]



        ct_r = [h, w, w1, w2] + list(ttnn.TensorAccessorArgs(src_rm).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(dst_tl).get_compile_time_args())
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_r,
                    common_runtime_args=[src_rm.buffer_address()] + a_args,
                    runtime_args=rt_r,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=[],
                    common_runtime_args=[],
                    runtime_args=rt_c,
                    config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(kdir / "writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=grid,
                    compile_time_args=ct_w,
                    common_runtime_args=[dst_tl.buffer_address()],
                    runtime_args=rt_w,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        ttnn.generic_op([src_rm, dst_tl], prog)

    def _correct_patch_on_device(
        self,
        frames: np.ndarray,
        cfg: MotionCorrConfig,
        eff_doses: np.ndarray | None,
        anchor_ref: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """On-device 5x5 patch alignment + warp pipeline:
        - Stage 1: Overlapped CPU 2x2+4x4 downsample -> 2-CQ 2048^2 rfft2 -> global align (k_band=384).
        - Stage 2: Crop 5x5 patches from ds4 -> band-limited batched patch align on device -> 3D poly fit.
        - Stage 3: 2-CQ ping-pong raw frame H2D overlapped 100% behind CQ0 warp_frame_poly + 4096^2 rfft2 + fused DW accum.
        """
        ttnn = self.fft._ttnn
        torch_mod = self.fft._torch
        from tt_cryo.preprocess._motioncorr_fast import box_downsample_fast, box_ds2_bf16_and_ds4_f32_fast, f32_to_bf16_fast

        n_frames, h, w = frames.shape
        h2, w2_img = h // 2, w // 2
        h4, w4_img = h // 4, w // 4
        w1_full, w2_full = factor_length(w)
        h1_full, h2_full = factor_length(h)
        w1_ds2, w2_ds2 = factor_length(w2_img)
        w_half_ds2 = w2_img // 2 + 1
        w2_keep_ds2 = min(w2_ds2, (w_half_ds2 + w1_ds2 - 1) // w1_ds2)
        w_keep_ds2 = w2_keep_ds2 * w1_ds2
        k_band = min(384, (h2 // 2) & ~31, (w2_img // 2) & ~31)

        py, px = int(cfg.patch_y), int(cfg.patch_x)
        patch_h = 1024
        patch_w = 1024
        p_bin = 4
        pxh, pxw = patch_h // p_bin, patch_w // p_bin
        ys = np.linspace(0, h - patch_h, py).round().astype(int)
        xs = np.linspace(0, w - patch_w, px).round().astype(int)
        local_sw = max(4, min(cfg.search_window, max(4, 16 // p_bin), pxh // 4, pxw // 4))
        patch_ref = anchor_ref if anchor_ref is not None else (n_frames // 2)

        raw_bufs: list[Any] = []
        band_r_tt: Any = None
        band_i_tt: Any = None
        warped_tl: Any = None
        unw_tl: Any = None
        sum_r: Any = None
        sum_i: Any = None
        dw_r: Any = None
        dw_i: Any = None
        wt_tt: Any = None

        try:
            # Stage 1: Overlapped CPU ds2+ds4 -> 2-CQ 2048^2 rfft2 -> k_band=256 extraction
            band_r_tt = ttnn.allocate_tensor_on_device(
                (n_frames, k_band, 2 * k_band), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            band_i_tt = ttnn.allocate_tensor_on_device(
                (n_frames, k_band, 2 * k_band), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            ds4_buf = getattr(self, "_ds4_host_buf", None)
            if ds4_buf is None or ds4_buf.shape != (n_frames, h4, w4_img):
                ds4_buf = np.empty((n_frames, h4, w4_img), dtype=np.float32)
                self._ds4_host_buf = ds4_buf
            ds4_np = ds4_buf

            ds2_ring = getattr(self, "_ds2_u16_ring", None)
            if ds2_ring is None or ds2_ring[0].shape != (h2, w2_img):
                ds2_ring = [np.empty((h2, w2_img), dtype=np.uint16) for _ in range(6)]
                self._ds2_u16_ring = ds2_ring

            def _iter_ds2_host_tensors() -> Iterable[Any]:
                slot = 0
                for ti in range(n_frames):
                    buf = ds2_ring[slot]
                    slot = (slot + 1) % len(ds2_ring)
                    fr = frames[ti]
                    if fr.dtype == np.uint16:
                        fr = (fr.astype(np.uint32) << 16).view(np.float32)
                    if box_ds2_bf16_and_ds4_f32_fast(fr, buf, ds4_np[ti]):
                        t_bf = torch_mod.from_numpy(buf).view(torch_mod.bfloat16).reshape(h2, w2_img)
                    else:
                        ds2_f = fr.reshape(h2, 2, w2_img, 2).mean(axis=(1, 3), dtype=np.float32)
                        ds4_np[ti] = ds2_f.reshape(h4, 2, w4_img, 2).mean(axis=(1, 3), dtype=np.float32)
                        t_bf = torch_mod.from_numpy(np.ascontiguousarray(ds2_f, dtype=np.float32)).to(torch_mod.bfloat16)
                    yield ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

            for t, tl_bf in enumerate(
                self._iter_tilized_frames_device(_prefetch_iter(_iter_ds2_host_tensors(), maxsize=4), h2, w1_ds2, w2_ds2)
            ):
                yr, yi = self.fft.rfft2_device_4d(tl_bf, h2, w2_img)
                ttnn.deallocate(tl_bf)
                r2d = ttnn.reshape(yr, (w_keep_ds2, h2))
                i2d = ttnn.reshape(yi, (w_keep_ds2, h2))
                self._extract_band_into_slot(r2d, i2d, band_r_tt, band_i_tt, t, h2, k_band)
                ttnn.deallocate(r2d)
                ttnn.deallocate(i2d)

            # Stage 2a: Global iterative alignment on (T, 256, 512) band spectra (exact 0.125 cyc/px cutoff)
            global_shifts = self._align_band_direct_corner_device(
                band_r_tt,
                band_i_tt,
                full_h=h,
                full_w=w,
                n_grid_y=h2,
                n_grid_x=w2_img,
                k_band=k_band,
                bfactor=cfg.bfactor,
                max_iter=cfg.max_iter,
                tol_px=cfg.tol_px,
                search_window=cfg.search_window,
                smooth=cfg.smooth_trajectory,
                anchor_ref=anchor_ref,
            )
            ttnn.deallocate(band_r_tt)
            ttnn.deallocate(band_i_tt)
            band_r_tt = None
            band_i_tt = None

            # Stage 2b: Crop patches directly from CPU ds4_np -> batched patch alignment on device
            int_gx = np.rint(global_shifts[:, 0] / float(p_bin)).astype(int)
            int_gy = np.rint(global_shifts[:, 1] / float(p_bin)).astype(int)
            n_p = py * px
            from tt_cryo.preprocess._motioncorr_fast import crop_patches_bf16_fast

            p_y0_arr = np.repeat(ys // p_bin, px).astype(np.int32)
            p_x0_arr = np.tile(xs // p_bin, py).astype(np.int32)
            centers = np.empty((n_p, 2), dtype=np.float64)
            centers[:, 0] = np.tile(xs, py) + 0.5 * patch_w
            centers[:, 1] = np.repeat(ys, px) + 0.5 * patch_h

            gx_p = global_shifts[:, 0] / float(p_bin)
            gy_p = global_shifts[:, 1] / float(p_bin)
            dx_int = int_gx.astype(np.int32)
            dy_int = int_gy.astype(np.int32)

            p_buf_u16 = getattr(self, "_patch_host_buf_u16", None)
            if p_buf_u16 is None or p_buf_u16.shape != (n_p, n_frames, pxh, pxw):
                p_buf_u16 = np.empty((n_p, n_frames, pxh, pxw), dtype=np.uint16)
                self._patch_host_buf_u16 = p_buf_u16
            all_patches = crop_patches_bf16_fast(ds4_np, p_y0_arr, p_x0_arr, dy_int, dx_int, pxh, pxw, out_u16=p_buf_u16)
            if all_patches is None:
                p_buf = getattr(self, "_patch_host_buf", None)
                if p_buf is None or p_buf.shape != (n_p, n_frames, pxh, pxw):
                    p_buf = np.empty((n_p, n_frames, pxh, pxw), dtype=np.float32)
                    self._patch_host_buf = p_buf
                all_patches = p_buf
                for p_idx in range(n_p):
                    for t_idx in range(n_frames):
                        sy0 = int(np.clip(int(p_y0_arr[p_idx]) - int(dy_int[t_idx]), 0, h4 - pxh))
                        sx0 = int(np.clip(int(p_x0_arr[p_idx]) - int(dx_int[t_idx]), 0, w4_img - pxw))
                        all_patches[p_idx, t_idx] = ds4_np[t_idx, sy0 : sy0 + pxh, sx0 : sx0 + pxw]

            sy_cl = np.clip(p_y0_arr[:, None] - dy_int[None, :], 0, h4 - pxh)
            sx_cl = np.clip(p_x0_arr[:, None] - dx_int[None, :], 0, w4_img - pxw)
            all_res_gx = (gx_p[None, :] - (p_x0_arr[:, None] - sx_cl)).astype(np.float32)
            all_res_gy = (gy_p[None, :] - (p_y0_arr[:, None] - sy_cl)).astype(np.float32)

            batched_sh = self._align_patches_batched_on_device(
                all_patches,
                all_res_gx,
                all_res_gy,
                bfactor=cfg.bfactor,
                max_iter=max(5, cfg.max_iter - 5),
                tol_px=cfg.tol_px / float(p_bin),
                search_window=local_sw,
                full_h=patch_h,
                full_w=patch_w,
                smooth=cfg.smooth_trajectory,
                anchor_ref=patch_ref,
            )
            patch_shifts = (batched_sh * float(p_bin)).reshape(py, px, n_frames, 2)
            patch_coeffs = fit_patch_polynomial_3d(
                centers,
                patch_shifts.reshape(n_p, n_frames, 2),
                h,
                w,
                ref_frame=patch_ref,
            )

            # Stage 3: 2-CQ ping-pong raw frame H2D overlapped 100% behind CQ0 warp + 4096^2 rfft2 + fused DW accum
            use_dw = eff_doses is not None
            w_half_full = w // 2 + 1
            w2_keep_full = min(w2_full, (w_half_full + w1_full - 1) // w1_full)
            w_work_full = w2_keep_full * w1_full
            step_w_tt: Any = None
            inv_norm_tt: Any = None
            step_w_cache: dict[float, Any] = {}
            uniform_dw = True
            if use_dw:
                assert eff_doses is not None
                doses_key = tuple(round(float(d), 9) for d in eff_doses)
                uniform_dw = len(set(doses_key)) == 1
                adw_key = (
                    h,
                    w,
                    w_work_full,
                    n_frames,
                    round(float(cfg.pixel_size_angstrom), 6),
                    round(float(cfg.voltage_kv), 3),
                    True,
                    doses_key,
                )
                adw_entry = self._acc_dw_cache.get(adw_key)
                if adw_entry is None:
                    if uniform_dw:
                        from tt_cryo.preprocess._motioncorr_fast import dose_weight_step_invnorm_fast

                        fast_dw = dose_weight_step_invnorm_fast(
                            h,
                            w,
                            n_frames,
                            float(eff_doses[0]),
                            cfg.pixel_size_angstrom,
                            cfg.voltage_kv,
                            w_work_full,
                            use_4d=True,
                            h1=h1_full,
                            h2=h2_full,
                            w1=w1_full,
                            w2_keep=w2_keep_full,
                        )
                        if fast_dw is not None:
                            step_arr, inv_arr = fast_dw
                            step_w_tt = self.fft._to_tt(step_arr, tile=True)
                            inv_norm_tt = self.fft._to_tt(inv_arr, tile=True)
                            step_w_cache = {doses_key[0]: step_w_tt}
                    if step_w_tt is None:
                        fy_dw = np.fft.fftfreq(h, d=cfg.pixel_size_angstrom).astype(np.float32)[:, None]
                        fx_dw = np.fft.rfftfreq(w, d=cfg.pixel_size_angstrom).astype(np.float32)[None, :]
                        freq_dw = np.sqrt(fx_dw * fx_dw + fy_dw * fy_dw)
                        ne_dw = critical_dose_curve(freq_dw, voltage_kv=cfg.voltage_kv)
                        neg_inv_2ne = (-1.0 / (2.0 * ne_dw)).astype(np.float64)
                        neg_inv_2ne[0, 0] = 0.0
                        cum_doses = np.cumsum(eff_doses)
                        sum_w2 = np.zeros_like(neg_inv_2ne)
                        for ti in range(n_frames):
                            sum_w2 += np.exp(2.0 * float(cum_doses[ti]) * neg_inv_2ne)
                        inv_norm_np = (1.0 / np.sqrt(np.maximum(sum_w2, 1e-12))).astype(np.float32)
                        inv_pad = np.zeros((h, w_work_full), dtype=np.float32)
                        inv_pad[:, :w_half_full] = inv_norm_np
                        inv_arr = np.ascontiguousarray(
                            inv_pad.reshape(h2_full, h1_full, w2_keep_full, w1_full).transpose(2, 3, 0, 1)
                        )
                        inv_norm_tt = self.fft._to_tt(inv_arr, tile=True)
                        step_w_cache = {}
                        for dk in set(doses_key):
                            sw_t = np.exp(float(dk) * neg_inv_2ne).astype(np.float32)
                            sw_pad = np.zeros((h, w_work_full), dtype=np.float32)
                            sw_pad[:, :w_half_full] = sw_t
                            sw_arr = np.ascontiguousarray(
                                sw_pad.reshape(h2_full, h1_full, w2_keep_full, w1_full).transpose(2, 3, 0, 1)
                            )
                            step_w_cache[dk] = self.fft._to_tt(sw_arr, tile=True)
                        step_w_tt = step_w_cache[doses_key[0]]
                    self._acc_dw_cache[adw_key] = (step_w_tt, inv_norm_tt, step_w_cache)
                else:
                    step_w_tt, inv_norm_tt, step_w_cache = adw_entry

            warped_tl = ttnn.allocate_tensor_on_device(
                (h, w1_full, w2_full), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )

            host_iter = iter(_prefetch_iter(_iter_bf16_host_tensors(frames, h, w, torch_mod, ttnn, n_ring=4), maxsize=2))

            if self._multi_cq:
                raw_bufs = [
                    ttnn.allocate_tensor_on_device(
                        (h, w), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                    for _ in range(2)
                ]
                ev_h2d: list[Any] = [None, None]
                ev_warp: list[Any] = [None, None]
                first_host = next(host_iter)
                ttnn.copy_host_to_device_tensor(first_host, raw_bufs[0], cq_id=1)
                ev_h2d[0] = ttnn.record_event(self.device, 1)
                cur = 0
                for t in range(n_frames):
                    ttnn.wait_for_event(0, ev_h2d[cur])
                    self._warp_frame_poly_device(
                        raw_bufs[cur],
                        warped_tl,
                        h,
                        w,
                        w1_full,
                        w2_full,
                        patch_coeffs[t],
                        float(global_shifts[t, 0]),
                        float(global_shifts[t, 1]),
                    )
                    ev_warp[cur] = ttnn.record_event(self.device, 0)

                    nxt = 1 - cur
                    if t + 1 < n_frames:
                        nxt_host = next(host_iter)
                        if ev_warp[nxt] is not None:
                            ttnn.wait_for_event(1, ev_warp[nxt])
                        ttnn.copy_host_to_device_tensor(nxt_host, raw_bufs[nxt], cq_id=1)
                        ev_h2d[nxt] = ttnn.record_event(self.device, 1)

                    if unw_tl is None:
                        unw_tl = ttnn.typecast(warped_tl, ttnn.float32)
                    else:
                        ttnn.add(unw_tl, warped_tl, output_tensor=unw_tl)
                    if use_dw:
                        yr, yi = self.fft.rfft2_device_4d(warped_tl, h, w)
                        if dw_r is None:
                            wt_tt = ttnn.clone(step_w_tt)
                            dw_r = ttnn.mul(yr, wt_tt)
                            dw_i = ttnn.mul(yi, wt_tt)
                            ttnn.deallocate(yr)
                            ttnn.deallocate(yi)
                        else:
                            if uniform_dw:
                                cur_step_tt = step_w_tt
                            else:
                                assert eff_doses is not None
                                cur_step_tt = step_w_cache[round(float(eff_doses[t]), 9)]
                            self._accum_dw_fused(yr, yi, yr, yi, wt_tt, cur_step_tt, dw_r, dw_i, dw_only=True)
                            ttnn.deallocate(yr)
                            ttnn.deallocate(yi)
                    cur = nxt
            else:
                raw_bufs = [
                    ttnn.allocate_tensor_on_device(
                        (h, w), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
                    )
                ]
                for t, h_ten in enumerate(host_iter):
                    ttnn.copy_host_to_device_tensor(h_ten, raw_bufs[0])
                    self._warp_frame_poly_device(
                        raw_bufs[0],
                        warped_tl,
                        h,
                        w,
                        w1_full,
                        w2_full,
                        patch_coeffs[t],
                        float(global_shifts[t, 0]),
                        float(global_shifts[t, 1]),
                    )
                    if unw_tl is None:
                        unw_tl = ttnn.typecast(warped_tl, ttnn.float32)
                    else:
                        ttnn.add(unw_tl, warped_tl, output_tensor=unw_tl)
                    if use_dw:
                        yr, yi = self.fft.rfft2_device_4d(warped_tl, h, w)
                        if dw_r is None:
                            wt_tt = ttnn.clone(step_w_tt)
                            dw_r = ttnn.mul(yr, wt_tt)
                            dw_i = ttnn.mul(yi, wt_tt)
                            ttnn.deallocate(yr)
                            ttnn.deallocate(yi)
                        else:
                            if uniform_dw:
                                cur_step_tt = step_w_tt
                            else:
                                assert eff_doses is not None
                                cur_step_tt = step_w_cache[round(float(eff_doses[t]), 9)]
                            self._accum_dw_fused(yr, yi, yr, yi, wt_tt, cur_step_tt, dw_r, dw_i, dw_only=True)
                            ttnn.deallocate(yr)
                            ttnn.deallocate(yi)

            for rb in raw_bufs:
                ttnn.deallocate(rb)
            raw_bufs.clear()
            ttnn.deallocate(warped_tl)
            warped_tl = None
            if wt_tt is not None:
                ttnn.deallocate(wt_tt)
                wt_tt = None

            if sum_r is not None:
                ttnn.deallocate(sum_r)
                ttnn.deallocate(sum_i)
                sum_r = sum_i = None
            sum_unweighted = self.fft._from_tt(unw_tl).reshape(h, w).astype(np.float32, copy=False)
            ttnn.deallocate(unw_tl)
            unw_tl = None

            sum_dw: np.ndarray | None = None
            if use_dw and dw_r is not None and dw_i is not None:
                ttnn.multiply_(dw_r, inv_norm_tt)
                ttnn.multiply_(dw_i, inv_norm_tt)
                dw_tt = self.fft.irfft2_device_4d(dw_r, dw_i, h, w)
                ttnn.deallocate(dw_r)
                ttnn.deallocate(dw_i)
                dw_r = dw_i = None
                sum_dw = self.fft._from_tt(dw_tt).astype(np.float32, copy=False)
                ttnn.deallocate(dw_tt)

            return global_shifts, patch_shifts, patch_coeffs, sum_unweighted, sum_dw
        finally:
            for t_d in raw_bufs:
                if t_d is not None:
                    ttnn.deallocate(t_d)
            for t_d in (band_r_tt, band_i_tt, warped_tl, unw_tl, sum_r, sum_i, dw_r, dw_i, wt_tt):
                if t_d is not None:
                    ttnn.deallocate(t_d)

    def _get_corner_dft_slices(
        self,
        n_grid_y: int,
        n_grid_x: int,
        k_band: int,
        sw: int,
    ) -> tuple[Any, Any, Any, Any]:
        """Build and cache corner IDFT matrices for ``(K, 2*K) -> (2*sw, 2*sw)``."""
        key = (n_grid_y, n_grid_x, k_band, sw)
        cached = self._corner_dft_cache.get(key)
        if cached is not None:
            return cached

        y_coords = np.concatenate([np.arange(0, sw), np.arange(n_grid_y - sw, n_grid_y)])
        x_coords = np.concatenate([np.arange(0, sw), np.arange(n_grid_x - sw, n_grid_x)])
        fy_ind = np.concatenate([np.arange(0, k_band), np.arange(n_grid_y - k_band, n_grid_y)])
        fx_ind = np.arange(0, k_band)

        ang_y = (2.0 * np.pi / float(n_grid_y)) * np.outer(fy_ind, y_coords)
        ang_x = (2.0 * np.pi / float(n_grid_x)) * np.outer(fx_ind, x_coords)
        wx = np.full((k_band,), 2.0, dtype=np.float64)
        wx[0] = 1.0

        ey_c = np.cos(ang_y).astype(np.float32)
        ey_s = np.sin(ang_y).astype(np.float32)
        ex_c = (np.cos(ang_x) * wx[:, None]).astype(np.float32)
        ex_s = (np.sin(ang_x) * wx[:, None]).astype(np.float32)

        ey_cs = np.concatenate([ey_c, ey_s], axis=1)
        entry = (
            self.fft._to_tt(ey_cs, tile=True),
            self.fft._to_tt(ey_s, tile=True),
            self.fft._to_tt(ex_c, tile=True),
            self.fft._to_tt(ex_s, tile=True),
        )
        self._corner_dft_cache[key] = entry
        return entry

    def _align_band_direct_corner_device(
        self,
        band_r_tt: Any,
        band_i_tt: Any,
        *,
        full_h: int,
        full_w: int,
        n_grid_y: int,
        n_grid_x: int,
        k_band: int,
        bfactor: float,
        max_iter: int,
        tol_px: float,
        search_window: int,
        smooth: bool,
        anchor_ref: int | None,
    ) -> np.ndarray:
        """Iterative MotionCor3 global alignment on ``(T, K, 2*K)`` band spectra via Direct Corner IDFT.

        Returns global correction shifts ``(T, 2)`` in full-resolution input pixels.
        """
        ttnn = self.fft._ttnn
        n_frames = int(band_r_tt.shape[0])
        if n_frames <= 1:
            return np.zeros((n_frames, 2), dtype=np.float64)

        scale_x = float(full_w) / float(n_grid_x)
        scale_y = float(full_h) / float(n_grid_y)
        req_sw = max(32, int(np.ceil(float(search_window) / max(scale_x, scale_y))))
        sw = 32 if search_window <= 128 else min(64, ((req_sw + 15) // 16) * 16)
        sw = min(sw, (n_grid_y // 2) & ~15, (n_grid_x // 2) & ~15)
        sw = max(16, sw)

        ey_c, ey_s, ex_c, ex_s = self._get_corner_dft_slices(n_grid_y, n_grid_x, k_band, sw)
        use_ozaki = self.config.align_precision == "fp32"

        fx_band = np.arange(k_band, dtype=np.float32) / float(full_w)
        fy_band = np.concatenate([np.arange(0, k_band), np.arange(-k_band, 0)]).astype(np.float32) / float(full_h)
        r2_band = (fx_band[:, None] ** 2 + fy_band[None, :] ** 2).astype(np.float32)

        shifts = np.zeros((n_frames, 2), dtype=np.float64)
        for it in range(max_iter):
            cur_b = max(20.0, float(bfactor) - 2.0 * float(it))
            lp_key = ("band_lp", k_band, full_h, full_w, round(cur_b, 4))
            lp_tt = self._lp_cache.get(lp_key)
            if lp_tt is None:
                lp_np = np.exp(-2.0 * cur_b * r2_band).astype(np.float32)
                lp_np[0, 0] = 0.0
                lp_tt = self.fft._to_tt(lp_np[None, :, :], tile=True)
                self._lp_cache[lp_key] = lp_tt

            if it == 0:
                sh_r, sh_i = band_r_tt, band_i_tt
                owns_sh = False
            else:
                dx_arr = shifts[:, 0].astype(np.float32)[:, None]
                dy_arr = shifts[:, 1].astype(np.float32)[:, None]
                px = (-2.0 * np.pi) * (dx_arr * fx_band[None, :])
                py = (-2.0 * np.pi) * (dy_arr * fy_band[None, :])
                cx = self.fft._to_tt(np.cos(px)[:, :, None], tile=True)
                sx = self.fft._to_tt(np.sin(px)[:, :, None], tile=True)
                cy = self.fft._to_tt(np.cos(py)[:, None, :], tile=True)
                sy = self.fft._to_tt(np.sin(py)[:, None, :], tile=True)
                tr = ttnn.mul(band_r_tt, cx)
                m1 = ttnn.mul(band_i_tt, sx)
                ttnn.sub_(tr, m1)
                ttnn.deallocate(m1)
                ti = ttnn.mul(band_r_tt, sx)
                m2 = ttnn.mul(band_i_tt, cx)
                ttnn.add_(ti, m2)
                ttnn.deallocate(m2)
                ttnn.deallocate(cx)
                ttnn.deallocate(sx)
                sh_r = ttnn.mul(tr, cy)
                m3 = ttnn.mul(ti, sy)
                ttnn.sub_(sh_r, m3)
                ttnn.deallocate(m3)
                sh_i = ttnn.mul(tr, sy)
                ttnn.deallocate(tr)
                m4 = ttnn.mul(ti, cy)
                ttnn.deallocate(ti)
                ttnn.add_(sh_i, m4)
                ttnn.deallocate(m4)
                ttnn.deallocate(cy)
                ttnn.deallocate(sy)
                owns_sh = True

            sum_r = _tree_sum_dim0(ttnn, sh_r)
            sum_i = _tree_sum_dim0(ttnn, sh_i)
            ref_r = ttnn.sub(sum_r, sh_r)
            ref_i = ttnn.sub(sum_i, sh_i)
            ttnn.deallocate(sum_r)
            ttnn.deallocate(sum_i)

            xc_r = ttnn.mul(ref_r, sh_r)
            m5 = ttnn.mul(ref_i, sh_i)
            ttnn.add_(xc_r, m5)
            ttnn.deallocate(m5)
            ttnn.mul_(xc_r, lp_tt)
            xc_i = ttnn.mul(ref_i, sh_r)
            m6 = ttnn.mul(ref_r, sh_i)
            ttnn.sub_(xc_i, m6)
            ttnn.deallocate(m6)
            ttnn.mul_(xc_i, lp_tt)
            ttnn.deallocate(ref_r)
            ttnn.deallocate(ref_i)
            if owns_sh:
                ttnn.deallocate(sh_r)
                ttnn.deallocate(sh_i)

            def _mm_kchunk(a: Any, b: Any, kc: int) -> Any:
                b_dim, m_dim, k_dim = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
                n_dim = int(b.shape[1])
                if not use_ozaki or k_dim <= kc:
                    return self.fft._mm_fast(a, b)
                acc: Any = None
                for c0 in range(0, k_dim, kc):
                    c1 = min(c0 + kc, k_dim)
                    a_sub = ttnn.slice(a, [0, 0, c0], [b_dim, m_dim, c1])
                    b_sub = ttnn.slice(b, [c0, 0], [c1, n_dim])
                    part = self.fft._mm_fast(a_sub, b_sub)
                    ttnn.deallocate(a_sub)
                    ttnn.deallocate(b_sub)
                    if acc is None:
                        acc = part
                    else:
                        ttnn.add_(acc, part)
                        ttnn.deallocate(part)
                return acc

            kc = 256
            sw2 = 2 * sw
            a_ri = _mm_kchunk(xc_r, ey_c, kc)
            b_ri = _mm_kchunk(xc_i, ey_c, kc)
            ttnn.deallocate(xc_r)
            ttnn.deallocate(xc_i)
            a_r = ttnn.slice(a_ri, [0, 0, 0], [n_frames, k_band, sw2])
            a_i = ttnn.slice(a_ri, [0, 0, sw2], [n_frames, k_band, 2 * sw2])
            ttnn.deallocate(a_ri)
            b_r = ttnn.slice(b_ri, [0, 0, 0], [n_frames, k_band, sw2])
            b_i = ttnn.slice(b_ri, [0, 0, sw2], [n_frames, k_band, 2 * sw2])
            ttnn.deallocate(b_ri)
            ttnn.sub_(a_r, b_i)
            ttnn.add_(a_i, b_r)
            ttnn.deallocate(b_r)
            ttnn.deallocate(b_i)
            tmp_rt = ttnn.transpose(a_r, 1, 2)
            tmp_it = ttnn.transpose(a_i, 1, 2)
            ttnn.deallocate(a_r)
            ttnn.deallocate(a_i)
            c_r = _mm_kchunk(tmp_rt, ex_c, kc)
            d_i = _mm_kchunk(tmp_it, ex_s, kc)
            ttnn.deallocate(tmp_rt)
            ttnn.deallocate(tmp_it)
            ttnn.sub_(c_r, d_i)
            ttnn.deallocate(d_i)
            surf_tt = c_r

            surfs = self.fft._from_tt(surf_tt)
            ttnn.deallocate(surf_tt)

            max_delta = 0.0
            deltas = np.zeros((n_frames, 2), dtype=np.float64)
            for t in range(n_frames):
                dx_g, dy_g = find_subpixel_peak(surfs[t], search_window=sw - 1)
                dx_f = dx_g * scale_x
                dy_f = dy_g * scale_y
                deltas[t, 0] = dx_f
                deltas[t, 1] = dy_f
                step = float(np.hypot(dx_f, dy_f))
                if step > max_delta:
                    max_delta = step

            shifts += deltas
            if max_delta < tol_px:
                break

        if smooth and n_frames >= 12:
            shifts = _smooth_shifts_mc3(shifts)
        if anchor_ref is not None:
            shifts -= shifts[anchor_ref : anchor_ref + 1, :]
        return shifts

    def _align_frames_direct_corner_device(
        self,
        frames: np.ndarray,
        *,
        full_h: int,
        full_w: int,
        cfg: MotionCorrConfig,
        anchor_ref: int | None,
    ) -> np.ndarray:
        """Run 4D forward rfft2 on ``frames`` (e.g. 2048x2048) + Direct Corner IDFT alignment."""
        ttnn = self.fft._ttnn
        torch_mod = self.fft._torch
        from tt_cryo.preprocess._motioncorr_fast import f32_to_bf16_fast

        n_frames, h, w = frames.shape
        w1, w2 = factor_length(w)
        w_half = w // 2 + 1
        w2_keep = min(w2, (w_half + w1 - 1) // w1)
        w_keep = w2_keep * w1
        k_band = min(768, (h // 2) & ~31, (w // 2) & ~31)

        def _iter_bf16() -> Iterable[Any]:
            for t in range(n_frames):
                f = frames[t]
                u16 = f32_to_bf16_fast(f)
                if u16 is not None:
                    t_bf = torch_mod.from_numpy(u16).view(torch_mod.bfloat16).reshape(h, w)
                else:
                    t_bf = torch_mod.from_numpy(np.ascontiguousarray(f, dtype=np.float32)).reshape(h, w).to(torch_mod.bfloat16)
                yield ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        band_r_list: list[Any] = []
        band_i_list: list[Any] = []
        rm_bf_dev: Any = None
        use_fused_band = (k_band % 32 == 0) and (h % 32 == 0) and (w_keep >= k_band)
        band_r_tt: Any = (
            ttnn.allocate_tensor_on_device(
                (n_frames, k_band, 2 * k_band), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            if use_fused_band
            else None
        )
        band_i_tt: Any = (
            ttnn.allocate_tensor_on_device(
                (n_frames, k_band, 2 * k_band), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            if use_fused_band
            else None
        )
        try:
            for t_idx, tl_bf in enumerate(
                self._iter_tilized_frames_device(_prefetch_iter(_iter_bf16(), maxsize=2), h, w1, w2)
            ):
                yr, yi = self.fft.rfft2_device_4d(tl_bf, h, w)
                ttnn.deallocate(tl_bf)
                r2d = ttnn.reshape(yr, (w_keep, h))
                i2d = ttnn.reshape(yi, (w_keep, h))
                if use_fused_band:
                    self._extract_band_into_slot(r2d, i2d, band_r_tt, band_i_tt, t_idx, h, k_band)
                    ttnn.deallocate(r2d)
                    ttnn.deallocate(i2d)
                else:
                    rp = r2d[:k_band, :k_band]
                    rn = r2d[:k_band, h - k_band : h]
                    ip = i2d[:k_band, :k_band]
                    in_ = i2d[:k_band, h - k_band : h]
                    ttnn.deallocate(r2d)
                    ttnn.deallocate(i2d)
                    br = ttnn.concat([rp, rn], dim=1)
                    bi = ttnn.concat([ip, in_], dim=1)
                    ttnn.deallocate(rp)
                    ttnn.deallocate(rn)
                    ttnn.deallocate(ip)
                    ttnn.deallocate(in_)
                    band_r_list.append(ttnn.reshape(br, (1, k_band, 2 * k_band)))
                    band_i_list.append(ttnn.reshape(bi, (1, k_band, 2 * k_band)))

            if rm_bf_dev is not None:
                ttnn.deallocate(rm_bf_dev)
                rm_bf_dev = None

            if not use_fused_band:
                band_r_tt = ttnn.concat(band_r_list, dim=0)
                band_i_tt = ttnn.concat(band_i_list, dim=0)
                for t_b in band_r_list:
                    ttnn.deallocate(t_b)
                for t_b in band_i_list:
                    ttnn.deallocate(t_b)
                band_r_list.clear()
                band_i_list.clear()

            return self._align_band_direct_corner_device(
                band_r_tt,
                band_i_tt,
                full_h=full_h,
                full_w=full_w,
                n_grid_y=h,
                n_grid_x=w,
                k_band=k_band,
                bfactor=cfg.bfactor,
                max_iter=cfg.max_iter,
                tol_px=cfg.tol_px,
                search_window=cfg.search_window,
                smooth=cfg.smooth_trajectory,
                anchor_ref=anchor_ref,
            )
        finally:
            if rm_bf_dev is not None:
                ttnn.deallocate(rm_bf_dev)
            if band_r_tt is not None:
                ttnn.deallocate(band_r_tt)
            if band_i_tt is not None:
                ttnn.deallocate(band_i_tt)
            for t_b in band_r_list:
                ttnn.deallocate(t_b)
            for t_b in band_i_list:
                ttnn.deallocate(t_b)

    def _correct_global_single_pass_device(
        self,
        frames: np.ndarray,
        cfg: MotionCorrConfig,
        frame_doses: np.ndarray | None,
        anchor_ref: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Single-pass 4k ``rfft2_device_4d`` + Direct Corner IDFT + in-place 2D accumulation."""
        ttnn = self.fft._ttnn
        torch_mod = self.fft._torch
        from tt_cryo.preprocess._motioncorr_fast import f32_to_bf16_fast

        n_frames, h, w = frames.shape
        h1, h2 = factor_length(h)
        w1, w2 = factor_length(w)
        w_half = w // 2 + 1
        w2_keep = min(w2, (w_half + w1 - 1) // w1)
        w_keep = w2_keep * w1

        xcf_bin = max(1, int(cfg.xcf_bin))
        n_grid_y = (h // xcf_bin) & ~31
        n_grid_x = (w // xcf_bin) & ~31
        k_band = min(512, (n_grid_y // 2) & ~31, (n_grid_x // 2) & ~31)

        def _iter_bf16_frames() -> Iterable[Any]:
            return _iter_bf16_host_tensors(frames, h, w, torch_mod, ttnn, n_ring=4)

        specs_r: list[Any] = []
        specs_i: list[Any] = []
        band_r_list: list[Any] = []
        band_i_list: list[Any] = []
        rm_bf_dev: Any = None
        use_fused_band = (k_band % 32 == 0) and (h % 32 == 0) and (w_keep >= k_band)
        band_r_tt: Any = (
            ttnn.allocate_tensor_on_device(
                (n_frames, k_band, 2 * k_band), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            if use_fused_band
            else None
        )
        band_i_tt: Any = (
            ttnn.allocate_tensor_on_device(
                (n_frames, k_band, 2 * k_band), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            if use_fused_band
            else None
        )

        try:
            for t_idx, tl_bf in enumerate(
                self._iter_tilized_frames_device(_prefetch_iter(_iter_bf16_frames(), maxsize=2), h, w1, w2)
            ):
                yr, yi = self.fft.rfft2_device_4d(tl_bf, h, w)
                ttnn.deallocate(tl_bf)

                r2d = ttnn.reshape(yr, (w_keep, h))
                i2d = ttnn.reshape(yi, (w_keep, h))
                specs_r.append(r2d)
                specs_i.append(i2d)

                if use_fused_band:
                    self._extract_band_into_slot(r2d, i2d, band_r_tt, band_i_tt, t_idx, h, k_band)
                else:
                    rp = r2d[:k_band, :k_band]
                    rn = r2d[:k_band, h - k_band : h]
                    ip = i2d[:k_band, :k_band]
                    in_ = i2d[:k_band, h - k_band : h]
                    br = ttnn.concat([rp, rn], dim=1)
                    bi = ttnn.concat([ip, in_], dim=1)
                    ttnn.deallocate(rp)
                    ttnn.deallocate(rn)
                    ttnn.deallocate(ip)
                    ttnn.deallocate(in_)
                    band_r_list.append(ttnn.reshape(br, (1, k_band, 2 * k_band)))
                    band_i_list.append(ttnn.reshape(bi, (1, k_band, 2 * k_band)))

            if rm_bf_dev is not None:
                ttnn.deallocate(rm_bf_dev)
                rm_bf_dev = None

            if not use_fused_band:
                band_r_tt = ttnn.concat(band_r_list, dim=0)
                band_i_tt = ttnn.concat(band_i_list, dim=0)
                for t_b in band_r_list:
                    ttnn.deallocate(t_b)
                for t_b in band_i_list:
                    ttnn.deallocate(t_b)
                band_r_list.clear()
                band_i_list.clear()

            global_shifts = self._align_band_direct_corner_device(
                band_r_tt,
                band_i_tt,
                full_h=h,
                full_w=w,
                n_grid_y=n_grid_y,
                n_grid_x=n_grid_x,
                k_band=k_band,
                bfactor=cfg.bfactor,
                max_iter=cfg.max_iter,
                tol_px=cfg.tol_px,
                search_window=cfg.search_window,
                smooth=cfg.smooth_trajectory,
                anchor_ref=anchor_ref,
            )
            ttnn.deallocate(band_r_tt)
            ttnn.deallocate(band_i_tt)
            band_r_tt = None
            band_i_tt = None

            freq_key = (h, w, w_keep)
            freq_entry = self._sp_freq_cache.get(freq_key)
            if freq_entry is None:
                fx_np = np.zeros((w_keep, 1), dtype=np.float32)
                fx_np[:w_half, 0] = np.fft.rfftfreq(w).astype(np.float32)
                fy_np = np.fft.fftfreq(h).astype(np.float32)[None, :]
                fx_tt = self.fft._to_tt(fx_np, tile=True)
                fy_tt = self.fft._to_tt(fy_np, tile=True)
                fx_32_tt = self.fft._to_tt(np.broadcast_to(fx_np, (w_keep, 32)).copy(), tile=True)
                fy_32_tt = self.fft._to_tt(np.broadcast_to(fy_np, (32, h)).copy(), tile=True)
                self._sp_freq_cache[freq_key] = (fx_tt, fy_tt, fx_32_tt, fy_32_tt)
            else:
                fx_tt, fy_tt, fx_32_tt, fy_32_tt = freq_entry

            use_dw = frame_doses is not None
            step_w_cache: dict[float, Any] = {}
            wt_tt: Any = None
            inv_norm_tt: Any = None
            if use_dw:
                assert frame_doses is not None
                doses_key = tuple(round(float(d), 9) for d in frame_doses)
                dw_key = (h, w, w_keep, round(float(cfg.pixel_size_angstrom), 6), round(float(cfg.voltage_kv), 3), doses_key)
                dw_entry = self._sp_dw_cache.get(dw_key)
                if dw_entry is None:
                    dfy = np.fft.fftfreq(h, d=cfg.pixel_size_angstrom).astype(np.float32)[None, :]
                    dfx = np.zeros((w_keep, 1), dtype=np.float32)
                    dfx[:w_half, 0] = np.fft.rfftfreq(w, d=cfg.pixel_size_angstrom).astype(np.float32)
                    freq = np.sqrt(dfx * dfx + dfy * dfy)
                    ne = critical_dose_curve(freq, voltage_kv=cfg.voltage_kv)
                    neg_inv_2ne = (-1.0 / (2.0 * ne)).astype(np.float64)
                    neg_inv_2ne[0, 0] = 0.0
                    neg_inv_2ne[w_half:, :] = 0.0

                    cum_doses = np.cumsum(frame_doses)
                    d0 = float(frame_doses[0])
                    n_uniform = 0
                    for d_val in frame_doses:
                        if abs(float(d_val) - d0) <= 1e-9 * max(1.0, abs(d0)):
                            n_uniform += 1
                        else:
                            break
                    r0 = np.exp(2.0 * d0 * neg_inv_2ne)
                    omr = 1.0 - r0
                    sum_w2 = np.where(
                        omr > 1e-7,
                        r0 * (1.0 - np.power(r0, n_uniform)) / np.where(omr > 1e-7, omr, 1.0),
                        float(n_uniform),
                    )
                    for ti in range(n_uniform, n_frames):
                        sum_w2 += np.exp(2.0 * float(cum_doses[ti]) * neg_inv_2ne)
                    inv_norm = (1.0 / np.sqrt(np.maximum(sum_w2, 1e-12))).astype(np.float32)
                    inv_norm[w_half:, :] = 0.0
                    inv_norm_tt = self.fft._to_tt(inv_norm, tile=True)

                    step_w_cache = {}
                    for d_key in set(doses_key):
                        sw_arr = np.exp(float(d_key) * neg_inv_2ne).astype(np.float32)
                        sw_arr[w_half:, :] = 0.0
                        step_w_cache[d_key] = self.fft._to_tt(sw_arr, tile=True)
                    self._sp_dw_cache[dw_key] = (inv_norm_tt, step_w_cache)
                else:
                    inv_norm_tt, step_w_cache = dw_entry

            sum_r: Any = None
            sum_i: Any = None
            dw_r: Any = None
            dw_i: Any = None

            try:
                can_fuse_sp = use_dw and (h % 32 == 0) and (w_keep % 32 == 0)
                for t in range(n_frames):
                    yr = specs_r[t]
                    yi = specs_i[t]
                    specs_r[t] = None
                    specs_i[t] = None

                    dx = float(global_shifts[t, 0])
                    dy = float(global_shifts[t, 1])
                    if can_fuse_sp and sum_r is not None and dw_r is not None and wt_tt is not None:
                        assert frame_doses is not None
                        d_key = round(float(frame_doses[t]), 9)
                        step_tt = step_w_cache[d_key]
                        if abs(dx) > 1e-7 or abs(dy) > 1e-7:
                            px = ttnn.multiply(fx_32_tt, float(-2.0 * np.pi * dx))
                            py = ttnn.multiply(fy_32_tt, float(-2.0 * np.pi * dy))
                            cx, sx = ttnn.cos(px), ttnn.sin(px)
                            cy, sy = ttnn.cos(py), ttnn.sin(py)
                            ttnn.deallocate(px)
                            ttnn.deallocate(py)
                            self._accum_dw_fused(
                                yr, yi, sum_r, sum_i, wt_tt, step_tt, dw_r, dw_i,
                                cx=cx, sx=sx, cy=cy, sy=sy, n_tc=h // 32,
                            )
                            ttnn.deallocate(cx)
                            ttnn.deallocate(sx)
                            ttnn.deallocate(cy)
                            ttnn.deallocate(sy)
                        else:
                            self._accum_dw_fused(yr, yi, sum_r, sum_i, wt_tt, step_tt, dw_r, dw_i)
                        ttnn.deallocate(yr)
                        ttnn.deallocate(yi)
                        continue

                    if abs(dx) > 1e-7 or abs(dy) > 1e-7:
                        px = ttnn.multiply(fx_tt, float(-2.0 * np.pi * dx))
                        py = ttnn.multiply(fy_tt, float(-2.0 * np.pi * dy))
                        cx, sx = ttnn.cos(px), ttnn.sin(px)
                        cy, sy = ttnn.cos(py), ttnn.sin(py)
                        ttnn.deallocate(px)
                        ttnn.deallocate(py)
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

                    if sum_r is None:
                        sum_r = ttnn.clone(yr)
                        sum_i = ttnn.clone(yi)
                    else:
                        ttnn.add_(sum_r, yr)
                        ttnn.add_(sum_i, yi)

                    if use_dw:
                        assert frame_doses is not None
                        d_key = round(float(frame_doses[t]), 9)
                        step_tt = step_w_cache[d_key]
                        if wt_tt is None:
                            wt_tt = ttnn.clone(step_tt)
                        else:
                            ttnn.multiply_(wt_tt, step_tt)
                        ttnn.multiply_(yr, wt_tt)
                        ttnn.multiply_(yi, wt_tt)
                        if dw_r is None:
                            dw_r = yr
                            dw_i = yi
                        else:
                            ttnn.add_(dw_r, yr)
                            ttnn.add_(dw_i, yi)
                            ttnn.deallocate(yr)
                            ttnn.deallocate(yi)
                    else:
                        ttnn.deallocate(yr)
                        ttnn.deallocate(yi)

                sum_r4 = ttnn.reshape(sum_r, (w2_keep, w1, h2, h1))
                sum_i4 = ttnn.reshape(sum_i, (w2_keep, w1, h2, h1))
                unw_tt = self.fft.irfft2_device_4d(sum_r4, sum_i4, h, w)
                ttnn.deallocate(sum_r4)
                ttnn.deallocate(sum_i4)
                sum_r = sum_i = None
                sum_unw = self.fft._from_tt(unw_tt).astype(np.float32, copy=False)
                ttnn.deallocate(unw_tt)

                sum_dw: np.ndarray | None = None
                if use_dw and dw_r is not None and dw_i is not None and inv_norm_tt is not None:
                    ttnn.multiply_(dw_r, inv_norm_tt)
                    ttnn.multiply_(dw_i, inv_norm_tt)
                    dw_r4 = ttnn.reshape(dw_r, (w2_keep, w1, h2, h1))
                    dw_i4 = ttnn.reshape(dw_i, (w2_keep, w1, h2, h1))
                    dw_tt = self.fft.irfft2_device_4d(dw_r4, dw_i4, h, w)
                    ttnn.deallocate(dw_r4)
                    ttnn.deallocate(dw_i4)
                    dw_r = dw_i = None
                    sum_dw = self.fft._from_tt(dw_tt).astype(np.float32, copy=False)
                    ttnn.deallocate(dw_tt)

                return global_shifts, sum_unw, sum_dw
            finally:
                if wt_tt is not None:
                    ttnn.deallocate(wt_tt)
                for t_rem in (sum_r, sum_i, dw_r, dw_i):
                    if t_rem is not None:
                        ttnn.deallocate(t_rem)
        finally:
            if rm_bf_dev is not None:
                ttnn.deallocate(rm_bf_dev)
            if band_r_tt is not None:
                ttnn.deallocate(band_r_tt)
            if band_i_tt is not None:
                ttnn.deallocate(band_i_tt)
            for t_b in band_r_list:
                ttnn.deallocate(t_b)
            for t_b in band_i_list:
                ttnn.deallocate(t_b)
            for t_s in specs_r:
                if t_s is not None:
                    ttnn.deallocate(t_s)
            for t_s in specs_i:
                if t_s is not None:
                    ttnn.deallocate(t_s)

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
        full_h: int | None = None,
        full_w: int | None = None,
        smooth: bool = False,
        anchor_ref: int | None = 0,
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
        sy = float(h) / float(full_h or h)
        sx = float(w) / float(full_w or w)
        r2_full = ((fy * sy)[:, None] ** 2 + (fx * sx)[None, :] ** 2).astype(np.float32)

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
                r2_full,
                bfactor=bfactor,
                max_iter=max_iter,
                tol_px=tol_px,
                search_window=search_window,
                smooth=smooth,
                anchor_ref=anchor_ref,
            )

        for it in range(max_iter):
            cur_b = max(20.0, float(bfactor) - 2.0 * float(it))
            lowpass = np.exp(-2.0 * cur_b * r2_full).astype(np.float32)
            lowpass[0, 0] = 0.0
            lp3 = lowpass[None, :, :]

            dx_arr = shifts[:, 0].astype(np.float32)[:, None]
            dy_arr = shifts[:, 1].astype(np.float32)[:, None]
            px = (-2.0 * np.pi) * (dx_arr * fx[None, :])
            py = (-2.0 * np.pi) * (dy_arr * fy[None, :])
            rx = (np.cos(px) + 1j * np.sin(px)).astype(np.complex64)[:, None, :]
            ry = (np.cos(py) + 1j * np.sin(py)).astype(np.complex64)[:, :, None]
            shifted = (spectra * ry) * rx
            sum_spec = np.sum(shifted, axis=0, keepdims=True)
            ref_spec = sum_spec - shifted
            xcorr_batch = ref_spec * np.conj(shifted) * lp3
            surfs = self.fft_align.irfft2(xcorr_batch, s=(h, w))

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
            if max_delta < tol_px:
                break

        if smooth and n_frames >= 12:
            shifts = _smooth_shifts_mc3(shifts)
        if anchor_ref is not None:
            shifts -= shifts[anchor_ref : anchor_ref + 1, :]
        return shifts

    def _align_frames_on_device(
        self,
        frames: np.ndarray,
        *,
        bfactor: float,
        max_iter: int,
        tol_px: float,
        search_window: int,
        full_h: int | None = None,
        full_w: int | None = None,
        smooth: bool = False,
        anchor_ref: int | None = 0,
        pre_shifts: tuple[np.ndarray, np.ndarray] | None = None,
        use_fp32_ifft: bool = True,
    ) -> np.ndarray:
        """Run batched rfft2 + iterative alignment fully on Blackhole (zero spectra D2H/H2D)."""
        n_frames, h, w = frames.shape
        if n_frames <= 1:
            return np.zeros((n_frames, 2), dtype=np.float64)
        ttnn = self.fft._ttnn
        fx = np.fft.rfftfreq(w).astype(np.float32)
        fy = np.fft.fftfreq(h).astype(np.float32)
        sy = float(h) / float(full_h or h)
        sx = float(w) / float(full_w or w)
        r2_full = ((fy * sy)[:, None] ** 2 + (fx * sx)[None, :] ** 2).astype(np.float32)

        max_chunk = max(1, (16 * 1024 * 1024) // (h * w))
        sr_parts, si_parts = [], []
        use_bf16_align = self.fft.precision == "fast" and (h % 32 == 0) and (w % 32 == 0)
        from tt_cryo.preprocess._motioncorr_fast import f32_to_bf16_fast
        torch_mod = self.fft._torch
        for i0 in range(0, n_frames, max_chunk):
            i1 = min(i0 + max_chunk, n_frames)
            cb = i1 - i0
            if use_bf16_align:
                sub_f = np.ascontiguousarray(frames[i0:i1], dtype=np.float32)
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
                xr_tt = self.fft._to_tt(np.ascontiguousarray(frames[i0:i1], dtype=np.float32), tile=True)
            yr_tt, yi_tt = self.fft.rfft2_device_batched(xr_tt, cb, h, w, keep_padded=True)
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
            cx = self.fft._to_tt(np.cos(px)[:, None, :], tile=True)
            sx = self.fft._to_tt(np.sin(px)[:, None, :], tile=True)
            cy = self.fft._to_tt(np.cos(py)[:, :, None], tile=True)
            sy = self.fft._to_tt(np.sin(py)[:, :, None], tile=True)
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
            r2_full,
            bfactor=bfactor,
            max_iter=max_iter,
            tol_px=tol_px,
            search_window=search_window,
            smooth=smooth,
            anchor_ref=anchor_ref,
            spec_tt=(spec_r, spec_i),
            use_fp32_ifft=use_fp32_ifft,
        )

    def _align_patches_batched_on_device(
        self,
        all_patches: np.ndarray,
        all_res_gx: np.ndarray,
        all_res_gy: np.ndarray,
        *,
        bfactor: float,
        max_iter: int,
        tol_px: float,
        search_window: int,
        full_h: int,
        full_w: int,
        smooth: bool = False,
        anchor_ref: int | None = 0,
    ) -> np.ndarray:
        """Align all ``P`` local patches ``(P, T, H, W)`` in one batched Blackhole loop."""
        ttnn = self.fft._ttnn
        torch_mod = self.fft._torch
        from tt_cryo.preprocess._motioncorr_fast import f32_to_bf16_fast

        n_patches, n_frames, h, w = all_patches.shape
        fx = np.fft.rfftfreq(w).astype(np.float32)
        fy = np.fft.fftfreq(h).astype(np.float32)
        r2_full = (fx[None, :] * (float(w) / float(full_w))) ** 2 + (
            fy[:, None] * (float(h) / float(full_h))
        ) ** 2

        total_frames = n_patches * n_frames
        flat_frames = all_patches.reshape(total_frames, h, w)
        max_chunk = max(1, (68 * 1024 * 1024) // (h * w))

        sr_parts: list[Any] = []
        si_parts: list[Any] = []
        for i0 in range(0, total_frames, max_chunk):
            i1 = min(i0 + max_chunk, total_frames)
            cb = i1 - i0
            sub_f = flat_frames[i0:i1]
            if sub_f.dtype == np.uint16:
                t_bf = torch_mod.from_numpy(np.ascontiguousarray(sub_f)).view(torch_mod.bfloat16)
            else:
                u16 = f32_to_bf16_fast(sub_f)
                if u16 is not None:
                    t_bf = torch_mod.from_numpy(u16).view(torch_mod.bfloat16)
                else:
                    t_bf = torch_mod.from_numpy(np.ascontiguousarray(sub_f, dtype=np.float32)).to(torch_mod.bfloat16)
            rm_bf = ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            xr_tt = ttnn.tilize(rm_bf)
            ttnn.deallocate(rm_bf)
            yr_tt, yi_tt = self.fft.rfft2_device_batched(xr_tt, cb, h, w, keep_padded=True)
            ttnn.deallocate(xr_tt)
            sr_parts.append(yr_tt)
            si_parts.append(yi_tt)

        if len(sr_parts) == 1:
            spec_r_flat, spec_i_flat = sr_parts[0], si_parts[0]
        else:
            spec_r_flat = ttnn.concat(sr_parts, dim=0)
            spec_i_flat = ttnn.concat(si_parts, dim=0)
            for t in sr_parts:
                ttnn.deallocate(t)
            for t in si_parts:
                ttnn.deallocate(t)

        w_half = w // 2 + 1
        w_pad = int(spec_r_flat.shape[2])
        fx_pad = np.zeros((w_pad,), dtype=np.float32)
        fx_pad[:w_half] = fx

        # Apply residual global pre-shifts across all P*T frames in one batched pass
        res_gx_flat = all_res_gx.reshape(total_frames).astype(np.float32)
        res_gy_flat = all_res_gy.reshape(total_frames).astype(np.float32)
        px = (-2.0 * np.pi) * (res_gx_flat[:, None] * fx_pad[None, :])
        py = (-2.0 * np.pi) * (res_gy_flat[:, None] * fy[None, :])
        cx = self.fft._to_tt(np.cos(px)[:, None, :], tile=True)
        sx = self.fft._to_tt(np.sin(px)[:, None, :], tile=True)
        cy = self.fft._to_tt(np.cos(py)[:, :, None], tile=True)
        sy = self.fft._to_tt(np.sin(py)[:, :, None], tile=True)
        tr = ttnn.mul(spec_r_flat, cx)
        m1 = ttnn.mul(spec_i_flat, sx)
        ttnn.sub_(tr, m1)
        ttnn.deallocate(m1)
        ti = ttnn.mul(spec_r_flat, sx)
        ttnn.deallocate(spec_r_flat)
        m2 = ttnn.mul(spec_i_flat, cx)
        ttnn.deallocate(spec_i_flat)
        ttnn.add_(ti, m2)
        ttnn.deallocate(m2)
        ttnn.deallocate(cx)
        ttnn.deallocate(sx)
        spec_r_flat = ttnn.mul(tr, cy)
        m3 = ttnn.mul(ti, sy)
        ttnn.sub_(spec_r_flat, m3)
        ttnn.deallocate(m3)
        spec_i_flat = ttnn.mul(tr, sy)
        ttnn.deallocate(tr)
        m4 = ttnn.mul(ti, cy)
        ttnn.deallocate(ti)
        ttnn.add_(spec_i_flat, m4)
        ttnn.deallocate(m4)
        ttnn.deallocate(cy)
        ttnn.deallocate(sy)

        spec_r_bf = ttnn.typecast(spec_r_flat, ttnn.bfloat16)
        spec_i_bf = ttnn.typecast(spec_i_flat, ttnn.bfloat16)
        ttnn.deallocate(spec_r_flat)
        ttnn.deallocate(spec_i_flat)

        shifts = np.zeros((n_patches, n_frames, 2), dtype=np.float64)
        active = np.ones((n_patches,), dtype=bool)
        sw = min(int(search_window), h // 2, w // 2)
        sw_c = max(16, ((sw + 15) // 16) * 16)
        sw_c = min(sw_c, (h // 2) & ~15, (w // 2) & ~15)
        use_direct_corner = (sw_c >= 16) and (2 * sw_c < h) and (2 * sw_c < w)
        sw_pad = ((sw + 31) // 32) * 32
        crop_corners = (2 * sw_pad < h) and (2 * sw_pad < w)

        # Band-limit patch spectra in direct-corner mode: B-factor >= 100 attenuates k > 64 strongly
        if use_direct_corner and h >= 256 and w >= 256 and bfactor >= 100.0:
            kp = 64
            rp = ttnn.slice(spec_r_bf, [0, 0, 0], [total_frames, kp, kp])
            rn = ttnn.slice(spec_r_bf, [0, h - kp, 0], [total_frames, h, kp])
            ip = ttnn.slice(spec_i_bf, [0, 0, 0], [total_frames, kp, kp])
            in_ = ttnn.slice(spec_i_bf, [0, h - kp, 0], [total_frames, h, kp])
            ttnn.deallocate(spec_r_bf)
            ttnn.deallocate(spec_i_bf)
            spec_r_bf = ttnn.concat([rp, rn], dim=1)
            spec_i_bf = ttnn.concat([ip, in_], dim=1)
            ttnn.deallocate(rp)
            ttnn.deallocate(rn)
            ttnn.deallocate(ip)
            ttnn.deallocate(in_)
            h_eff = 2 * kp
            w_eff = kp
            w_half_eff = kp
            fx_pad = fx[:kp].copy()
            fy = np.concatenate([fy[:kp], fy[h - kp : h]])
            r2_full = (fx_pad[None, :] * (float(w) / float(full_w))) ** 2 + (
                fy[:, None] * (float(h) / float(full_h))
            ) ** 2
            kx_arr = np.arange(kp, dtype=np.float64)[:, None]
            ky_arr = np.concatenate([np.arange(0, kp), np.arange(h - kp, h)]).astype(np.float64)[:, None]
        else:
            h_eff = h
            w_eff = w_pad
            w_half_eff = w_half
            kx_arr = np.arange(w_half, dtype=np.float64)[:, None]
            ky_arr = np.arange(h, dtype=np.float64)[:, None]

        spec_r = ttnn.reshape(spec_r_bf, (n_patches, n_frames, h_eff, w_eff))
        spec_i = ttnn.reshape(spec_i_bf, (n_patches, n_frames, h_eff, w_eff))

        if use_direct_corner:
            c_key = ("patch_corner", h, w, h_eff, w_eff, sw_c)
            c_entry = self._corner_dft_cache.get(c_key)
            if c_entry is None:
                x_idx = np.concatenate([np.arange(0, sw_c), np.arange(w - sw_c, w)]).astype(np.float64)
                y_idx = np.concatenate([np.arange(0, sw_c), np.arange(h - sw_c, h)]).astype(np.float64)
                alpha = np.full((w_half_eff, 1), 2.0, dtype=np.float64)
                alpha[0, 0] = 1.0
                if w % 2 == 0 and w_half_eff == w_half:
                    alpha[w_half_eff - 1, 0] = 1.0
                ang_x = (2.0 * np.pi / float(w)) * (kx_arr * x_idx[None, :])
                ex_cs = np.zeros((w_eff, 4 * sw_c), dtype=np.float32)
                ex_cs[:w_half_eff, : 2 * sw_c] = (alpha * np.cos(ang_x)).astype(np.float32)
                ex_cs[:w_half_eff, 2 * sw_c :] = (alpha * np.sin(ang_x)).astype(np.float32)
                ang_y = (2.0 * np.pi / float(h)) * (ky_arr * y_idx[None, :])
                scale = 1.0 / float(h * w)
                ey_c = (scale * np.cos(ang_y)).astype(np.float32)
                ey_s = (scale * np.sin(ang_y)).astype(np.float32)
                ex_cs_tt = self.fft._to_tt(ex_cs, tile=True, dtype=ttnn.bfloat16)
                ey_c_tt = self.fft._to_tt(ey_c, tile=True, dtype=ttnn.bfloat16)
                ey_s_tt = self.fft._to_tt(ey_s, tile=True, dtype=ttnn.bfloat16)
                c_entry = (ex_cs_tt, ey_c_tt, ey_s_tt)
                self._corner_dft_cache[c_key] = c_entry
            ex_cs_tt, ey_c_tt, ey_s_tt = c_entry

        try:
            for it in range(max_iter):
                if not np.any(active):
                    break
                cur_b = max(20.0, float(bfactor) - 2.0 * float(it))
                plp_key = ("patch_lp", h_eff, w_eff, full_h, full_w, round(cur_b, 4))
                lp_tt = self._lp_cache.get(plp_key)
                if lp_tt is None:
                    lp_np = np.zeros((1, 1, h_eff, w_eff), dtype=np.float32)
                    lp_np[0, 0, :, :w_half_eff] = np.exp(-2.0 * cur_b * r2_full).astype(np.float32)
                    lp_np[0, 0, 0, 0] = 0.0
                    lp_tt = self.fft._to_tt(lp_np, tile=True, dtype=ttnn.bfloat16)
                    self._lp_cache[plp_key] = lp_tt

                if it == 0:
                    sh_r, sh_i = spec_r, spec_i
                    owns_sh = False
                else:
                    sx_cur = shifts[:, :, 0].reshape(total_frames).astype(np.float32)
                    sy_cur = shifts[:, :, 1].reshape(total_frames).astype(np.float32)
                    px = (-2.0 * np.pi) * (sx_cur[:, None] * fx_pad[None, :])
                    py = (-2.0 * np.pi) * (sy_cur[:, None] * fy[None, :])
                    cx = self.fft._to_tt(np.cos(px).reshape(n_patches, n_frames, 1, w_eff), tile=True, dtype=ttnn.bfloat16)
                    sx = self.fft._to_tt(np.sin(px).reshape(n_patches, n_frames, 1, w_eff), tile=True, dtype=ttnn.bfloat16)
                    cy = self.fft._to_tt(np.cos(py).reshape(n_patches, n_frames, h_eff, 1), tile=True, dtype=ttnn.bfloat16)
                    sy = self.fft._to_tt(np.sin(py).reshape(n_patches, n_frames, h_eff, 1), tile=True, dtype=ttnn.bfloat16)
                    tr = ttnn.mul(spec_r, cx)
                    m1 = ttnn.mul(spec_i, sx)
                    ttnn.sub_(tr, m1)
                    ttnn.deallocate(m1)
                    ti = ttnn.mul(spec_r, sx)
                    m2 = ttnn.mul(spec_i, cx)
                    ttnn.add_(ti, m2)
                    ttnn.deallocate(m2)
                    ttnn.deallocate(cx)
                    ttnn.deallocate(sx)
                    sh_r = ttnn.mul(tr, cy)
                    m3 = ttnn.mul(ti, sy)
                    ttnn.sub_(sh_r, m3)
                    ttnn.deallocate(m3)
                    sh_i = ttnn.mul(tr, sy)
                    ttnn.deallocate(tr)
                    m4 = ttnn.mul(ti, cy)
                    ttnn.deallocate(ti)
                    ttnn.add_(sh_i, m4)
                    ttnn.deallocate(m4)
                    ttnn.deallocate(cy)
                    ttnn.deallocate(sy)
                    owns_sh = True

                sum_r = ttnn.sum(sh_r, dim=1, keepdim=True)
                sum_i = ttnn.sum(sh_i, dim=1, keepdim=True)
                ref_r = ttnn.sub(sum_r, sh_r)
                ref_i = ttnn.sub(sum_i, sh_i)
                ttnn.deallocate(sum_r)
                ttnn.deallocate(sum_i)

                xc_r = ttnn.mul(ref_r, sh_r)
                m1 = ttnn.mul(ref_i, sh_i)
                ttnn.add_(xc_r, m1)
                ttnn.deallocate(m1)
                ttnn.mul_(xc_r, lp_tt)
                xc_i = ttnn.mul(ref_i, sh_r)
                m2 = ttnn.mul(ref_r, sh_i)
                ttnn.sub_(xc_i, m2)
                ttnn.deallocate(m2)
                ttnn.mul_(xc_i, lp_tt)
                ttnn.deallocate(ref_r)
                ttnn.deallocate(ref_i)
                if owns_sh:
                    ttnn.deallocate(sh_r)
                    ttnn.deallocate(sh_i)

                xc_r_flat = ttnn.reshape(xc_r, (total_frames, h_eff, w_eff))
                xc_i_flat = ttnn.reshape(xc_i, (total_frames, h_eff, w_eff))
                if use_direct_corner:
                    sw2 = 2 * sw_c
                    u_cs = self.fft._mm_fast(xc_r_flat, ex_cs_tt)
                    v_cs = self.fft._mm_fast(xc_i_flat, ex_cs_tt)
                    ttnn.deallocate(xc_r)
                    ttnn.deallocate(xc_i)
                    u_c = ttnn.slice(u_cs, [0, 0, 0], [total_frames, h_eff, sw2])
                    u_s = ttnn.slice(u_cs, [0, 0, sw2], [total_frames, h_eff, 2 * sw2])
                    ttnn.deallocate(u_cs)
                    v_c = ttnn.slice(v_cs, [0, 0, 0], [total_frames, h_eff, sw2])
                    v_s = ttnn.slice(v_cs, [0, 0, sw2], [total_frames, h_eff, 2 * sw2])
                    ttnn.deallocate(v_cs)
                    ttnn.sub_(u_c, v_s)
                    ttnn.add_(u_s, v_c)
                    ttnn.deallocate(v_c)
                    ttnn.deallocate(v_s)
                    a_rt = ttnn.transpose(u_c, 1, 2)
                    a_it = ttnn.transpose(u_s, 1, 2)
                    ttnn.deallocate(u_c)
                    ttnn.deallocate(u_s)
                    c_r = self.fft._mm_fast(a_rt, ey_c_tt)
                    d_i = self.fft._mm_fast(a_it, ey_s_tt)
                    ttnn.deallocate(a_rt)
                    ttnn.deallocate(a_it)
                    ttnn.sub_(c_r, d_i)
                    ttnn.deallocate(d_i)
                    surf_t = ttnn.transpose(c_r, 1, 2)
                    ttnn.deallocate(c_r)
                    surfs = self.fft._from_tt(surf_t).reshape(n_patches, n_frames, sw2, sw2)
                    ttnn.deallocate(surf_t)
                else:
                    surfs_list = []
                    for i0 in range(0, total_frames, max_chunk):
                        i1 = min(i0 + max_chunk, total_frames)
                        cb = i1 - i0
                        if cb == total_frames:
                            sub_r, sub_i = xc_r_flat, xc_i_flat
                            owns_sub = False
                        else:
                            sub_r = ttnn.slice(xc_r_flat, [i0, 0, 0], [i1, h, w_pad])
                            sub_i = ttnn.slice(xc_i_flat, [i0, 0, 0], [i1, h, w_pad])
                            owns_sub = True
                        yr = self.fft.irfft2_device_batched(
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
                            surfs_list.append(self.fft._from_tt(small))
                            ttnn.deallocate(small)
                        else:
                            surfs_list.append(self.fft._from_tt(yr))
                            ttnn.deallocate(yr)
                    ttnn.deallocate(xc_r)
                    ttnn.deallocate(xc_i)

                    surfs = (surfs_list[0] if len(surfs_list) == 1 else np.concatenate(surfs_list, axis=0)).reshape(
                        n_patches, n_frames, -1, 2 * sw_pad if crop_corners else w
                    )
                for pi in range(n_patches):
                    if not active[pi]:
                        continue
                    max_delta = 0.0
                    for t in range(n_frames):
                        dx, dy = find_subpixel_peak(surfs[pi, t], search_window=search_window)
                        shifts[pi, t, 0] += dx
                        shifts[pi, t, 1] += dy
                        step = float(np.hypot(dx, dy))
                        if step > max_delta:
                            max_delta = step
                    if max_delta < tol_px:
                        active[pi] = False

            for pi in range(n_patches):
                if smooth and n_frames >= 12:
                    shifts[pi] = _smooth_shifts_mc3(shifts[pi])
                if anchor_ref is not None:
                    shifts[pi] -= shifts[pi, anchor_ref : anchor_ref + 1, :]
            return shifts
        finally:
            ttnn.deallocate(spec_r)
            ttnn.deallocate(spec_i)

    def _align_spectra_on_device(
        self,
        spectra: np.ndarray | None,
        h: int,
        w: int,
        fx: np.ndarray,
        fy: np.ndarray,
        r2_full: np.ndarray,
        *,
        bfactor: float,
        max_iter: int,
        tol_px: float,
        search_window: int,
        smooth: bool = False,
        anchor_ref: int | None = 0,
        spec_tt: tuple[Any, Any] | None = None,
        use_fp32_ifft: bool = True,
    ) -> np.ndarray:
        """Keep ``(T, H, W_pad)`` spectra resident on Blackhole across alignment iterations."""
        ttnn = self.fft._ttnn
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
            spec_r = self.fft._to_tt(sr_np, tile=True)
            spec_i = self.fft._to_tt(si_np, tile=True)

        shifts = np.zeros((n_frames, 2), dtype=np.float64)
        fx_pad = np.zeros((w_pad,), dtype=np.float32)
        fx_pad[:w_half] = fx

        max_chunk = max(1, (16 * 1024 * 1024) // (h * w))

        # Tile-aligned corner windowing reduces D2H by up to 16x on 1024x1024
        sw = min(int(search_window), h // 2, w // 2)
        sw_pad = ((sw + 31) // 32) * 32
        crop_corners = (2 * sw_pad < h) and (2 * sw_pad < w)

        try:
            for it in range(max_iter):
                cur_b = max(20.0, float(bfactor) - 2.0 * float(it))
                lp_np = np.zeros((1, h, w_pad), dtype=np.float32)
                lp_np[0, :, :w_half] = np.exp(-2.0 * cur_b * r2_full).astype(np.float32)
                lp_np[0, 0, 0] = 0.0
                lp_tt = self.fft._to_tt(lp_np, tile=True)

                if it == 0:
                    sh_r, sh_i = spec_r, spec_i
                    owns_sh = False
                else:
                    dx_arr = shifts[:, 0].astype(np.float32)[:, None]
                    dy_arr = shifts[:, 1].astype(np.float32)[:, None]
                    px = (-2.0 * np.pi) * (dx_arr * fx_pad[None, :])
                    py = (-2.0 * np.pi) * (dy_arr * fy[None, :])
                    cx = self.fft._to_tt(np.cos(px)[:, None, :], tile=True)
                    sx = self.fft._to_tt(np.sin(px)[:, None, :], tile=True)
                    cy = self.fft._to_tt(np.cos(py)[:, :, None], tile=True)
                    sy = self.fft._to_tt(np.sin(py)[:, :, None], tile=True)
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

                sum_r = _tree_sum_dim0(ttnn, sh_r)
                sum_i = _tree_sum_dim0(ttnn, sh_i)
                ref_r = ttnn.sub(sum_r, sh_r)
                ref_i = ttnn.sub(sum_i, sh_i)
                ttnn.deallocate(sum_r)
                ttnn.deallocate(sum_i)

                # xcorr = ref * conj(sh) * lowpass
                xc_r = ttnn.mul(ttnn.add(ttnn.mul(ref_r, sh_r), ttnn.mul(ref_i, sh_i)), lp_tt)
                xc_i = ttnn.mul(ttnn.sub(ttnn.mul(ref_i, sh_r), ttnn.mul(ref_r, sh_i)), lp_tt)
                ttnn.deallocate(ref_r)
                ttnn.deallocate(ref_i)
                ttnn.deallocate(lp_tt)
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
                    ifft_eng = self.fft_align if use_fp32_ifft else self.fft
                    yr = ifft_eng.irfft2_device_batched(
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
                        surfs_list.append(self.fft._from_tt(small))
                        ttnn.deallocate(small)
                    else:
                        surfs_list.append(self.fft._from_tt(yr))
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
                if max_delta < tol_px:
                    break
            if smooth and n_frames >= 12:
                shifts = _smooth_shifts_mc3(shifts)
            if anchor_ref is not None:
                shifts -= shifts[anchor_ref : anchor_ref + 1, :]
            return shifts
        finally:
            ttnn.deallocate(spec_r)
            ttnn.deallocate(spec_i)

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
        frame_doses: np.ndarray | None = None,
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
        else:
            h1 = h2 = w1 = w2 = w2_keep = 0

        if shifts is not None:
            af_key = (h, w, w_work, use_4d_native)
            af_entry = self._acc_freq_cache.get(af_key)
            if af_entry is None:
                if use_4d_native:
                    fy_4d = np.fft.fftfreq(h).astype(np.float32).reshape(1, 1, h2, h1)
                    fx_4d = np.zeros((w_work,), dtype=np.float32)
                    fx_4d[:w_half] = np.fft.rfftfreq(w).astype(np.float32)
                    fx_4d = fx_4d.reshape(w2_keep, w1, 1, 1)
                    fx_tt = self.fft._to_tt(fx_4d, tile=True)
                    fy_tt = self.fft._to_tt(fy_4d, tile=True)
                else:
                    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
                    fx_full = np.zeros((1, w_work), dtype=np.float32)
                    fx_full[0, :w_half] = np.fft.rfftfreq(w).astype(np.float32)
                    fx_tt = self.fft._to_tt(fx_full, tile=True)
                    fy_tt = self.fft._to_tt(fy, tile=True)
                self._acc_freq_cache[af_key] = (fx_tt, fy_tt)
            else:
                fx_tt, fy_tt = af_entry

        eff_doses = _resolve_frame_doses(n_frames, dose_per_frame, frame_doses)
        use_dw = eff_doses is not None
        uniform_dw = (
            use_dw
            and eff_doses is not None
            and float(np.max(np.abs(eff_doses - eff_doses[0]))) <= 1e-9 * max(1.0, float(eff_doses[0]))
        )
        step_w_tt: Any = None
        step_w_cache: dict[float, Any] = {}
        wt_tt: Any = None
        inv_norm_tt: Any = None
        if use_dw:
            assert eff_doses is not None
            doses_key = tuple(round(float(d), 9) for d in eff_doses)
            adw_key = (
                out_h,
                out_w,
                out_w_work,
                use_4d_native,
                round(float(pixel_size_angstrom) * float(bin_factor), 6),
                round(float(voltage_kv), 3),
                doses_key,
            )
            adw_entry = self._acc_dw_cache.get(adw_key)
            if adw_entry is None:
                from tt_cryo.preprocess._motioncorr_fast import dose_weight_step_invnorm_fast

                fast_dw = (
                    dose_weight_step_invnorm_fast(
                        out_h,
                        out_w,
                        n_frames,
                        float(eff_doses[0]),
                        float(pixel_size_angstrom) * float(bin_factor),
                        float(voltage_kv),
                        out_w_work,
                        use_4d=use_4d_native,
                        h1=h1,
                        h2=h2,
                        w1=w1,
                        w2_keep=w2_keep,
                    )
                    if uniform_dw
                    else None
                )
                if fast_dw is not None:
                    step_w_arr, inv_norm_arr = fast_dw
                    step_w_tt = self.fft._to_tt(step_w_arr, tile=True)
                    inv_norm_tt = self.fft._to_tt(inv_norm_arr, tile=True)
                    step_w_cache = {doses_key[0]: step_w_tt}
                else:
                    dfy = np.fft.fftfreq(out_h, d=pixel_size_angstrom * bin_factor).astype(np.float32)[:, None]
                    dfx = np.fft.rfftfreq(out_w, d=pixel_size_angstrom * bin_factor).astype(np.float32)[None, :]
                    freq = np.sqrt(dfx * dfx + dfy * dfy)
                    ne = critical_dose_curve(freq, voltage_kv=voltage_kv)
                    neg_inv_2ne = (-1.0 / (2.0 * ne)).astype(np.float64)
                    neg_inv_2ne[0, 0] = 0.0  # exp(0) = 1.0 preserves DC
                    cum_d = np.cumsum(eff_doses)
                    d0 = float(eff_doses[0])
                    n_uni = 0
                    for d_val in eff_doses:
                        if abs(float(d_val) - d0) <= 1e-9 * max(1.0, abs(d0)):
                            n_uni += 1
                        else:
                            break
                    r0 = np.exp(2.0 * d0 * neg_inv_2ne)
                    omr = 1.0 - r0
                    sum_w2 = np.where(
                        omr > 1e-7,
                        r0 * (1.0 - np.power(r0, n_uni)) / np.where(omr > 1e-7, omr, 1.0),
                        float(n_uni),
                    )
                    for ti in range(n_uni, n_frames):
                        sum_w2 += np.exp(2.0 * float(cum_d[ti]) * neg_inv_2ne)
                    inv_norm = (1.0 / np.sqrt(np.maximum(sum_w2, 1e-12))).astype(np.float32)

                    if out_w_work > out_w_half:
                        inv_norm_pad = np.zeros((out_h, out_w_work), dtype=np.float32)
                        inv_norm_pad[:, :out_w_half] = inv_norm
                    else:
                        inv_norm_pad = inv_norm
                    if use_4d_native:
                        inv_norm_4d = np.ascontiguousarray(inv_norm_pad.reshape(h2, h1, w2_keep, w1).transpose(2, 3, 0, 1))
                        inv_norm_tt = self.fft._to_tt(inv_norm_4d, tile=True)
                    else:
                        inv_norm_tt = self.fft._to_tt(inv_norm_pad, tile=True)

                    step_w_cache = {}
                    for dk in set(doses_key):
                        sw_t = np.exp(float(dk) * neg_inv_2ne).astype(np.float32)
                        if out_w_work > out_w_half:
                            sw_pad = np.zeros((out_h, out_w_work), dtype=np.float32)
                            sw_pad[:, :out_w_half] = sw_t
                        else:
                            sw_pad = sw_t
                        if use_4d_native:
                            sw_arr = np.ascontiguousarray(sw_pad.reshape(h2, h1, w2_keep, w1).transpose(2, 3, 0, 1))
                        else:
                            sw_arr = sw_pad
                        step_w_cache[dk] = self.fft._to_tt(sw_arr, tile=True)
                    step_w_tt = step_w_cache[doses_key[0]]
                self._acc_dw_cache[adw_key] = (step_w_tt, inv_norm_tt, step_w_cache)
            else:
                step_w_tt, inv_norm_tt, step_w_cache = adw_entry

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
        from tt_cryo.preprocess._motioncorr_fast import f32_to_bf16_fast

        def _iter_bf16_frames() -> Iterable[Any]:
            for f in frames:
                if isinstance(f, np.ndarray) and f.dtype == np.uint16 and f.flags.c_contiguous:
                    t_bf = torch_mod.from_numpy(f).view(torch_mod.bfloat16).reshape(h, w)
                else:
                    u16 = f32_to_bf16_fast(f)
                    if u16 is not None:
                        t_bf = torch_mod.from_numpy(u16).view(torch_mod.bfloat16).reshape(h, w)
                    else:
                        t_f32 = torch_mod.from_numpy(np.ascontiguousarray(f, dtype=np.float32))
                        t_bf = t_f32.reshape(h, w).to(torch_mod.bfloat16)
                yield ttnn.from_torch(t_bf, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

        if use_bf16_h2d:
            raw_host_iter: Iterable[Any] = (
                _prefetch_iter(_iter_bf16_frames(), maxsize=2)
                if isinstance(frames, np.ndarray)
                else _iter_bf16_frames()
            )
            frame_iter: Iterable[Any] = self._iter_tilized_frames_device(raw_host_iter, h, w1, w2)
        else:
            frame_iter = frames

        rm_bf_dev: Any = None
        try:
            for t, frame in enumerate(frame_iter):
                if use_bf16_h2d:
                    yr, yi = self.fft.rfft2_device_4d(frame, h, w)
                    ttnn.deallocate(frame)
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
                    if use_dw:
                        if uniform_dw:
                            cur_step_tt = step_w_tt
                        else:
                            assert eff_doses is not None
                            dk = round(float(eff_doses[t]), 9)
                            cur_step_tt = step_w_cache[dk]
                        if use_4d_native or (use_padded and out_h % 32 == 0 and out_w_work % 32 == 0):
                            self._accum_dw_fused(sr, si, sum_r, sum_i, wt_tt, cur_step_tt, dw_r, dw_i)
                        else:
                            ttnn.add_(sum_r, sr)
                            ttnn.add_(sum_i, si)
                            ttnn.multiply_(wt_tt, cur_step_tt)
                            ttnn.multiply_(sr, wt_tt)
                            ttnn.multiply_(si, wt_tt)
                            ttnn.add_(dw_r, sr)
                            ttnn.add_(dw_i, si)
                    else:
                        ttnn.add_(sum_r, sr)
                        ttnn.add_(sum_i, si)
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
            if wt_tt is not None and wt_tt is not step_w_tt:
                ttnn.deallocate(wt_tt)

    def correct(
        self,
        movie: np.ndarray,
        *,
        gain_ref: np.ndarray | None = None,
        frame_doses: Sequence[float] | None = None,
        pre_ds2: np.ndarray | None = None,
    ) -> MotionCorrResult:
        """Run full motion correction on a ``(T, H, W)`` float32 (or BF16 uint16) movie stack."""
        t0 = time.perf_counter()
        cfg = self.config
        is_bf16_u16 = isinstance(movie, np.ndarray) and movie.dtype == np.uint16 and movie.flags.c_contiguous
        if is_bf16_u16:
            if movie.ndim != 3:
                raise ValueError(f"Expected 3D movie stack (T, H, W), got shape {movie.shape}")
            n_frames, h, w = movie.shape
        else:
            frames_f32 = np.asarray(movie, dtype=np.float32)
            if frames_f32.ndim != 3:
                raise ValueError(f"Expected 3D movie stack (T, H, W), got shape {frames_f32.shape}")
            n_frames, h, w = frames_f32.shape
        if self.device is not None:
            program_cache_for(self.device, "motioncor3", (n_frames, h, w, is_bf16_u16, gain_ref is None,
                                                          None if pre_ds2 is None else pre_ds2.shape))

        use_patches = cfg.patch_x > 1 or cfg.patch_y > 1
        out_h = (h // max(1, int(cfg.bin_factor))) & ~1
        out_w = (w // max(1, int(cfg.bin_factor))) & ~1
        crop_scale = float(out_h * out_w) / float(h * w)
        anchor_ref = _resolve_fm_ref(cfg.fm_ref, n_frames, use_patches=use_patches)
        eff_doses = _resolve_frame_doses(
            n_frames,
            cfg.dose_per_frame,
            frame_doses if frame_doses is not None else cfg.frame_doses,
        )

        # Fast-path: Single-pass 4k rfft2 + Ozaki FP32 Direct Corner IDFT +
        # in-place 2D resident accumulation on Blackhole (1x1 global mode).
        w_keep_est = ((w // 2 + 1 + 63) // 64) * 64
        can_single_pass_bh = (
            (not use_patches)
            and self.device is not None
            and n_frames > 1
            and out_h == h
            and out_w == w
            and h >= 2048
            and w >= 2048
            and (h % 64 == 0)
            and (w % 64 == 0)
            and self.fft._is_4d_tile_aligned(h, w)
            and (n_frames * w_keep_est * h * 8 <= 6_500_000_000)
        )

        xcf_bin_eff = max(1, int(cfg.xcf_bin))
        can_patch_on_device_bh = (
            use_patches
            and self.device is not None
            and self.fft.precision == "fast"
            and n_frames > 1
            and out_h == h
            and out_w == w
            and h >= 2048
            and w >= 2048
            and (h % 64 == 0)
            and (w % 64 == 0)
            and ((h // 2) % 64 == 0)
            and ((w // 2) % 64 == 0)
            and ((w // 4) % 1024 == 0)
            and xcf_bin_eff >= 2
            and (h // int(cfg.patch_y)) >= 512
            and (w // int(cfg.patch_x)) >= 512
            and self.fft._is_4d_tile_aligned(h, w)
            and self.fft._is_4d_tile_aligned(h // 2, w // 2)
        )

        if is_bf16_u16 and (not (can_single_pass_bh or can_patch_on_device_bh) or gain_ref is not None):
            # Materialize float32 from BF16 uint16 if fallback patch mode or gain multiplication is needed
            frames = (movie.astype(np.uint32) << 16).view(np.float32)
        elif is_bf16_u16:
            frames = movie
        else:
            frames = frames_f32

        if gain_ref is not None:
            frames = frames * np.asarray(gain_ref, dtype=np.float32)[None, :, :]

        patch_shifts: np.ndarray | None = None
        patch_coeffs: np.ndarray | None = None

        if can_single_pass_bh:
            global_shifts, sum_unweighted, sum_dw = self._correct_global_single_pass_device(
                frames,
                cfg,
                eff_doses,
                anchor_ref,
            )
        elif can_patch_on_device_bh:
            global_shifts, patch_shifts, patch_coeffs, sum_unweighted, sum_dw = self._correct_patch_on_device(
                frames,
                cfg,
                eff_doses,
                anchor_ref,
            )
        else:
            # 1. Global iterative alignment on Fourier-cropped or 2x downsampled XCF grid
            xcf_bin = max(1, int(cfg.xcf_bin))
            if h // xcf_bin < 64 or w // xcf_bin < 64:
                xcf_bin = 1
            xcf_h = (h // xcf_bin) & ~1
            xcf_w = (w // xcf_bin) & ~1

            frame_specs: np.ndarray | None = None
            use_direct_corner_ds2 = (
                self.device is not None
                and xcf_bin >= 2
                and (h % 2 == 0)
                and (w % 2 == 0)
                and (h // 2) >= 1024
                and (w // 2) >= 1024
                and ((h // 2) % 64 == 0)
                and ((w // 2) % 64 == 0)
                and self.fft._is_4d_tile_aligned(h // 2, w // 2)
            )
            if use_direct_corner_ds2:
                if pre_ds2 is None or pre_ds2.shape != (n_frames, h // 2, w // 2):
                    pre_ds2 = _box_downsample(frames, 2)
                global_shifts = self._align_frames_direct_corner_device(
                    pre_ds2,
                    full_h=h,
                    full_w=w,
                    cfg=cfg,
                    anchor_ref=anchor_ref,
                )
            elif self.device is not None and xcf_bin > 1 and h % xcf_bin == 0 and w % xcf_bin == 0 and xcf_h % 32 == 0 and xcf_w % 32 == 0:
                xcf_frames = _box_downsample(frames, xcf_bin)
                if xcf_bin == 2 and use_patches:
                    pre_ds2 = xcf_frames
                xcf_shifts = self._align_frames_on_device(
                    xcf_frames,
                    bfactor=cfg.bfactor,
                    max_iter=cfg.max_iter,
                    tol_px=cfg.tol_px / float(xcf_bin),
                    search_window=cfg.search_window,
                    full_h=h,
                    full_w=w,
                    smooth=cfg.smooth_trajectory,
                    anchor_ref=anchor_ref,
                )
                global_shifts = np.empty_like(xcf_shifts)
                global_shifts[:, 0] = xcf_shifts[:, 0] * (float(w) / float(xcf_w))
                global_shifts[:, 1] = xcf_shifts[:, 1] * (float(h) / float(xcf_h))
            elif self.device is not None and xcf_bin == 1 and h % 32 == 0 and w % 32 == 0 and h <= 2048 and w <= 2048:
                global_shifts = self._align_frames_on_device(
                    frames,
                    bfactor=cfg.bfactor,
                    max_iter=cfg.max_iter,
                    tol_px=cfg.tol_px,
                    search_window=cfg.search_window,
                    full_h=h,
                    full_w=w,
                    smooth=cfg.smooth_trajectory,
                    anchor_ref=anchor_ref,
                )
            else:
                # Exact Fourier-cropped XCF (matches MotionCor3 CFullAlign with zero aliasing)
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
                    full_h=h,
                    full_w=w,
                    smooth=cfg.smooth_trajectory,
                    anchor_ref=anchor_ref,
                )
                global_shifts = np.empty_like(xcf_shifts)
                global_shifts[:, 0] = xcf_shifts[:, 0] * (float(w) / float(xcf_w))
                global_shifts[:, 1] = xcf_shifts[:, 1] * (float(h) / float(xcf_h))

            # 2. Optional 5x5 local patch alignment + polynomial motion model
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
                        frame_doses=eff_doses,
                    )
                else:
                    if frame_specs is None:
                        frame_specs = self.fft.rfft2(frames)
                    sum_spec = np.zeros((out_h, out_w // 2 + 1), dtype=np.complex64)
                    dw_weights = (
                        dose_weight_filter(
                            out_h,
                            out_w,
                            n_frames,
                            float(eff_doses[0]),
                            cfg.pixel_size_angstrom * cfg.bin_factor,
                            cfg.voltage_kv,
                            frame_doses=eff_doses,
                        )
                        if eff_doses is not None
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
                # Crop overlapping tile-aligned patches (1024x1024 on 4k for 4x higher
                # electron SNR on sparse EER, matching MotionCor3 CPatchAlign) directly
                # at integer-rounded global shifts, correcting border-clamped residuals.
                py, px = int(cfg.patch_y), int(cfg.patch_x)
                raw_ph = max(64, (h // py) & ~1)
                raw_pw = max(64, (w // px) & ~1)
                if h >= 2048 and raw_ph >= 512:
                    patch_h = 1024
                elif raw_ph >= 512:
                    patch_h = 512
                else:
                    patch_h = raw_ph & ~31 if raw_ph >= 128 else raw_ph
                if w >= 2048 and raw_pw >= 512:
                    patch_w = 1024
                elif raw_pw >= 512:
                    patch_w = 512
                else:
                    patch_w = raw_pw & ~31 if raw_pw >= 128 else raw_pw
                ys = np.linspace(0, h - patch_h, py).round().astype(int)
                xs = np.linspace(0, w - patch_w, px).round().astype(int)

                # Downsample 1024x1024 patches 4x -> 256x256 (or 512x512 2x -> 256x256)
                if patch_h >= 1024 and patch_w >= 1024 and h % 4 == 0 and w % 4 == 0:
                    p_bin = 4
                elif patch_h >= 512 and patch_w >= 512 and h % 2 == 0 and w % 2 == 0:
                    p_bin = 2
                else:
                    p_bin = 1
                pxh, pxw = patch_h // p_bin, patch_w // p_bin
                local_sw = max(4, min(cfg.search_window, max(4, 16 // p_bin), pxh // 4, pxw // 4))

                if p_bin > 1 and h % p_bin == 0 and w % p_bin == 0:
                    if p_bin == 2 and pre_ds2 is not None:
                        ds_frames = pre_ds2
                    elif p_bin == 4 and pre_ds2 is not None:
                        ds_frames = _box_downsample(pre_ds2, 2)
                    else:
                        ds_frames = _box_downsample(frames, p_bin)
                    ds_h, ds_w = ds_frames.shape[1], ds_frames.shape[2]
                    int_gx = np.rint(global_shifts[:, 0] / float(p_bin)).astype(int)
                    int_gy = np.rint(global_shifts[:, 1] / float(p_bin)).astype(int)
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
                patch_ref = anchor_ref if anchor_ref is not None else (n_frames // 2)
                use_batched_patches = (
                    self.device is not None and pxh % 32 == 0 and pxw % 32 == 0 and (py * px) > 1
                )
                if use_batched_patches:
                    n_p = py * px
                    all_patches = np.empty((n_p, n_frames, pxh, pxw), dtype=np.float32)
                    all_res_gx = np.empty((n_p, n_frames), dtype=np.float32)
                    all_res_gy = np.empty((n_p, n_frames), dtype=np.float32)
                    for iy, y0 in enumerate(ys):
                        for ix, x0 in enumerate(xs):
                            centers[idx, 0] = x0 + 0.5 * patch_w
                            centers[idx, 1] = y0 + 0.5 * patch_h
                            if ds_frames is not None:
                                dy0 = int(y0 // p_bin)
                                dx0 = int(x0 // p_bin)
                                for t in range(n_frames):
                                    sy0 = int(np.clip(dy0 - int_gy[t], 0, ds_h - pxh))
                                    sx0 = int(np.clip(dx0 - int_gx[t], 0, ds_w - pxw))
                                    all_patches[idx, t] = ds_frames[t, sy0 : sy0 + pxh, sx0 : sx0 + pxw]
                                    all_res_gx[idx, t] = float(global_shifts[t, 0] / float(p_bin) - (dx0 - sx0))
                                    all_res_gy[idx, t] = float(global_shifts[t, 1] / float(p_bin) - (dy0 - sy0))
                            else:
                                for t in range(n_frames):
                                    sy0 = int(np.clip(y0 - int_gy[t], 0, h - patch_h))
                                    sx0 = int(np.clip(x0 - int_gx[t], 0, w - patch_w))
                                    crop = frames[t, sy0 : sy0 + patch_h, sx0 : sx0 + patch_w]
                                    if p_bin > 1:
                                        all_patches[idx, t] = crop.reshape(pxh, p_bin, pxw, p_bin).mean(axis=(1, 3))
                                    else:
                                        all_patches[idx, t] = crop
                                    all_res_gx[idx, t] = float((global_shifts[t, 0] - (x0 - sx0)) / float(p_bin))
                                    all_res_gy[idx, t] = float((global_shifts[t, 1] - (y0 - sy0)) / float(p_bin))
                            idx += 1
                    batched_sh = self._align_patches_batched_on_device(
                        all_patches,
                        all_res_gx,
                        all_res_gy,
                        bfactor=cfg.bfactor,
                        max_iter=max(5, cfg.max_iter - 5),
                        tol_px=cfg.tol_px / float(p_bin),
                        search_window=local_sw,
                        full_h=patch_h,
                        full_w=patch_w,
                        smooth=cfg.smooth_trajectory,
                        anchor_ref=patch_ref,
                    )
                    patch_shifts = (batched_sh * float(p_bin)).reshape(py, px, n_frames, 2)
                else:
                    patch_buf = np.empty((n_frames, pxh, pxw), dtype=np.float32)
                    p_res_gx = np.empty((n_frames,), dtype=np.float32)
                    p_res_gy = np.empty((n_frames,), dtype=np.float32)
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
                                    p_res_gx[t] = float(global_shifts[t, 0] / float(p_bin) - (dx0 - sx0))
                                    p_res_gy[t] = float(global_shifts[t, 1] / float(p_bin) - (dy0 - sy0))
                            else:
                                for t in range(n_frames):
                                    sy0 = int(np.clip(y0 - int_gy[t], 0, h - patch_h))
                                    sx0 = int(np.clip(x0 - int_gx[t], 0, w - patch_w))
                                    crop = frames[t, sy0 : sy0 + patch_h, sx0 : sx0 + patch_w]
                                    if p_bin > 1:
                                        patch_buf[t] = crop.reshape(pxh, p_bin, pxw, p_bin).mean(axis=(1, 3))
                                    else:
                                        patch_buf[t] = crop
                                    p_res_gx[t] = float((global_shifts[t, 0] - (x0 - sx0)) / float(p_bin))
                                    p_res_gy[t] = float((global_shifts[t, 1] - (y0 - sy0)) / float(p_bin))
                            if self.device is not None and pxh % 32 == 0 and pxw % 32 == 0:
                                local_sh = self._align_frames_on_device(
                                    patch_buf,
                                    bfactor=cfg.bfactor,
                                    max_iter=max(5, cfg.max_iter - 5),
                                    tol_px=cfg.tol_px / float(p_bin),
                                    search_window=local_sw,
                                    full_h=patch_h,
                                    full_w=patch_w,
                                    smooth=cfg.smooth_trajectory,
                                    anchor_ref=patch_ref,
                                    pre_shifts=(p_res_gx, p_res_gy),
                                    use_fp32_ifft=False,
                                )
                            else:
                                res_phase = (-2.0 * np.pi) * (p_res_gx[:, None, None] * pfx + p_res_gy[:, None, None] * pfy)
                                res_ramp = (np.cos(res_phase) + 1j * np.sin(res_phase)).astype(np.complex64)
                                patch_specs = self.fft.rfft2(patch_buf) * res_ramp
                                local_sh = self._align_spectra_iterative(
                                    patch_specs,
                                    pxh,
                                    pxw,
                                    bfactor=cfg.bfactor,
                                    max_iter=max(5, cfg.max_iter - 5),
                                    tol_px=cfg.tol_px / float(p_bin),
                                    search_window=local_sw,
                                    full_h=patch_h,
                                    full_w=patch_w,
                                    smooth=cfg.smooth_trajectory,
                                    anchor_ref=patch_ref,
                                )
                            patch_shifts[iy, ix] = local_sh * float(p_bin)

                # Fit robust 3D spatial-temporal polynomial (Zheng et al. 2017 Eq. 3)
                patch_coeffs = fit_patch_polynomial_3d(
                    centers,
                    patch_shifts.reshape(py * px, n_frames, 2),
                    h,
                    w,
                    ref_frame=patch_ref,
                )

                # Single combined warp (global + local polynomial) directly from raw frames
                need_fourier = cfg.bin_factor > 1 or (eff_doses is not None)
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
                        frame_doses=eff_doses,
                    )
                else:
                    warped_stack = _warp_frames_poly(frames, global_shifts, patch_coeffs)
                    dw_weights = (
                        dose_weight_filter(
                            out_h,
                            out_w,
                            n_frames,
                            float(eff_doses[0]),
                            cfg.pixel_size_angstrom * cfg.bin_factor,
                            cfg.voltage_kv,
                            frame_doses=eff_doses,
                        )
                        if eff_doses is not None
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
                from tt_cryo.primitives.device import aiclk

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


def _is_non_movie_aux_file(p: Path) -> bool:
    name = p.name.lower()
    if any(tok in name for tok in ("gain", "defect", "_aligned.mrc", "_aligned_dw.mrc")):
        return True
    return False


def _discover_movies(input_path: str | Path) -> list[Path]:
    """Resolve a movie file (.eer/.tif/.tiff/.mrc/.mrcs), directory, or RELION movies STAR."""
    p = Path(input_path)
    if p.is_dir():
        found = [
            f
            for f in sorted(p.iterdir())
            if f.is_file() and f.suffix.lower() in _MOVIE_EXTENSIONS and not _is_non_movie_aux_file(f)
        ]
        return found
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
    mp: Path,
    cfg: MotionCorrConfig,
    *,
    gain_ref: np.ndarray | None = None,
    prefer_bf16: bool = False,
    bf16_buf_slot: list[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, list[float] | None, float | None, bool]:
    """Load a movie stack from ``.eer``, ``.tif``/``.tiff``, or ``.mrc``/``.mrcs``.

    Returns ``(frames, frame_doses, header_voxel_size, gain_already_applied)``.
    """
    suf = mp.suffix.lower()
    if suf == ".eer":
        if prefer_bf16:
            reuse_buf = bf16_buf_slot[0] if bf16_buf_slot is not None else None
            frames, _ds2, hdr = read_eer_bf16_ds2(
                mp,
                fmint_path=cfg.fmint_path,
                eer_grouping=cfg.eer_grouping,
                eer_sampling=cfg.eer_sampling,
                gain_ref=gain_ref,
                invert_gain=False,
                fold_remainder=cfg.fold_eer_remainder,
                threads=cfg.eer_threads,
                want_ds2=False,
                out_bf16_buf=reuse_buf,
            )
            if bf16_buf_slot is not None:
                bf16_buf_slot[0] = frames
        else:
            frames, hdr = read_eer(
                mp,
                fmint_path=cfg.fmint_path,
                eer_grouping=cfg.eer_grouping,
                eer_sampling=cfg.eer_sampling,
                gain_ref=gain_ref,
                invert_gain=False,  # gain_ref already prepared via _prepare_gain_ref
                fold_remainder=cfg.fold_eer_remainder,
                threads=cfg.eer_threads,
            )
        frame_doses = list(hdr.frame_doses) if hdr.frame_doses is not None else None
        return frames, frame_doses, None, (gain_ref is not None)
    if suf in (".tif", ".tiff"):
        frames = read_tiff_movie(mp)
        return frames, None, None, False
    data, hdr = read_mrc(mp)
    if data.ndim == 2:
        data = data[None, :, :]
    return data, None, float(hdr.voxel_size[0]), False


def _prepare_gain_ref(
    gain_path: str | Path | None,
    cfg: MotionCorrConfig,
    *,
    is_eer: bool,
    target_shape: tuple[int, int] | None = None,
) -> np.ndarray | None:
    if gain_path is None:
        return None
    invert = cfg.invert_gain if cfg.invert_gain is not None else is_eer
    return load_gain_ref(
        gain_path,
        rot_gain=cfg.rot_gain,
        flip_gain=cfg.flip_gain,
        invert=invert,
        defect_file=cfg.defect_file,
        target_shape=target_shape,
    )


def _write_movie_outputs(
    od: Path,
    stem: str,
    sum_unw: np.ndarray,
    sum_dw: np.ndarray | None,
    out_vox: float,
    meta: dict[str, Any],
) -> None:
    write_mrc(od / f"{stem}_aligned.mrc", sum_unw, voxel_size=out_vox)
    if sum_dw is not None:
        write_mrc(od / f"{stem}_aligned_DW.mrc", sum_dw, voxel_size=out_vox)
    (od / f"{stem}_shifts.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def correct_movie(
    movie_path: str | Path,
    out_dir: str | Path,
    *,
    config: MotionCorrConfig | None = None,
    gain_path: str | Path | None = None,
    gain_ref: np.ndarray | None = None,
    engine: MotionCor3Engine | None = None,
    preloaded: tuple[np.ndarray, list[float] | None, float | None, bool] | None = None,
    write_executor: ThreadPoolExecutor | None = None,
) -> dict[str, Any]:
    """Correct one movie file (.eer/.tif/.tiff/.mrc/.mrcs) and write sum(s) + shift metadata."""
    t_all = time.perf_counter()
    mp = Path(movie_path)
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    cfg = config or MotionCorrConfig()
    is_eer = mp.suffix.lower() == ".eer"

    eff_gain = gain_ref
    if eff_gain is None and gain_path is not None:
        target_shape = (4096 * max(1, int(cfg.eer_sampling)), 4096 * max(1, int(cfg.eer_sampling))) if is_eer else None
        eff_gain = _prepare_gain_ref(gain_path, cfg, is_eer=is_eer, target_shape=target_shape)

    if preloaded is not None:
        data, frame_doses, hdr_vox, gain_applied = preloaded
    else:
        prefer_bf16 = (
            is_eer
            and cfg.backend == "blackhole"
            and cfg.patch_x == 1
            and cfg.patch_y == 1
            and max(1, int(cfg.bin_factor)) == 1
        )
        data, frame_doses, hdr_vox, gain_applied = _load_movie_for_motioncorr(
            mp,
            cfg,
            gain_ref=eff_gain if is_eer else None,
            prefer_bf16=prefer_bf16,
        )

    if cfg.pixel_size_angstrom <= 0.0 and hdr_vox is not None and hdr_vox > 0.0:
        cfg.pixel_size_angstrom = hdr_vox

    # If gain was loaded without target shape and differs from frame shape, resize cleanly
    if eff_gain is not None and not gain_applied and eff_gain.shape != (data.shape[1], data.shape[2]):
        eff_gain = _prepare_gain_ref(gain_path, cfg, is_eer=is_eer, target_shape=(data.shape[1], data.shape[2]))

    owns = engine is None
    eng = engine if engine is not None else MotionCor3Engine(cfg)
    try:
        res = eng.correct(
            data,
            gain_ref=None if gain_applied else eff_gain,
            frame_doses=frame_doses,
        )
    finally:
        if owns:
            eng.close()

    stem = mp.stem
    out_vox = cfg.pixel_size_angstrom * max(1, int(cfg.bin_factor))
    sum_path = od / f"{stem}_aligned.mrc"
    dw_path: Path | None = (od / f"{stem}_aligned_DW.mrc") if res.sum_dose_weighted is not None else None

    meta = {
        "movie": str(mp),
        "frames": int(data.shape[0]),
        "shape": [int(data.shape[1]), int(data.shape[2])],
        "output_shape": [int(res.sum_unweighted.shape[0]), int(res.sum_unweighted.shape[1])],
        "backend": res.backend,
        "elapsed_s": res.elapsed_s,
        "e2e_s": time.perf_counter() - t_all,
        "aiclk_mhz": res.aiclk_mhz,
        "total_motion_px": res.total_motion_px,
        "early_motion_px": res.early_motion_px,
        "late_motion_px": res.late_motion_px,
        "global_shifts_px": res.global_shifts.tolist(),
        "sum_mrc": str(sum_path),
        "dose_weighted_mrc": str(dw_path) if dw_path is not None else None,
        "config": asdict(cfg),
    }
    if write_executor is not None:
        write_executor.submit(_write_movie_outputs, od, stem, res.sum_unweighted, res.sum_dose_weighted, out_vox, meta)
    else:
        _write_movie_outputs(od, stem, res.sum_unweighted, res.sum_dose_weighted, out_vox, meta)
    return meta


def _multichip_motioncorr_worker(
    chip_id: int,
    task_queue: Any,
    result_queue: Any,
    cfg_dict: dict[str, Any],
    out_dir_str: str,
    gain_path_str: str | None,
    n_workers: int,
) -> None:
    """Persistent per-chip streaming worker with overlapped decode + Blackhole + async MRC write."""
    os.environ["TT_VISIBLE_DEVICES"] = str(chip_id)
    n_cpus = os.cpu_count() or 8
    per_worker_threads = max(2, n_cpus // max(2, 2 * n_workers))
    os.environ["OMP_NUM_THREADS"] = str(per_worker_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(per_worker_threads)
    except Exception:
        pass

    cfg = MotionCorrConfig(**cfg_dict)
    cfg.device_id = 0  # logical 0 maps to physical chip_id via TT_VISIBLE_DEVICES
    cfg.eer_threads = max(2, min(cfg.eer_threads, per_worker_threads))
    od = Path(out_dir_str)
    gain_path = Path(gain_path_str) if gain_path_str is not None else None
    gain_cache: dict[tuple[bool, tuple[int, int] | None], np.ndarray | None] = {}
    prefer_bf16 = (
        cfg.backend == "blackhole"
        and cfg.patch_x == 1
        and cfg.patch_y == 1
        and max(1, int(cfg.bin_factor)) == 1
    )
    bf16_slots: list[list[np.ndarray | None]] = [[None], [None]]

    def _get_gain(is_eer: bool) -> np.ndarray | None:
        t_shape = (4096 * max(1, int(cfg.eer_sampling)), 4096 * max(1, int(cfg.eer_sampling))) if is_eer else None
        key = (is_eer, t_shape)
        if key not in gain_cache:
            gain_cache[key] = _prepare_gain_ref(gain_path, cfg, is_eer=is_eer, target_shape=t_shape)
        return gain_cache[key]

    def _load_one(mp_str: str, slot_idx: int) -> tuple[Path, tuple[np.ndarray, list[float] | None, float | None, bool], np.ndarray | None]:
        mp = Path(mp_str)
        is_eer = mp.suffix.lower() == ".eer"
        g_ref = _get_gain(is_eer)
        loaded = _load_movie_for_motioncorr(
            mp,
            cfg,
            gain_ref=g_ref if is_eer else None,
            prefer_bf16=prefer_bf16 and is_eer,
            bf16_buf_slot=bf16_slots[slot_idx] if (prefer_bf16 and is_eer) else None,
        )
        return mp, loaded, g_ref

    with MotionCor3Engine(cfg) as eng:
        with ThreadPoolExecutor(max_workers=1) as read_pool, ThreadPoolExecutor(max_workers=1) as write_pool:
            # Prefetch first task into ping-pong buffer 0
            first = task_queue.get()
            if first is None:
                return
            cur_idx, cur_mp = first
            cur_slot = 0
            cur_fut = read_pool.submit(_load_one, cur_mp, cur_slot)

            while True:
                mp, loaded, g_ref = cur_fut.result()
                nxt = task_queue.get()
                nxt_fut = None
                nxt_idx = -1
                nxt_slot = 1 - cur_slot
                if nxt is not None:
                    nxt_idx, nxt_mp = nxt
                    nxt_fut = read_pool.submit(_load_one, nxt_mp, nxt_slot)

                try:
                    meta = correct_movie(
                        mp,
                        od,
                        config=cfg,
                        gain_path=gain_path,
                        gain_ref=g_ref,
                        engine=eng,
                        preloaded=loaded,
                        write_executor=write_pool,
                    )
                    meta["physical_chip"] = chip_id
                    result_queue.put((cur_idx, meta))
                except Exception as exc:
                    result_queue.put((cur_idx, {"movie": cur_mp, "error": str(exc), "physical_chip": chip_id}))

                if nxt_fut is None:
                    break
                cur_idx, cur_mp, cur_slot, cur_fut = nxt_idx, nxt_mp, nxt_slot, nxt_fut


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
    chips: Sequence[int] | None = None,
    gain_path: str | Path | None = None,
    fmint_path: str | Path | None = None,
    eer_grouping: int | None = None,
    eer_sampling: int = 1,
    eer_threads: int = 4,
    rot_gain: int = 0,
    flip_gain: int = 0,
    invert_gain: bool | None = None,
    defect_file: str | Path | None = None,
    fm_ref: int | str = 0,
    align_precision: str = "fp32",
    fold_eer_remainder: bool = True,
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
        chip_list = [int(c) for c in chips] if chips else [int(device_id)]
        cfg = MotionCorrConfig(
            patch_x=patch_x,
            patch_y=patch_y,
            bfactor=bfactor,
            dose_per_frame=dose_per_frame,
            bin_factor=bin_factor,
            pixel_size_angstrom=pixel_size_angstrom,
            voltage_kv=voltage_kv,
            backend=backend,
            device_id=chip_list[0],
            fm_ref=fm_ref,
            fmint_path=str(fmint_path) if fmint_path is not None else None,
            eer_grouping=eer_grouping,
            eer_sampling=eer_sampling,
            eer_threads=eer_threads,
            fold_eer_remainder=fold_eer_remainder,
            rot_gain=rot_gain,
            flip_gain=flip_gain,
            invert_gain=invert_gain,
            defect_file=str(defect_file) if defect_file is not None else None,
            align_precision=align_precision,
        )
        result: dict[str, Any] = {
            "stage": "motioncorr",
            "backend": backend,
            "status": "dry-run" if dry_run else "ok",
            "input": str(input_star),
            "out": str(out_dir),
            "movies_found": len(movies),
            "chips": chip_list,
            "config": asdict(cfg),
        }
        if dry_run:
            return result
        if not movies:
            result["status"] = "error"
            result["error"] = f"No movies (.eer/.tif/.tiff/.mrc/.mrcs) found at {input_star}"
            return result

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        records: list[dict[str, Any]] = []

        if backend == "blackhole" and len(chip_list) > 1 and len(movies) > 1:
            n_workers = min(len(chip_list), len(movies))
            active_chips = chip_list[:n_workers]
            ctx = mp_mod.get_context("spawn")
            task_q = ctx.Queue()
            res_q = ctx.Queue()
            for idx, mp in enumerate(movies):
                task_q.put((idx, str(mp)))
            for _ in range(n_workers):
                task_q.put(None)

            cfg_dict = asdict(cfg)
            gain_str = str(gain_path) if gain_path is not None else None
            procs = [
                ctx.Process(
                    target=_multichip_motioncorr_worker,
                    args=(cid, task_q, res_q, cfg_dict, str(out_dir), gain_str, n_workers),
                )
                for cid in active_chips
            ]
            for p in procs:
                p.start()

            indexed: dict[int, dict[str, Any]] = {}
            while len(indexed) < len(movies):
                try:
                    idx, rec = res_q.get(timeout=5.0)
                    indexed[idx] = rec
                except queue.Empty:
                    if not any(p.is_alive() for p in procs):
                        for p in procs:
                            p.join(timeout=1.0)
                        result["status"] = "error"
                        result["error"] = (
                            f"Worker process exited prematurely after {len(indexed)}/{len(movies)} movies"
                        )
                        result["elapsed_s"] = time.perf_counter() - t0
                        return result
            for p in procs:
                p.join()
            records = [indexed[i] for i in range(len(movies))]
            errors = [r for r in records if "error" in r]
            if errors:
                result["status"] = "error"
                result["error"] = f"{len(errors)} movie(s) failed: {errors[0]['error']}"
                result["movies"] = records
                result["elapsed_s"] = time.perf_counter() - t0
                return result
        else:
            gain_cache: dict[bool, np.ndarray | None] = {}
            prefer_bf16 = (
                cfg.backend == "blackhole"
                and cfg.patch_x == 1
                and cfg.patch_y == 1
                and max(1, int(cfg.bin_factor)) == 1
            )
            bf16_slots: list[list[np.ndarray | None]] = [[None], [None]]

            def _load_single(mp: Path, slot_idx: int) -> tuple[Path, tuple[np.ndarray, list[float] | None, float | None, bool], np.ndarray | None]:
                is_eer = mp.suffix.lower() == ".eer"
                if is_eer not in gain_cache:
                    t_shape = (4096 * max(1, int(cfg.eer_sampling)), 4096 * max(1, int(cfg.eer_sampling))) if is_eer else None
                    gain_cache[is_eer] = _prepare_gain_ref(gain_path, cfg, is_eer=is_eer, target_shape=t_shape)
                g_ref = gain_cache[is_eer]
                loaded = _load_movie_for_motioncorr(
                    mp,
                    cfg,
                    gain_ref=g_ref if is_eer else None,
                    prefer_bf16=prefer_bf16 and is_eer,
                    bf16_buf_slot=bf16_slots[slot_idx] if (prefer_bf16 and is_eer) else None,
                )
                return mp, loaded, g_ref

            with MotionCor3Engine(cfg) as eng:
                with ThreadPoolExecutor(max_workers=1) as read_pool, ThreadPoolExecutor(max_workers=1) as write_pool:
                    cur_fut = read_pool.submit(_load_single, movies[0], 0)
                    for i in range(len(movies)):
                        mp, loaded, g_ref = cur_fut.result()
                        nxt_fut = read_pool.submit(_load_single, movies[i + 1], (i + 1) & 1) if (i + 1) < len(movies) else None
                        records.append(
                            correct_movie(
                                mp,
                                out_dir,
                                config=cfg,
                                gain_path=gain_path,
                                gain_ref=g_ref,
                                engine=eng,
                                preloaded=loaded,
                                write_executor=write_pool,
                            )
                        )
                        if nxt_fut is not None:
                            cur_fut = nxt_fut

        elapsed_s = time.perf_counter() - t0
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
        result["elapsed_s"] = elapsed_s
        result["throughput_movies_per_hr"] = (len(records) / elapsed_s) * 3600.0 if elapsed_s > 0.0 else 0.0
        aiclks = [r["aiclk_mhz"] for r in records if r.get("aiclk_mhz") is not None]
        if aiclks:
            result["aiclk_mhz"] = float(np.median(aiclks))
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
