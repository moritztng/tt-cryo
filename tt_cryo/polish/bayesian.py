"""Blackhole-accelerated Bayesian Polishing (RELION-5 relion_motion_refine compatible).

Method: Zivanov, Nakane & Scheres, IUCrJ 2019, doi:10.1107/S205225251801463X, in RELION.

Implements:
1. Batched per-particle, per-frame 2D Fourier cross-correlation on Tenstorrent Blackhole
   at standard cryo-EM box sizes (128, 192, 256, 360).
2. Gaussian-process spatial-temporal regularized trajectory estimation matching RELION's
   velocity (s_vel), spatial divergence (s_div), and acceleration (s_acc) prior.
3. Empirical hyperparameter optimization (--train) and dose-weighted Fourier re-extraction
   (--polish) writing shiny.star, polished .mrcs stacks, tracks.star, and bfactors.star.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import Bounds, minimize

from ..io.mrc import read_mrc, write_mrc
from ..io.star import StarBlock, read_star, write_star
from ._common import open_device_2cq as open_device
from contextlib import nullcontext

from ._common import (
    BlackholeFourierEngine,
    eval_ctf_2d,
    grant_grigorieff_dose_weights,
    padded_fft_box,
    particle_origin_px,
    particle_reference_slice,
    reference_volume_fft,
    resolve_star_path,
    quadratic_subpixel_peak_batch,
    rfft2_freq_grid,
)
from ._fast_host import gp_bilinear_and_temporal_fast, gp_vel_grad_fast, normalize_and_peak_patches_fast


def _single_thread_blas():
    """Avoid OpenBLAS multi-thread futex contention on small (<=512) matrices."""
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=1)
    except Exception:
        return nullcontext()


@dataclass(frozen=True)
class PolishConfig:
    """Configuration for Bayesian polishing (--train and --polish)."""

    s_vel: float = 0.2
    s_div: float = 5000.0
    s_acc: float = 2.0
    dose_per_frame: float = 1.0
    pixel_size_a: float = 1.0
    bfactor_xcorr: float = 0.0
    highpass_px: float = 2.0
    patch_size: int = 64
    max_shift_px: float = 20.0
    max_lbfgs_iter: int = 35
    backend: str = "tt"
    chip: int = 0
    precision: str = "fast"


@dataclass
class TrainResult:
    """Result of Bayesian polishing hyperparameter training (--train)."""

    s_vel: float
    s_div: float
    s_acc: float
    objective_score: float
    n_particles: int
    n_frames: int
    backend: str
    elapsed_s: float
    aiclk_mhz: int | None = None
    params_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolishResult:
    """Result and QC metrics of Bayesian polishing (--polish)."""

    trajectories_px: np.ndarray
    polished_particles: np.ndarray
    bfactors: np.ndarray
    mean_trajectory_rms_px: float
    max_shift_px: float
    bfactor_mean: float
    bfactor_range: tuple[float, float]
    n_particles: int
    n_frames: int
    box_size: int
    backend: str
    elapsed_s: float
    xcorr_s: float
    gp_s: float
    reextract_s: float
    particles_per_s: float
    frames_per_s: float
    aiclk_mhz: int | None = None
    aiclk_min_mhz: int | None = None
    shiny_star: str | None = None
    tracks_star: str | None = None
    bfactors_star: str | None = None
    mrcs_path: str | None = None

    def to_qc_dict(self) -> dict[str, Any]:
        return {
            "n_particles": self.n_particles,
            "n_frames": self.n_frames,
            "box_size": self.box_size,
            "backend": self.backend,
            "mean_trajectory_rms_px": round(self.mean_trajectory_rms_px, 4),
            "max_shift_px": round(self.max_shift_px, 4),
            "bfactor_summary": {
                "mean": round(self.bfactor_mean, 2),
                "min": round(self.bfactor_range[0], 2),
                "max": round(self.bfactor_range[1], 2),
            },
            "elapsed_s": round(self.elapsed_s, 4),
            "xcorr_s": round(self.xcorr_s, 4),
            "gp_s": round(self.gp_s, 4),
            "reextract_s": round(self.reextract_s, 4),
            "particles_per_s": round(self.particles_per_s, 2),
            "frames_per_s": round(self.frames_per_s, 2),
            "aiclk_mhz": self.aiclk_mhz,
            "aiclk_min_mhz": self.aiclk_min_mhz,
            "shiny_star": self.shiny_star,
            "tracks_star": self.tracks_star,
            "bfactors_star": self.bfactors_star,
            "mrcs_path": self.mrcs_path,
        }


def _build_temporal_operators(n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Build velocity (D1^T D1) and acceleration (D2^T D2) Gram matrices of shape ``(F, F)``."""
    d1 = np.zeros((max(0, n_frames - 1), n_frames), dtype=np.float64)
    for t in range(n_frames - 1):
        d1[t, t] = -1.0
        d1[t, t + 1] = 1.0
    d2 = np.zeros((max(0, n_frames - 2), n_frames), dtype=np.float64)
    for t in range(n_frames - 2):
        d2[t, t] = 1.0
        d2[t, t + 1] = -2.0
        d2[t, t + 2] = 1.0
    return d1.T @ d1, d2.T @ d2


def _spatial_precision_eig(coords_angst: np.ndarray, s_div: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(k_inv, eigvals_k_inv, eigvecs)`` in one symmetric eigendecomposition."""
    coords = np.asarray(coords_angst, dtype=np.float64)
    p = coords.shape[0]
    if p == 1:
        one = np.ones((1, 1), dtype=np.float64)
        return one, np.ones(1, dtype=np.float64), one
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    s_div_safe = max(float(s_div), 1.0)
    k_mat = np.exp(-dist / s_div_safe) + 1e-4 * np.eye(p, dtype=np.float64)
    with _single_thread_blas():
        ev_k, eigvecs = np.linalg.eigh(k_mat)
        eigvals_inv = 1.0 / np.maximum(ev_k, 1e-12)
        k_inv = np.ascontiguousarray((eigvecs * eigvals_inv[None, :]) @ eigvecs.T)
    return k_inv, eigvals_inv, eigvecs


def _spatial_precision_matrix(coords_angst: np.ndarray, s_div: float) -> np.ndarray:
    """Compute spatial inverse covariance ``K^{-1}`` for ``K_pq = exp(-d_pq / s_div)``."""
    k_inv, _, _ = _spatial_precision_eig(coords_angst, s_div)
    return k_inv


def _normalize_cc_patches(patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize CC patches by peripheral noise std so data likelihood has unit noise variance."""
    p = np.asarray(patches, dtype=np.float32)
    n_part, n_frames, h, w = p.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    bg_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) > 64
    p_flat = p.reshape(n_part * n_frames, h * w)
    if np.any(bg_mask):
        mask_f = bg_mask.ravel().astype(np.float32)
        inv_n = np.float32(1.0 / float(np.sum(mask_f)))
        mean_bg = (p_flat @ mask_f) * inv_n
        mean_sq = (np.square(p_flat) @ mask_f) * inv_n
        var_bg = np.maximum(mean_sq - mean_bg * mean_bg, 0.0)
        noise_std = np.sqrt(var_bg).reshape(n_part, n_frames)
    else:
        noise_std = np.std(p_flat, axis=-1).reshape(n_part, n_frames)
    pos = noise_std[noise_std > 0]
    median_std = float(np.median(pos)) if pos.size else 1.0
    scale = np.maximum(noise_std, np.float32(0.1 * median_std)).astype(np.float32, copy=False)
    normed = p / scale[:, :, None, None]
    return normed, scale.astype(np.float64)


def _gp_smooth_initial(
    raw_xy: np.ndarray,
    k_inv: np.ndarray,
    g_vel: np.ndarray,
    g_acc: np.ndarray,
    lam_vel: float,
    lam_acc: float,
    data_weight: np.ndarray,
    *,
    k_inv_eig: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Closed-form GP-regularized linear smoother for initial trajectories ``(P, F, 2)``."""
    n_part, n_frames, _ = raw_xy.shape
    w_mean = float(np.clip(np.median(data_weight), 1e-2, 1e4))
    eye_f = np.eye(n_frames, dtype=np.float64)
    with _single_thread_blas():
        eigvals, eigvecs = k_inv_eig if k_inv_eig is not None else np.linalg.eigh(k_inv)
        e_pos = np.maximum(eigvals, 0.0)
        base = w_mean * eye_f + lam_acc * g_acc
        mats = base[None, :, :] + (lam_vel * e_pos)[:, None, None] * g_vel[None, :, :]  # (P, F, F)
        raw_2d = raw_xy.reshape(n_part, n_frames * 2)
        rhs = (eigvecs.T @ raw_2d).reshape(n_part, n_frames, 2) * w_mean
        sol = np.linalg.solve(mats, rhs)
        return (eigvecs @ sol.reshape(n_part, n_frames * 2)).reshape(n_part, n_frames, 2)


def estimate_trajectories_gp(
    cc_patches: np.ndarray,
    coords_angst: np.ndarray,
    *,
    s_vel: float = 0.2,
    s_div: float = 5000.0,
    s_acc: float = 2.0,
    dose_per_frame: float = 1.0,
    pixel_size_a: float = 1.0,
    max_shift_px: float = 20.0,
    max_lbfgs_iter: int = 35,
    precomputed_spatial: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Estimate smooth per-particle, per-frame trajectories ``(P, F, 2)`` in pixels.

    Combines RELION's spatial-temporal Gaussian-process prior (velocity sigma ``s_vel``,
    divergence length scale ``s_div``, acceleration sigma ``s_acc``) with direct L-BFGS-B
    optimization over the interpolated 2D cross-correlation surfaces.
    """
    patches = np.ascontiguousarray(cc_patches, dtype=np.float32)
    n_part, n_frames, h, w = patches.shape
    cy, cx = h // 2, w // 2

    fast_res = normalize_and_peak_patches_fast(patches)
    if fast_res is not None:
        normed, dx_raw, dy_raw, peak_snr = fast_res
    else:
        normed, _ = _normalize_cc_patches(patches)
        dx_raw, dy_raw, peak_snr = quadratic_subpixel_peak_batch(normed.reshape(n_part * n_frames, h, w))
    raw_xy = np.stack([dx_raw, dy_raw], axis=-1).reshape(n_part, n_frames, 2)
    peak_snr = peak_snr.reshape(n_part, n_frames)

    if n_frames <= 1:
        return np.clip(raw_xy, -max_shift_px, max_shift_px)

    sig_vel_px = max(1e-3, float(s_vel) * float(dose_per_frame) / float(pixel_size_a))
    sig_acc_px = max(1e-3, float(s_acc) * float(dose_per_frame) / float(pixel_size_a))
    lam_vel = 1.0 / (sig_vel_px * sig_vel_px)
    lam_acc = 1.0 / (sig_acc_px * sig_acc_px)

    k_inv, eigvals_inv, eigvecs = precomputed_spatial if precomputed_spatial is not None else _spatial_precision_eig(coords_angst, s_div)
    g_vel, g_acc = _build_temporal_operators(n_frames)

    snr_scale = float(np.clip(np.median(peak_snr), 1.0, 100.0))
    clipped_raw = np.clip(raw_xy, -max_shift_px, max_shift_px)
    init_xy = _gp_smooth_initial(
        clipped_raw,
        k_inv,
        g_vel,
        g_acc,
        lam_vel,
        lam_acc,
        np.full((n_part, n_frames), snr_scale, dtype=np.float64),
        k_inv_eig=(eigvals_inv, eigvecs),
    )

    med_frame_xy = np.median(clipped_raw, axis=0, keepdims=True)
    med_init = np.broadcast_to(med_frame_xy, (n_part, n_frames, 2)).copy()

    lim = min(float(max_shift_px), float(min(cx, cy) - 2))
    normed_c = np.ascontiguousarray(normed, dtype=np.float32)
    grad_buf = np.empty((n_part, n_frames, 2), dtype=np.float64)
    mg_vel_x = np.empty((n_part, n_frames), dtype=np.float64)
    mg_vel_y = np.empty((n_part, n_frames), dtype=np.float64)

    use_fast_obj = (
        gp_bilinear_and_temporal_fast(
            normed_c, np.ascontiguousarray(init_xy, dtype=np.float64), lam_acc, grad_buf, mg_vel_x, mg_vel_y
        )
        is not None
    )

    if not use_fast_obj:
        flat_1d = normed_c.ravel()
        hw = h * w
        pf_offset = np.arange(n_part * n_frames, dtype=np.intp) * hw

    def _objective_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        xy = np.ascontiguousarray(vec, dtype=np.float64).reshape(n_part, n_frames, 2)
        if use_fast_obj:
            out = gp_bilinear_and_temporal_fast(normed_c, xy, lam_acc, grad_buf, mg_vel_x, mg_vel_y)
            assert out is not None
            data_loss, acc_loss = out
            vel_loss = gp_vel_grad_fast(k_inv, mg_vel_x, mg_vel_y, xy, lam_vel, grad_buf)
            if vel_loss is None:
                k_mv_x = k_inv @ mg_vel_x
                k_mv_y = k_inv @ mg_vel_y
                vel_loss = 0.5 * lam_vel * (
                    float(np.sum(xy[:, :, 0] * k_mv_x)) + float(np.sum(xy[:, :, 1] * k_mv_y))
                )
                grad_buf[:, :, 0] += lam_vel * k_mv_x
                grad_buf[:, :, 1] += lam_vel * k_mv_y
            return data_loss + vel_loss + acc_loss, grad_buf.ravel().copy()

        xf = np.clip(xy[:, :, 0].ravel() + cx, 1.0, float(w - 2) - 1e-6)
        yf = np.clip(xy[:, :, 1].ravel() + cy, 1.0, float(h - 2) - 1e-6)
        x0 = np.clip(np.floor(xf).astype(np.intp), 1, w - 3)
        y0 = np.clip(np.floor(yf).astype(np.intp), 1, h - 3)
        wx = xf - x0
        wy = yf - y0
        base = pf_offset + y0 * w + x0
        v00 = flat_1d[base].astype(np.float64)
        v01 = flat_1d[base + 1].astype(np.float64)
        v10 = flat_1d[base + w].astype(np.float64)
        v11 = flat_1d[base + w + 1].astype(np.float64)

        omx = 1.0 - wx
        omy = 1.0 - wy
        vals = omy * (omx * v00 + wx * v01) + wy * (omx * v10 + wx * v11)

        gx00 = 0.5 * (v01 - flat_1d[base - 1].astype(np.float64))
        gx01 = 0.5 * (flat_1d[base + 2].astype(np.float64) - v00)
        gx10 = 0.5 * (v11 - flat_1d[base + w - 1].astype(np.float64))
        gx11 = 0.5 * (flat_1d[base + w + 2].astype(np.float64) - v10)
        dv_dx = omy * (omx * gx00 + wx * gx01) + wy * (omx * gx10 + wx * gx11)

        gy00 = 0.5 * (v10 - flat_1d[base - w].astype(np.float64))
        gy01 = 0.5 * (v11 - flat_1d[base - w + 1].astype(np.float64))
        gy10 = 0.5 * (flat_1d[base + 2 * w].astype(np.float64) - v00)
        gy11 = 0.5 * (flat_1d[base + 2 * w + 1].astype(np.float64) - v01)
        dv_dy = omy * (omx * gy00 + wx * gy01) + wy * (omx * gy10 + wx * gy11)

        data_loss = -float(np.sum(vals))
        grad_buf[:, :, 0] = -dv_dx.reshape(n_part, n_frames)
        grad_buf[:, :, 1] = -dv_dy.reshape(n_part, n_frames)

        prior_loss = 0.0
        for axis in range(2):
            m = xy[:, :, axis]
            mg_vel = m @ g_vel
            k_mg_vel = k_inv @ mg_vel
            mg_acc = m @ g_acc
            prior_loss += 0.5 * lam_vel * float(np.sum(m * k_mg_vel))
            prior_loss += 0.5 * lam_acc * float(np.sum(m * mg_acc))
            grad_buf[:, :, axis] += lam_vel * k_mg_vel + lam_acc * mg_acc

        return data_loss + prior_loss, grad_buf.ravel().copy()

    with _single_thread_blas():
        loss_a, _ = _objective_and_grad(init_xy.ravel())
        loss_b, _ = _objective_and_grad(med_init.ravel())
        x0 = init_xy.ravel() if loss_a <= loss_b else med_init.ravel()

        res = minimize(
            _objective_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=Bounds(-lim, lim),
            options={"maxiter": int(max_lbfgs_iter), "ftol": 1e-9, "gtol": 1e-6},
        )
    return res.x.reshape(n_part, n_frames, 2)


def _separable_phase_shift_sum_and_bfactors(
    frames_fft: np.ndarray,
    ref_fft: np.ndarray,
    trajectories_px: np.ndarray,
    dose_weights: np.ndarray,
    k2: np.ndarray,
    *,
    dose_per_frame: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused separable Fourier phase-shift, dose-weighted sum, and per-frame B-factor estimate.

    Exploits ``exp(2pi i (kx*dx + ky*dy)) = exp(2pi i ky*dy) * exp(2pi i kx*dx)`` to avoid
    evaluating 2D complex exponentials, cutting re-extraction host cost by >10x.
    """
    n_part, n_frames, h, w_h = frames_fft.shape
    w = (w_h - 1) * 2
    use_f32 = frames_fft.dtype == np.complex64
    cdtype = np.complex64 if use_f32 else np.complex128
    rdtype = np.float32 if use_f32 else np.float64

    ky_1d = (2.0 * math.pi * np.fft.fftfreq(h)).astype(rdtype)
    kx_1d = (2.0 * math.pi * np.fft.rfftfreq(w)).astype(rdtype)

    # Precompute radial shell masks for empirical B-factor fit
    k_max = float(np.sqrt(np.max(k2)))
    n_shells = min(12, max(4, h // 16))
    edges = np.linspace(0.05 * k_max, 0.85 * k_max, n_shells + 1)
    k_mag = np.sqrt(k2)
    shell_k2 = 0.5 * (edges[:-1] ** 2 + edges[1:] ** 2)
    shell_masks = [(k_mag >= edges[s]) & (k_mag < edges[s + 1]) for s in range(n_shells)]

    ref_conj = np.conj(ref_fft).astype(cdtype, copy=False)
    ref_pow = np.sum(ref_fft.real.astype(np.float64) ** 2 + ref_fft.imag.astype(np.float64) ** 2, axis=0)

    sum_fft = np.zeros((n_part, h, w_h), dtype=cdtype)
    shell_corr = np.zeros((n_frames, n_shells), dtype=np.float64)

    dw = dose_weights.astype(rdtype, copy=False)
    for f in range(n_frames):
        dx = trajectories_px[:, f, 0].astype(rdtype)[:, None]
        dy = trajectories_px[:, f, 1].astype(rdtype)[:, None]
        px = np.exp(1j * (dx * kx_1d[None, :])).astype(cdtype)  # (P, W_h)
        py = np.exp(1j * (dy * ky_1d[None, :])).astype(cdtype)  # (P, H)
        aligned = frames_fft[:, f] * py[:, :, None] * px[:, None, :]
        sum_fft += aligned * dw[f][None, :, :]

        # Empirical per-frame correlation for B-factor curve
        num = np.sum((aligned * ref_conj).real, axis=0, dtype=np.float64)
        al_pow = np.sum(aligned.real.astype(np.float64) ** 2 + aligned.imag.astype(np.float64) ** 2, axis=0)
        cc2d = num / np.sqrt(np.maximum(al_pow * ref_pow, 1e-24))
        for s, sm in enumerate(shell_masks):
            if np.any(sm):
                shell_corr[f, s] = float(np.mean(cc2d[sm]))

    bfactors = np.zeros(n_frames, dtype=np.float64)
    base_corr = np.maximum(shell_corr[0], 1e-4)
    for f in range(n_frames):
        valid = (shell_corr[f] > 1e-3) & (base_corr > 1e-3)
        if np.count_nonzero(valid) >= 3:
            y = np.log(shell_corr[f, valid] / base_corr[valid])
            x = -0.25 * shell_k2[valid]
            a_mat = np.vstack([x, np.ones_like(x)]).T
            sol, _, _, _ = np.linalg.lstsq(a_mat, y, rcond=None)
            bfactors[f] = float(np.clip(sol[0], -200.0, 0.0))
        else:
            bfactors[f] = -4.0 * float(f) * float(dose_per_frame)

    return sum_fft, bfactors


def reextract_polished_particles(
    frames: np.ndarray,
    trajectories_px: np.ndarray,
    dose_weights: np.ndarray,
    *,
    engine: BlackholeFourierEngine | None = None,
    frames_fft: np.ndarray | None = None,
) -> np.ndarray:
    """Shift each frame by its refined trajectory and compute dose-weighted Fourier sum."""
    n_part, n_frames, h, w = frames.shape
    w_h = w // 2 + 1

    if frames_fft is None:
        arr = np.asarray(frames, dtype=np.float64 if (engine is None or engine.device is None) else np.float32)
        if engine is not None and engine.device is not None and h == w and padded_fft_box(h) == h:
            frames_fft = engine.batched_rfft2(arr.reshape(n_part * n_frames, h, w)).reshape(n_part, n_frames, h, w_h)
        else:
            frames_fft = np.fft.rfft2(arr, axes=(-2, -1))

    use_f32 = frames_fft.dtype == np.complex64
    cdtype = np.complex64 if use_f32 else np.complex128
    rdtype = np.float32 if use_f32 else np.float64
    ky_1d = (2.0 * math.pi * np.fft.fftfreq(h)).astype(rdtype)
    kx_1d = (2.0 * math.pi * np.fft.rfftfreq(w)).astype(rdtype)
    dw = dose_weights.astype(rdtype, copy=False)

    sum_fft = np.zeros((n_part, h, w_h), dtype=cdtype)
    for f in range(n_frames):
        dx = trajectories_px[:, f, 0].astype(rdtype)[:, None]
        dy = trajectories_px[:, f, 1].astype(rdtype)[:, None]
        px = np.exp(1j * (dx * kx_1d[None, :])).astype(cdtype)
        py = np.exp(1j * (dy * ky_1d[None, :])).astype(cdtype)
        sum_fft += frames_fft[:, f] * py[:, :, None] * px[:, None, :] * dw[f][None, :, :]

    polished = np.fft.irfft2(sum_fft, s=(h, w), axes=(-2, -1))
    if engine is not None and engine.device is not None:
        return polished.astype(np.float32, copy=False)
    return polished


def _trajectories_per_micrograph(
    cc_patches: np.ndarray,
    coords_angst: np.ndarray,
    micrographs: list[str] | None,
    *,
    precomputed_spatial: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Run :func:`estimate_trajectories_gp` once per micrograph: particles only share motion within one."""
    names = np.asarray(micrographs if micrographs is not None else [""] * len(coords_angst))
    if len(np.unique(names)) == 1:
        return estimate_trajectories_gp(cc_patches, coords_angst, precomputed_spatial=precomputed_spatial, **kwargs)
    out = np.empty((*cc_patches.shape[:2], 2), dtype=np.float64)
    for name in np.unique(names):
        idx = np.flatnonzero(names == name)
        out[idx] = estimate_trajectories_gp(cc_patches[idx], coords_angst[idx], **kwargs)
    return out


def polish_particles_from_arrays(
    frames: np.ndarray,
    refs: np.ndarray,
    coords_angst: np.ndarray,
    *,
    config: PolishConfig | None = None,
    device: Any = None,
    micrographs: list[str] | None = None,
) -> PolishResult:
    """Run Blackhole or CPU Bayesian Polishing directly on in-memory arrays.

    ``micrographs`` names each particle's micrograph; without it all particles are taken to share one.
    """
    cfg = config or PolishConfig()
    t_total0 = time.perf_counter()
    n_part, n_frames, h, w = frames.shape
    if h != w:
        raise ValueError(f"Particle boxes must be square, got {(h, w)}")

    owns_device = False
    dev = device
    if cfg.backend == "tt" and dev is None:
        dev = open_device(cfg.chip)
        owns_device = True

    try:
        engine = BlackholeFourierEngine(
            device=dev if cfg.backend == "tt" else None,
            precision=cfg.precision,
            chip=cfg.chip,
        )

        # Overlap pure-host GP spatial eigendecomp + dose weights with Blackhole xcorr
        precomp_box: list[Any] = [None, None, None]
        precomp_thread = None
        if engine.device is not None and n_frames > 1:
            import threading

            def _precomp_host() -> None:
                precomp_box[0] = _spatial_precision_eig(coords_angst, cfg.s_div)
                _, _, k2_loc = rfft2_freq_grid(h, cfg.pixel_size_a)
                precomp_box[1] = k2_loc
                precomp_box[2] = grant_grigorieff_dose_weights(n_frames, cfg.dose_per_frame, k2_loc)

            precomp_thread = threading.Thread(target=_precomp_host, daemon=True)
            precomp_thread.start()

        # 1. Batched per-particle, per-frame 2D Fourier cross-correlation on Blackhole
        t_xc0 = time.perf_counter()
        resident_chunks: list[tuple[Any, ...]] = []
        ref_rfft_cached: np.ndarray | None = None
        if engine.device is not None:
            cc_patches, resident_chunks, ref_rfft_cached = engine.polish_xcorr_resident_tt(
                frames,
                refs,
                bfactor=cfg.bfactor_xcorr,
                highpass_px=cfg.highpass_px,
                patch_size=cfg.patch_size,
                keep_resident=True,
            )
        else:
            ref_specs = engine.prepare_ref_specs_for_xcorr(
                refs,
                bfactor=cfg.bfactor_xcorr,
                highpass_px=cfg.highpass_px,
            )
            ref_rep = np.repeat(ref_specs, n_frames, axis=0)
            flat_frames = np.ascontiguousarray(frames.reshape(n_part * n_frames, h, w))
            flat_patches = engine.batched_xcorr_patches(flat_frames, ref_rep, patch_size=cfg.patch_size)
            cc_patches = flat_patches.reshape(n_part, n_frames, cfg.patch_size, cfg.patch_size)
        xcorr_s = time.perf_counter() - t_xc0

        try:
            # 2. Spatial-temporal Gaussian-process trajectory estimation
            t_gp0 = time.perf_counter()
            if precomp_thread is not None:
                precomp_thread.join()
            trajectories = _trajectories_per_micrograph(
                cc_patches,
                coords_angst,
                micrographs,
                s_vel=cfg.s_vel,
                s_div=cfg.s_div,
                s_acc=cfg.s_acc,
                dose_per_frame=cfg.dose_per_frame,
                pixel_size_a=cfg.pixel_size_a,
                max_shift_px=cfg.max_shift_px,
                max_lbfgs_iter=cfg.max_lbfgs_iter,
                precomputed_spatial=precomp_box[0],
            )
            gp_s = time.perf_counter() - t_gp0

            # 3. Single-pass on-device separable phase-shift + dose-weighted re-extraction & B-factors
            t_re0 = time.perf_counter()
            if precomp_box[1] is not None and precomp_box[2] is not None:
                k2 = precomp_box[1]
                dose_weights = precomp_box[2]
            else:
                _, _, k2 = rfft2_freq_grid(h, cfg.pixel_size_a)
                dose_weights = grant_grigorieff_dose_weights(n_frames, cfg.dose_per_frame, k2)
            if engine.device is not None and resident_chunks and ref_rfft_cached is not None:
                chunks_to_consume = resident_chunks
                resident_chunks = []
                polished, bfactors = engine.polish_reextract_resident_tt(
                    chunks_to_consume,
                    ref_rfft_cached,
                    trajectories,
                    dose_weights,
                    k2,
                    dose_per_frame=cfg.dose_per_frame,
                )
            else:
                if engine.device is not None and padded_fft_box(h) == h:
                    flat_frames = np.ascontiguousarray(frames.reshape(n_part * n_frames, h, w))
                    frames_fft = engine.batched_rfft2(flat_frames).reshape(n_part, n_frames, h, h // 2 + 1)
                    ref_fft = engine.batched_rfft2(np.ascontiguousarray(refs, dtype=np.float32))
                else:
                    frames_fft = np.fft.rfft2(frames.astype(np.float64), axes=(-2, -1))
                    ref_fft = np.fft.rfft2(refs.astype(np.float64), axes=(-2, -1))

                sum_fft, bfactors = _separable_phase_shift_sum_and_bfactors(
                    frames_fft,
                    ref_fft,
                    trajectories,
                    dose_weights,
                    k2,
                    dose_per_frame=cfg.dose_per_frame,
                )
                polished = np.fft.irfft2(sum_fft, s=(h, w), axes=(-2, -1))
                if engine.device is not None:
                    polished = polished.astype(np.float32, copy=False)
            reextract_s = time.perf_counter() - t_re0
        finally:
            if resident_chunks:
                import ttnn

                for item in resident_chunks:
                    for t_dev in item[2:]:
                        if t_dev is not None:
                            ttnn.deallocate(t_dev)

        elapsed_s = time.perf_counter() - t_total0
        traj_norms = np.sqrt(np.sum(trajectories * trajectories, axis=-1))
        mean_rms = float(np.sqrt(np.mean(traj_norms * traj_norms)))
        max_shift = float(np.max(traj_norms)) if traj_norms.size else 0.0
        clks = engine.aiclk_samples_mhz
        clk_med = int(np.median(clks)) if clks else None
        clk_min = int(min(clks)) if clks else None

        return PolishResult(
            trajectories_px=trajectories,
            polished_particles=polished,
            bfactors=bfactors,
            mean_trajectory_rms_px=mean_rms,
            max_shift_px=max_shift,
            bfactor_mean=float(np.mean(bfactors)),
            bfactor_range=(float(np.min(bfactors)), float(np.max(bfactors))),
            n_particles=n_part,
            n_frames=n_frames,
            box_size=h,
            backend=cfg.backend,
            elapsed_s=elapsed_s,
            xcorr_s=xcorr_s,
            gp_s=gp_s,
            reextract_s=reextract_s,
            particles_per_s=n_part / max(elapsed_s, 1e-9),
            frames_per_s=(n_part * n_frames) / max(elapsed_s, 1e-9),
            aiclk_mhz=clk_med,
            aiclk_min_mhz=clk_min,
        )
    finally:
        if owns_device and dev is not None:
            import ttnn

            ttnn.close_device(dev)


def train_polish_params(
    frames: np.ndarray,
    refs: np.ndarray,
    coords_angst: np.ndarray,
    *,
    config: PolishConfig | None = None,
    out_dir: str | Path | None = None,
    device: Any = None,
    max_evals: int = 18,
    micrographs: list[str] | None = None,
) -> TrainResult:
    """Empirically optimize ``(s_vel, s_div, s_acc)`` on a subset of particles (--train)."""
    cfg = config or PolishConfig()
    t0 = time.perf_counter()
    n_part, n_frames, h, w = frames.shape

    owns_device = False
    dev = device
    if cfg.backend == "tt" and dev is None:
        dev = open_device(cfg.chip)
        owns_device = True

    try:
        engine = BlackholeFourierEngine(
            device=dev if cfg.backend == "tt" else None,
            precision=cfg.precision,
            chip=cfg.chip,
        )
        ref_specs = engine.prepare_ref_specs_for_xcorr(
            refs,
            bfactor=cfg.bfactor_xcorr,
            highpass_px=cfg.highpass_px,
        )
        ref_rep = np.repeat(ref_specs, n_frames, axis=0)
        flat_frames = np.ascontiguousarray(frames.reshape(n_part * n_frames, h, w))
        flat_patches = engine.batched_xcorr_patches(flat_frames, ref_rep, patch_size=cfg.patch_size)
        cc_patches = flat_patches.reshape(n_part, n_frames, cfg.patch_size, cfg.patch_size)

        _, _, k2 = rfft2_freq_grid(h, cfg.pixel_size_a)
        dose_weights = grant_grigorieff_dose_weights(n_frames, cfg.dose_per_frame, k2)
        frames_fft = np.fft.rfft2(frames.astype(np.float64), axes=(-2, -1))
        ref_fft = np.fft.rfft2(refs.astype(np.float64), axes=(-2, -1))
        ky_1d = 2.0 * math.pi * np.fft.fftfreq(h)
        kx_1d = 2.0 * math.pi * np.fft.rfftfreq(w)

        def _score_params(log_params: np.ndarray) -> float:
            sv = float(np.clip(math.exp(log_params[0]), 0.02, 5.0))
            sd = float(np.clip(math.exp(log_params[1]), 200.0, 50000.0))
            sa = float(np.clip(math.exp(log_params[2]), 0.1, 20.0))
            traj = _trajectories_per_micrograph(
                cc_patches,
                coords_angst,
                micrographs,
                s_vel=sv,
                s_div=sd,
                s_acc=sa,
                dose_per_frame=cfg.dose_per_frame,
                pixel_size_a=cfg.pixel_size_a,
                max_shift_px=cfg.max_shift_px,
                max_lbfgs_iter=15,
            )
            sum_fft = np.zeros_like(ref_fft)
            for f in range(n_frames):
                dx = traj[:, f, 0][:, None]
                dy = traj[:, f, 1][:, None]
                px = np.exp(1j * (dx * kx_1d[None, :]))
                py = np.exp(1j * (dy * ky_1d[None, :]))
                sum_fft += frames_fft[:, f] * py[:, :, None] * px[:, None, :] * dose_weights[f][None, :, :]
            num = float(np.sum(np.real(sum_fft * np.conj(ref_fft))))
            den = math.sqrt(max(float(np.sum(np.abs(sum_fft) ** 2) * np.sum(np.abs(ref_fft) ** 2)), 1e-24))
            return -(num / den)

        x0 = np.array([math.log(cfg.s_vel), math.log(cfg.s_div), math.log(cfg.s_acc)], dtype=np.float64)
        res = minimize(_score_params, x0, method="Nelder-Mead", options={"maxfev": int(max_evals)})
        opt_sv = float(np.clip(math.exp(res.x[0]), 0.02, 5.0))
        opt_sd = float(np.clip(math.exp(res.x[1]), 200.0, 50000.0))
        opt_sa = float(np.clip(math.exp(res.x[2]), 0.1, 20.0))

        params_file: str | None = None
        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            pf = out_path / "opt_params_all_groups.txt"
            pf.write_text(f"{opt_sv:.4f} {opt_sd:.2f} {opt_sa:.4f}\n", encoding="utf-8")
            params_file = str(pf)

        clks = engine.aiclk_samples_mhz
        return TrainResult(
            s_vel=opt_sv,
            s_div=opt_sd,
            s_acc=opt_sa,
            objective_score=float(-res.fun),
            n_particles=n_part,
            n_frames=n_frames,
            backend=cfg.backend,
            elapsed_s=time.perf_counter() - t0,
            aiclk_mhz=int(np.median(clks)) if clks else None,
            params_file=params_file,
        )
    finally:
        if owns_device and dev is not None:
            import ttnn

            ttnn.close_device(dev)


def _extract_particle_movie_frames(
    particles_rows: list[dict[str, Any]],
    movies_dir: Path,
    box: int,
    pixel_size_a: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load extracted movie frames ``(P, F, box, box)`` and coordinates ``(P, 2)`` from disk."""
    movie_cache: dict[str, np.ndarray] = {}
    frames_list: list[np.ndarray] = []
    coords = np.zeros((len(particles_rows), 2), dtype=np.float64)
    half = box // 2

    for idx, row in enumerate(particles_rows):
        mic_name = str(row.get("_rlnMicrographName", ""))
        cx = float(row.get("_rlnCoordinateX", half))
        cy = float(row.get("_rlnCoordinateY", half))
        coords[idx] = (cx, cy)

        cand = resolve_star_path(mic_name, movies_dir)
        if not cand.is_file():
            cand = movies_dir / Path(mic_name).name
        key = str(cand)
        if key not in movie_cache:
            arr, _ = read_mrc(cand)
            if arr.ndim == 2:
                raise ValueError(
                    f"{cand} is a single image, not a movie stack: polish needs the frames. "
                    "Set _rlnMicrographName to the movie file names found in --movies-dir."
                )
            movie_cache[key] = arr.astype(np.float32, copy=False)
        mov = movie_cache[key]
        n_f, mh, mw = mov.shape
        ox, oy = particle_origin_px(row, pixel_size_a)
        x0 = int(round(cx - ox)) - half
        y0 = int(round(cy - oy)) - half
        patch = np.zeros((n_f, box, box), dtype=np.float32)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(mw, x0 + box), min(mh, y0 + box)
        dx0, dy0 = sx0 - x0, sy0 - y0
        if sx1 > sx0 and sy1 > sy0:
            patch[:, dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = mov[:, sy0:sy1, sx0:sx1]
        frames_list.append(patch)

    return np.stack(frames_list, axis=0), coords


def _build_reference_projections(
    particles_rows: list[dict[str, Any]],
    half1_path: Path,
    half2_path: Path | None,
    mask_path: Path | None,
    *,
    pixel_size_a: float,
    voltage_kv: float,
    cs_mm: float,
    amp_contrast: float,
    mag: np.ndarray | None = None,
) -> np.ndarray:
    """Project gold-standard half-maps along particle Euler angles and apply per-particle CTF."""
    v1, _ = read_mrc(half1_path)
    v2, _ = read_mrc(half2_path) if half2_path and half2_path.is_file() else (v1, None)
    if mask_path and mask_path.is_file():
        mask, _ = read_mrc(mask_path)
        v1 = v1 * mask
        v2 = v2 * mask
    box = v1.shape[0]
    fft1 = reference_volume_fft(v1)
    fft2 = fft1 if v2 is v1 else reference_volume_fft(v2)
    kx, ky, _ = rfft2_freq_grid(box, pixel_size_a, mag)

    refs = np.empty((len(particles_rows), box, box), dtype=np.float32)
    for idx, row in enumerate(particles_rows):
        subset = int(row.get("_rlnRandomSubset", 1))
        rot = float(row.get("_rlnAngleRot", 0.0))
        tilt = float(row.get("_rlnAngleTilt", 0.0))
        psi = float(row.get("_rlnAnglePsi", 0.0))
        du = float(row.get("_rlnDefocusU", 15000.0))
        dv = float(row.get("_rlnDefocusV", du))
        ang = float(row.get("_rlnDefocusAngle", 0.0))
        vfft = fft1 if subset == 1 else fft2
        proj_f = particle_reference_slice(vfft, rot, tilt, psi, mag)
        ctf = eval_ctf_2d(
            kx,
            ky,
            defocus_u=du,
            defocus_v=dv,
            defocus_angle_deg=ang,
            voltage_kv=voltage_kv,
            cs_mm=cs_mm,
            amp_contrast=amp_contrast,
        )
        refs[idx] = np.fft.irfft2(proj_f * ctf, s=(box, box)).astype(np.float32)
    return refs


def polish_particles(
    particles_star: str | Path,
    out_dir: str | Path,
    *,
    movies_dir: str | Path | None = None,
    half1_map: str | Path | None = None,
    half2_map: str | Path | None = None,
    mask_map: str | Path | None = None,
    config: PolishConfig | None = None,
    train_only: bool = False,
    min_particles: int = 1000,
    device: Any = None,
) -> PolishResult | TrainResult:
    """STAR-native entry point for RELION-5 Bayesian Polishing (--train or --polish)."""
    cfg = config or PolishConfig()
    star_path = Path(particles_star)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    blocks = read_star(star_path)
    p_block = blocks.get("particles") or next(b for b in blocks.values() if b.is_loop)
    o_block = blocks.get("optics")
    opt_row = o_block.rows[0] if (o_block and o_block.rows) else {}

    pixel_size_a = float(opt_row.get("_rlnImagePixelSize", cfg.pixel_size_a))
    voltage_kv = float(opt_row.get("_rlnVoltage", 300.0))
    cs_mm = float(opt_row.get("_rlnSphericalAberration", 2.7))
    amp_contrast = float(opt_row.get("_rlnAmplitudeContrast", 0.1))
    box = int(opt_row.get("_rlnImageSize", 128))

    rows = p_block.rows[:min_particles] if train_only else p_block.rows
    mov_root = Path(movies_dir) if movies_dir is not None else star_path.parent
    frames, coords_px = _extract_particle_movie_frames(rows, mov_root, box, pixel_size_a)
    coords_angst = coords_px * pixel_size_a
    micrographs = [str(r.get("_rlnMicrographName", "")) for r in rows]

    mag = np.array([[float(opt_row.get(f"_rlnMagMat{r}{c}", float(r == c))) for c in range(2)] for r in range(2)])
    if half1_map is not None:
        refs = _build_reference_projections(
            rows,
            Path(half1_map),
            Path(half2_map) if half2_map else None,
            Path(mask_map) if mask_map else None,
            pixel_size_a=pixel_size_a,
            voltage_kv=voltage_kv,
            cs_mm=cs_mm,
            amp_contrast=amp_contrast,
            mag=None if np.array_equal(mag, np.eye(2)) else mag,
        )
    else:
        refs = np.mean(frames, axis=1).astype(np.float32)

    run_cfg = PolishConfig(
        s_vel=cfg.s_vel,
        s_div=cfg.s_div,
        s_acc=cfg.s_acc,
        dose_per_frame=cfg.dose_per_frame,
        pixel_size_a=pixel_size_a,
        bfactor_xcorr=cfg.bfactor_xcorr,
        highpass_px=cfg.highpass_px,
        patch_size=min(cfg.patch_size, padded_fft_box(box)),
        max_shift_px=cfg.max_shift_px,
        max_lbfgs_iter=cfg.max_lbfgs_iter,
        backend=cfg.backend,
        chip=cfg.chip,
        precision=cfg.precision,
    )

    if train_only:
        return train_polish_params(
            frames, refs, coords_angst, config=run_cfg, out_dir=out_path, device=device, micrographs=micrographs
        )

    result = polish_particles_from_arrays(
        frames, refs, coords_angst, config=run_cfg, device=device, micrographs=micrographs
    )

    mrcs_file = out_path / "shiny.mrcs"
    write_mrc(mrcs_file, result.polished_particles.astype(np.float32), voxel_size=pixel_size_a)

    new_p_rows = []
    for idx, row in enumerate(rows, start=1):
        nr = dict(row)
        # RELION resolves this against the project directory, not against shiny.star.
        nr["_rlnImageName"] = f"{idx:06d}@{mrcs_file}"
        # The old origin was applied when cutting the patch; only the pixel rounding is left.
        for axis, origin in zip("XY", particle_origin_px(row, pixel_size_a)):
            centre = float(row.get(f"_rlnCoordinate{axis}", box // 2)) - origin
            if f"_rlnOrigin{axis}Angst" in row:
                nr[f"_rlnOrigin{axis}Angst"] = (round(centre) - centre) * pixel_size_a
        new_p_rows.append(nr)
    p_cols = list(p_block.columns)
    if "_rlnImageName" not in p_cols:
        p_cols.insert(0, "_rlnImageName")
    out_blocks: list[StarBlock] = []
    if o_block is not None:
        out_blocks.append(o_block)
    out_blocks.append(StarBlock(name="particles", columns=p_cols, rows=new_p_rows))
    shiny_star = out_path / "shiny.star"
    write_star(shiny_star, out_blocks)

    track_rows = []
    for p_idx in range(result.n_particles):
        for f_idx in range(result.n_frames):
            track_rows.append(
                {
                    "_rlnParticleIndex": p_idx + 1,
                    "_rlnFrameIndex": f_idx + 1,
                    "_rlnCoordinateX": float(result.trajectories_px[p_idx, f_idx, 0]),
                    "_rlnCoordinateY": float(result.trajectories_px[p_idx, f_idx, 1]),
                }
            )
    tracks_star = out_path / "tracks.star"
    write_star(
        tracks_star,
        [
            StarBlock(
                name="tracks",
                columns=["_rlnParticleIndex", "_rlnFrameIndex", "_rlnCoordinateX", "_rlnCoordinateY"],
                rows=track_rows,
            )
        ],
    )

    bf_rows = [
        {
            "_rlnFrameIndex": f_idx + 1,
            "_rlnBfactor": float(result.bfactors[f_idx]),
            "_rlnDose": float((f_idx + 1) * run_cfg.dose_per_frame),
        }
        for f_idx in range(result.n_frames)
    ]
    bfactors_star = out_path / "bfactors.star"
    write_star(
        bfactors_star,
        [
            StarBlock(
                name="bfactors",
                columns=["_rlnFrameIndex", "_rlnBfactor", "_rlnDose"],
                rows=bf_rows,
            )
        ],
    )

    result.shiny_star = str(shiny_star)
    result.tracks_star = str(tracks_star)
    result.bfactors_star = str(bfactors_star)
    result.mrcs_path = str(mrcs_file)
    return result
