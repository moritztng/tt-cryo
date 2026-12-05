"""Blackhole-accelerated CTF Refinement (RELION-5 relion_ctf_refine compatible).

Implements:
1. Per-particle defocus refinement (--fit-defocus) using a direct 2D batched Blackhole
   GEMM coarse grid search followed by exact 2D Newton-Raphson refinement.
2. Higher-order optical aberration estimation (--fit-beamtilt, --fit-aberrations):
   - Odd aberrations (beam tilt, axial coma, trefoil -> rlnBeamTiltX/Y, rlnOddZernike).
   - Even aberrations (defocus offset, astigmatism, Cs, tetrafoil -> rlnEvenZernike).
3. Anisotropic magnification estimation (--fit-aniso-mag -> rlnMagMatrix00..11).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ..io.mrc import read_mrc
from ..io.star import StarBlock, read_star, write_star
from ..primitives.device import open_device
from ._common import (
    BlackholeFourierEngine,
    electron_wavelength_angstrom,
    eval_ctf_2d,
    eval_ctf_phase_2d,
    even_zernike_basis,
    odd_zernike_basis,
    odd_zernike_to_beam_tilt,
    project_volume_central_slice,
    rfft2_freq_grid,
    sample_aiclk,
)


@dataclass(frozen=True)
class CtfRefineConfig:
    """Configuration for CTF Refinement."""

    fit_defocus: bool = True
    fit_beamtilt: bool = False
    fit_aberrations: bool = False
    fit_aniso_mag: bool = False
    defocus_range_a: float = 1000.0
    defocus_grid_steps: int = 64
    min_res_a: float = 30.0
    max_res_a: float | None = None
    pixel_size_a: float = 1.0
    voltage_kv: float = 300.0
    cs_mm: float = 2.7
    amp_contrast: float = 0.1
    backend: str = "tt"
    chip: int = 0
    precision: str = "fast"


@dataclass
class AnisoMagResult:
    """Estimated 2x2 anisotropic magnification matrix."""

    mag_matrix: np.ndarray
    aniso_mag_pct: float
    iso_scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mag_matrix": [
                [float(self.mag_matrix[0, 0]), float(self.mag_matrix[0, 1])],
                [float(self.mag_matrix[1, 0]), float(self.mag_matrix[1, 1])],
            ],
            "aniso_mag_pct": round(self.aniso_mag_pct, 4),
            "iso_scale": round(self.iso_scale, 6),
        }


@dataclass
class CtfRefineResult:
    """Result and QC metrics of CTF Refinement."""

    defocus_u: np.ndarray
    defocus_v: np.ndarray
    defocus_shifts_a: np.ndarray
    defocus_shift_rms_a: float
    beam_tilt_mrad: tuple[float, float]
    odd_zernike: np.ndarray
    even_zernike: np.ndarray
    mag_matrix: np.ndarray
    aniso_mag_pct: float
    n_particles: int
    box_size: int
    backend: str
    elapsed_s: float
    particles_per_s: float
    aiclk_mhz: int | None = None
    aiclk_min_mhz: int | None = None
    output_star: str | None = None

    def to_qc_dict(self) -> dict[str, Any]:
        return {
            "n_particles": self.n_particles,
            "box_size": self.box_size,
            "backend": self.backend,
            "defocus_shift_rms_a": round(self.defocus_shift_rms_a, 3),
            "beam_tilt_mrad": [round(self.beam_tilt_mrad[0], 5), round(self.beam_tilt_mrad[1], 5)],
            "odd_zernike": [round(float(v), 6) for v in self.odd_zernike],
            "even_zernike": [round(float(v), 6) for v in self.even_zernike],
            "mag_matrix": [
                [round(float(self.mag_matrix[0, 0]), 6), round(float(self.mag_matrix[0, 1]), 6)],
                [round(float(self.mag_matrix[1, 0]), 6), round(float(self.mag_matrix[1, 1]), 6)],
            ],
            "aniso_mag_pct": round(self.aniso_mag_pct, 4),
            "elapsed_s": round(self.elapsed_s, 4),
            "particles_per_s": round(self.particles_per_s, 2),
            "aiclk_mhz": self.aiclk_mhz,
            "aiclk_min_mhz": self.aiclk_min_mhz,
            "output_star": self.output_star,
        }


def _freq_mask(
    k2: np.ndarray,
    pixel_size_a: float,
    min_res_a: float = 30.0,
    max_res_a: float | None = None,
) -> np.ndarray:
    """Return boolean frequency mask for ``rfft2`` grid."""
    k_min = 1.0 / float(min_res_a) if min_res_a and min_res_a > 0 else 0.0
    k_max = 1.0 / float(max_res_a) if max_res_a and max_res_a > 0 else 0.5 / float(pixel_size_a)
    mask = (k2 >= k_min * k_min) & (k2 <= k_max * k_max)
    mask[0, 0] = False
    return mask


def _make_ctf_grid_tt(
    kx_m: np.ndarray,
    ky_m: np.ndarray,
    k2_m: np.ndarray,
    lam: float,
    cs_a: float,
    phi0: float,
    device: Any,
    ttnn: Any,
    torch: Any,
) -> tuple[Any, Any, Any, Any, int]:
    """Upload static ``(1, K_pad)`` CTF frequency terms to Blackhole in full FP32."""
    k_valid = kx_m.size
    k_pad = ((k_valid + 31) // 32) * 32

    def _up(vec: np.ndarray) -> Any:
        buf = np.zeros((1, k_pad), dtype=np.float32)
        buf[0, :k_valid] = vec.astype(np.float32)
        return ttnn.from_torch(torch.from_numpy(buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    kx2_tt = _up(kx_m * kx_m)
    kxky_tt = _up(kx_m * ky_m)
    ky2_tt = _up(ky_m * ky_m)
    k4_tt = _up(-0.5 * math.pi * cs_a * (lam ** 3) * (k2_m * k2_m) + phi0)
    return kx2_tt, kxky_tt, ky2_tt, k4_tt, k_pad


def _compute_ctf_phase_tt(
    grid_tt: tuple[Any, Any, Any, Any, int],
    du: np.ndarray,
    dv: np.ndarray,
    ang_deg: np.ndarray,
    lam: float,
    device: Any,
    ttnn: Any,
    torch: Any,
) -> Any:
    """Compute ``chi0 + phi0`` of shape ``(p_pad, K_pad)`` in full FP32 elementwise ops.

    Uses broadcast ``ttnn.multiply`` + ``ttnn.add`` instead of FPU matmul so all 24 FP32
    mantissa bits are preserved on large defocus phases (~100-300 rad).
    """
    kx2_tt, kxky_tt, ky2_tt, k4_tt, _ = grid_tt
    ang = np.deg2rad(ang_deg)
    ca = np.cos(ang)
    sa = np.sin(ang)
    pref = math.pi * lam
    cb = len(du)
    p_pad = max(32, ((cb + 31) // 32) * 32)

    def _up_col(vals: np.ndarray) -> Any:
        buf = np.zeros((p_pad, 1), dtype=np.float32)
        buf[:cb, 0] = vals.astype(np.float32)
        return ttnn.from_torch(torch.from_numpy(buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    a_tt = _up_col(pref * (du * ca * ca + dv * sa * sa))
    b_tt = _up_col(pref * (2.0 * (du - dv) * ca * sa))
    c_tt = _up_col(pref * (du * sa * sa + dv * ca * ca))

    t1 = ttnn.multiply(a_tt, kx2_tt)
    t2 = ttnn.multiply(b_tt, kxky_tt)
    t3 = ttnn.multiply(c_tt, ky2_tt)
    ttnn.deallocate(a_tt)
    ttnn.deallocate(b_tt)
    ttnn.deallocate(c_tt)

    s12 = ttnn.add(t1, t2)
    ttnn.deallocate(t1)
    ttnn.deallocate(t2)
    s123 = ttnn.add(s12, t3)
    ttnn.deallocate(s12)
    ttnn.deallocate(t3)
    phase_raw = ttnn.add(s123, k4_tt)
    ttnn.deallocate(s123)

    # Range-reduce modulo 2*pi before SFPU sin/cos so large defocus phases keep full precision
    two_pi = 2.0 * math.pi
    inv_two_pi = 1.0 / two_pi
    q_turn = ttnn.floor(ttnn.multiply(phase_raw, inv_two_pi))
    phase_out = ttnn.subtract(phase_raw, ttnn.multiply(q_turn, two_pi))
    ttnn.deallocate(phase_raw)
    ttnn.deallocate(q_turn)
    return phase_out


def refine_defocus_per_particle(
    obs_fft: np.ndarray,
    ref_fft: np.ndarray,
    defocus_u: np.ndarray,
    defocus_v: np.ndarray,
    defocus_angle_deg: np.ndarray,
    *,
    pixel_size_a: float = 1.0,
    voltage_kv: float = 300.0,
    cs_mm: float = 2.7,
    amp_contrast: float = 0.1,
    defocus_range_a: float = 1000.0,
    grid_steps: int = 64,
    min_res_a: float = 30.0,
    max_res_a: float | None = None,
    device: Any = None,
    chip: int = 0,
    aiclk_samples: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refine per-particle defocus ``(defocus_u_new, defocus_v_new, delta_z_a)``.

    Uses exact 2D trig angle-addition so the entire coarse grid evaluation across ``G``
    candidate defocuses runs as batched matrix multiplications on Blackhole (zero radial
    binning approximation, zero Python per-particle loops), followed by exact 2D
    Newton-Raphson refinement.
    """
    obs = np.asarray(obs_fft)
    ref = np.asarray(ref_fft)
    du = np.asarray(defocus_u, dtype=np.float64)
    dv = np.asarray(defocus_v, dtype=np.float64)
    ang = np.asarray(defocus_angle_deg, dtype=np.float64)
    n_part, h, _ = obs.shape

    kx, ky, k2 = rfft2_freq_grid(h, pixel_size_a)
    mask = _freq_mask(k2, pixel_size_a, min_res_a=min_res_a, max_res_a=max_res_a)
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    phi0 = math.asin(float(np.clip(amp_contrast, 0.0, 1.0)))

    kx_m = kx[mask]
    ky_m = ky[mask]
    k2_m = k2[mask]
    alpha_2d = math.pi * lam * k2_m  # (K_valid,)
    k_valid = alpha_2d.size

    g_steps = max(32, ((int(grid_steps) + 31) // 32) * 32)
    dz_grid = np.linspace(-float(defocus_range_a), float(defocus_range_a), g_steps, dtype=np.float64)

    # Exact 2D trig basis matrices of shape (K_valid, G)
    c1 = 2.0 * np.cos(alpha_2d[:, None] * dz_grid[None, :])
    s1 = 2.0 * np.sin(alpha_2d[:, None] * dz_grid[None, :])
    c2 = -0.5 * np.cos(2.0 * alpha_2d[:, None] * dz_grid[None, :])
    s2 = 0.5 * np.sin(2.0 * alpha_2d[:, None] * dz_grid[None, :])

    delta_z = np.zeros(n_part, dtype=np.float64)
    step_max = float(dz_grid[1] - dz_grid[0]) * 1.5

    if device is not None:
        import torch
        import ttnn

        compute_cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        k_pad = ((k_valid + 31) // 32) * 32

        def _pad_k_g(mat: np.ndarray) -> Any:
            buf = np.zeros((k_pad, g_steps), dtype=np.float32)
            buf[:k_valid] = mat.astype(np.float32)
            return ttnn.from_torch(torch.from_numpy(buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

        c1_tt = _pad_k_g(c1)
        s1_tt = _pad_k_g(s1)
        c2_tt = _pad_k_g(c2)
        s2_tt = _pad_k_g(s2)

        alpha_buf = np.zeros((1, k_pad), dtype=np.float32)
        alpha_buf[0, :k_valid] = alpha_2d.astype(np.float32)
        alpha2_buf = np.zeros((1, k_pad), dtype=np.float32)
        alpha2_buf[0, :k_valid] = (alpha_2d * alpha_2d).astype(np.float32)
        alpha_tt = ttnn.from_torch(torch.from_numpy(alpha_buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        alpha2_tt = ttnn.from_torch(torch.from_numpy(alpha2_buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

        grid_tt = _make_ctf_grid_tt(kx_m, ky_m, k2_m, lam, cs_a, phi0, device, ttnn, torch)

        mask_idx = torch.from_numpy(np.flatnonzero(mask.ravel()).astype(np.int64))
        obs_c64 = np.asarray(obs, dtype=np.complex64).reshape(n_part, -1)
        ref_c64 = np.asarray(ref, dtype=np.complex64).reshape(n_part, -1)

        chunk = 256
        try:
            for i0 in range(0, n_part, chunk):
                i1 = min(n_part, i0 + chunk)
                cb = i1 - i0
                p_pad = max(32, ((cb + 31) // 32) * 32)

                oc_t = torch.from_numpy(obs_c64[i0:i1]).index_select(1, mask_idx)
                rc_t = torch.from_numpy(ref_c64[i0:i1]).index_select(1, mask_idx)
                a_t = torch.zeros((p_pad, k_pad), dtype=torch.float32)
                b_t = torch.zeros((p_pad, k_pad), dtype=torch.float32)
                a_t[:cb, :k_valid] = oc_t.real * rc_t.real + oc_t.imag * rc_t.imag
                b_t[:cb, :k_valid] = rc_t.real * rc_t.real + rc_t.imag * rc_t.imag

                a_tt = ttnn.from_torch(a_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
                b_tt = ttnn.from_torch(b_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

                chi0_tt = _compute_ctf_phase_tt(grid_tt, du[i0:i1], dv[i0:i1], ang[i0:i1], lam, device, ttnn, torch)
                s0_tt = ttnn.sin(chi0_tt)
                c0_tt = ttnn.cos(chi0_tt)
                ttnn.deallocate(chi0_tt)

                m1 = ttnn.multiply(a_tt, s0_tt)
                m2 = ttnn.multiply(a_tt, c0_tt)

                c0_sq = ttnn.multiply(c0_tt, c0_tt)
                s0_sq = ttnn.multiply(s0_tt, s0_tt)
                cos2 = ttnn.subtract(c0_sq, s0_sq)
                ttnn.deallocate(c0_sq)
                ttnn.deallocate(s0_sq)
                sin2 = ttnn.multiply(ttnn.multiply(s0_tt, c0_tt), 2.0)

                m3 = ttnn.multiply(b_tt, cos2)
                m4 = ttnn.multiply(b_tt, sin2)
                ttnn.deallocate(cos2)
                ttnn.deallocate(sin2)

                e1 = ttnn.matmul(m1, c1_tt, dtype=ttnn.float32, compute_kernel_config=compute_cfg)
                e2 = ttnn.matmul(m2, s1_tt, dtype=ttnn.float32, compute_kernel_config=compute_cfg)
                e3 = ttnn.matmul(m3, c2_tt, dtype=ttnn.float32, compute_kernel_config=compute_cfg)
                e4 = ttnn.matmul(m4, s2_tt, dtype=ttnn.float32, compute_kernel_config=compute_cfg)
                ttnn.deallocate(m1)
                ttnn.deallocate(m2)
                ttnn.deallocate(m3)
                ttnn.deallocate(m4)

                e12 = ttnn.add(e1, e2)
                e34 = ttnn.add(e3, e4)
                ttnn.deallocate(e1)
                ttnn.deallocate(e2)
                ttnn.deallocate(e3)
                ttnn.deallocate(e4)
                e_sum = ttnn.add(e12, e34)
                ttnn.deallocate(e12)
                ttnn.deallocate(e34)

                if aiclk_samples is not None:
                    clk = sample_aiclk(chip)
                    if clk is not None:
                        aiclk_samples.append(clk)

                cost = ttnn.to_torch(e_sum).to(torch.float32).numpy()[:cb].astype(np.float64)
                ttnn.deallocate(e_sum)

                best_idx = np.argmin(cost, axis=1)
                dz = dz_grid[best_idx].copy()

                # 3 exact 2D Newton-Raphson refinement steps on Blackhole using resident a_tt, b_tt, s0_tt, c0_tt
                dz_buf = np.zeros((p_pad, 1), dtype=np.float32)
                try:
                    for _ in range(3):
                        dz_buf[:cb, 0] = dz.astype(np.float32)
                        dz_tt = ttnn.from_torch(torch.from_numpy(dz_buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
                        dphi = ttnn.multiply(dz_tt, alpha_tt)
                        ttnn.deallocate(dz_tt)
                        sd = ttnn.sin(dphi)
                        cd = ttnn.cos(dphi)
                        ttnn.deallocate(dphi)

                        # Angle addition preserves full FP32 precision without touching large chi0
                        sa = ttnn.add(ttnn.multiply(s0_tt, cd), ttnn.multiply(c0_tt, sd))
                        ca = ttnn.subtract(ttnn.multiply(c0_tt, cd), ttnn.multiply(s0_tt, sd))
                        ttnn.deallocate(sd)
                        ttnn.deallocate(cd)

                        a_ca = ttnn.multiply(a_tt, ca)
                        b_saca = ttnn.multiply(b_tt, ttnn.multiply(sa, ca))
                        g1_k = ttnn.multiply(alpha_tt, ttnn.add(a_ca, b_saca))
                        ttnn.deallocate(a_ca)
                        ttnn.deallocate(b_saca)
                        g1_tt = ttnn.sum(g1_k, dim=1)
                        ttnn.deallocate(g1_k)

                        ca2 = ttnn.multiply(ca, ca)
                        sa2 = ttnn.multiply(sa, sa)
                        b_c2 = ttnn.multiply(b_tt, ttnn.subtract(ca2, sa2))
                        ttnn.deallocate(ca2)
                        ttnn.deallocate(sa2)
                        a_sa = ttnn.multiply(a_tt, sa)
                        ttnn.deallocate(sa)
                        ttnn.deallocate(ca)
                        g2_k = ttnn.multiply(alpha2_tt, ttnn.subtract(b_c2, a_sa))
                        ttnn.deallocate(b_c2)
                        ttnn.deallocate(a_sa)
                        g2_tt = ttnn.sum(g2_k, dim=1)
                        ttnn.deallocate(g2_k)

                        g1 = 2.0 * ttnn.to_torch(g1_tt).to(torch.float32).numpy().ravel()[:cb].astype(np.float64)
                        g2 = 2.0 * ttnn.to_torch(g2_tt).to(torch.float32).numpy().ravel()[:cb].astype(np.float64)
                        ttnn.deallocate(g1_tt)
                        ttnn.deallocate(g2_tt)

                        step = np.where(g2 > 1e-12, -g1 / np.maximum(g2, 1e-12), 0.0)
                        dz += np.clip(step, -step_max, step_max)
                finally:
                    ttnn.deallocate(a_tt)
                    ttnn.deallocate(b_tt)
                    ttnn.deallocate(s0_tt)
                    ttnn.deallocate(c0_tt)

                delta_z[i0:i1] = np.clip(dz, -float(defocus_range_a), float(defocus_range_a))
        finally:
            for t in (c1_tt, s1_tt, c2_tt, s2_tt, alpha_tt, alpha2_tt, *grid_tt[:4]):
                ttnn.deallocate(t)
    else:
        chunk = 128
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            obs_c = obs[i0:i1][:, mask].astype(np.complex128, copy=False)
            ref_c = ref[i0:i1][:, mask].astype(np.complex128, copy=False)
            chi0 = eval_ctf_phase_2d(
                kx,
                ky,
                defocus_u=du[i0:i1],
                defocus_v=dv[i0:i1],
                defocus_angle_deg=ang[i0:i1],
                voltage_kv=voltage_kv,
                cs_mm=cs_mm,
            )[:, mask] + phi0
            s0 = np.sin(chi0)
            c0 = np.cos(chi0)
            a_v = np.real(obs_c * np.conj(ref_c))
            b_v = ref_c.real * ref_c.real + ref_c.imag * ref_c.imag
            cost = (a_v * s0) @ c1 + (a_v * c0) @ s1 + (b_v * (c0 * c0 - s0 * s0)) @ c2 + (b_v * (2.0 * s0 * c0)) @ s2
            best_idx = np.argmin(cost, axis=1)
            dz = dz_grid[best_idx].copy()
            for _ in range(3):
                arg = chi0 + dz[:, None] * alpha_2d[None, :]
                sa = np.sin(arg)
                ca = np.cos(arg)
                g1 = 2.0 * np.sum(alpha_2d[None, :] * (a_v * ca + b_v * sa * ca), axis=1)
                g2 = 2.0 * np.sum((alpha_2d * alpha_2d)[None, :] * (-a_v * sa + b_v * (ca * ca - sa * sa)), axis=1)
                step = np.where(g2 > 1e-12, -g1 / np.maximum(g2, 1e-12), 0.0)
                dz += np.clip(step, -step_max, step_max)
            delta_z[i0:i1] = np.clip(dz, -float(defocus_range_a), float(defocus_range_a))

    return du + delta_z, dv + delta_z, delta_z


def _precompute_ctf_trig_tt(
    kx_m: np.ndarray,
    ky_m: np.ndarray,
    k2_m: np.ndarray,
    defocus_u: np.ndarray,
    defocus_v: np.ndarray,
    defocus_angle_deg: np.ndarray,
    lam: float,
    cs_a: float,
    phi0: float,
    device: Any,
    chip: int,
    aiclk_samples: list[int] | None,
    *,
    need_cos: bool = True,
) -> tuple[Any, Any | None]:
    """Compute ``(sin(chi0+phi0), cos(chi0+phi0))`` once on Blackhole for shared reuse across aberration modes."""
    import torch
    import ttnn

    n_part = len(defocus_u)
    k_valid = kx_m.size
    grid_tt = _make_ctf_grid_tt(kx_m, ky_m, k2_m, lam, cs_a, phi0, device, ttnn, torch)
    sg_out = torch.empty((n_part, k_valid), dtype=torch.float32)
    cg_out = torch.empty((n_part, k_valid), dtype=torch.float32) if need_cos else None
    chunk = 256
    try:
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            cb = i1 - i0
            chi_tt = _compute_ctf_phase_tt(
                grid_tt, defocus_u[i0:i1], defocus_v[i0:i1], defocus_angle_deg[i0:i1], lam, device, ttnn, torch
            )
            sg_tt = ttnn.sin(chi_tt)
            cg_tt = ttnn.cos(chi_tt) if need_cos else None
            ttnn.deallocate(chi_tt)
            if aiclk_samples is not None:
                clk = sample_aiclk(chip)
                if clk is not None:
                    aiclk_samples.append(clk)
            sg_out[i0:i1] = ttnn.to_torch(sg_tt).to(torch.float32)[:cb, :k_valid]
            ttnn.deallocate(sg_tt)
            if cg_tt is not None and cg_out is not None:
                cg_out[i0:i1] = ttnn.to_torch(cg_tt).to(torch.float32)[:cb, :k_valid]
                ttnn.deallocate(cg_tt)
    finally:
        for t in grid_tt[:4]:
            ttnn.deallocate(t)
    return sg_out, cg_out


def estimate_odd_aberrations(
    obs_fft: np.ndarray,
    ref_fft: np.ndarray,
    defocus_u: np.ndarray,
    defocus_v: np.ndarray,
    defocus_angle_deg: np.ndarray,
    *,
    pixel_size_a: float = 1.0,
    voltage_kv: float = 300.0,
    cs_mm: float = 2.7,
    amp_contrast: float = 0.1,
    min_res_a: float = 30.0,
    max_res_a: float | None = None,
    device: Any = None,
    chip: int = 0,
    aiclk_samples: list[int] | None = None,
    precomputed_sin: Any = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Estimate the 6 odd Zernike coefficients (``rlnOddZernike``) and beam tilt ``(bx, by)`` in mrad."""
    obs = np.asarray(obs_fft)
    ref = np.asarray(ref_fft)
    n_part, h, w_h = obs.shape
    kx, ky, k2 = rfft2_freq_grid(h, pixel_size_a)
    mask = _freq_mask(k2, pixel_size_a, min_res_a=min_res_a, max_res_a=max_res_a)
    k_scale = 0.5 / float(pixel_size_a)
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    phi0 = math.asin(float(np.clip(amp_contrast, 0.0, 1.0)))

    kx_m, ky_m, k2_m = kx[mask], ky[mask], k2[mask]
    k_valid = kx_m.size
    acc_re = np.zeros(k_valid, dtype=np.float64)
    acc_im = np.zeros(k_valid, dtype=np.float64)

    if precomputed_sin is not None:
        import torch

        mask_idx = torch.from_numpy(np.flatnonzero(mask.ravel()).astype(np.int64))
        obs_c64 = np.ascontiguousarray(obs, dtype=np.complex64)
        ref_c64 = np.ascontiguousarray(ref, dtype=np.complex64)
        obs_ri = torch.from_numpy(obs_c64.view(np.float32).reshape(n_part, -1, 2))
        ref_ri = torch.from_numpy(ref_c64.view(np.float32).reshape(n_part, -1, 2))
        chunk = 256
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            oc_ri = obs_ri[i0:i1].index_select(1, mask_idx)
            rc_ri = ref_ri[i0:i1].index_select(1, mask_idx)
            or_t, oi_t = oc_ri[:, :, 0], oc_ri[:, :, 1]
            rr_t, ri_t = rc_ri[:, :, 0], rc_ri[:, :, 1]
            ctf_t = -precomputed_sin[i0:i1]
            acc_re += (ctf_t * (or_t * rr_t + oi_t * ri_t)).sum(dim=0).numpy().astype(np.float64)
            acc_im += (ctf_t * (oi_t * rr_t - or_t * ri_t)).sum(dim=0).numpy().astype(np.float64)
    elif device is not None:
        import torch
        import ttnn

        grid_tt = _make_ctf_grid_tt(kx_m, ky_m, k2_m, lam, cs_a, phi0, device, ttnn, torch)
        k_pad = grid_tt[4]
        mask_idx = torch.from_numpy(np.flatnonzero(mask.ravel()).astype(np.int64))
        obs_c64 = np.asarray(obs, dtype=np.complex64).reshape(n_part, -1)
        ref_c64 = np.asarray(ref, dtype=np.complex64).reshape(n_part, -1)

        chunk = 256
        sr_acc: Any = None
        si_acc: Any = None
        try:
            for i0 in range(0, n_part, chunk):
                i1 = min(n_part, i0 + chunk)
                cb = i1 - i0
                p_pad = max(32, ((cb + 31) // 32) * 32)
                oc_t = torch.from_numpy(obs_c64[i0:i1]).index_select(1, mask_idx)
                rc_t = torch.from_numpy(ref_c64[i0:i1]).index_select(1, mask_idx)
                pr_t = torch.zeros((p_pad, k_pad), dtype=torch.float32)
                pi_t = torch.zeros((p_pad, k_pad), dtype=torch.float32)
                pr_t[:cb, :k_valid] = oc_t.real * rc_t.real + oc_t.imag * rc_t.imag
                pi_t[:cb, :k_valid] = oc_t.imag * rc_t.real - oc_t.real * rc_t.imag

                chi_tt = _compute_ctf_phase_tt(
                    grid_tt, defocus_u[i0:i1], defocus_v[i0:i1], defocus_angle_deg[i0:i1], lam, device, ttnn, torch
                )
                ctf_tt = ttnn.neg(ttnn.sin(chi_tt))
                ttnn.deallocate(chi_tt)

                pr_tt = ttnn.from_torch(pr_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
                pi_tt = ttnn.from_torch(pi_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
                sr = ttnn.sum(ttnn.multiply(ctf_tt, pr_tt), dim=0)
                si = ttnn.sum(ttnn.multiply(ctf_tt, pi_tt), dim=0)
                ttnn.deallocate(ctf_tt)
                ttnn.deallocate(pr_tt)
                ttnn.deallocate(pi_tt)
                if aiclk_samples is not None:
                    clk = sample_aiclk(chip)
                    if clk is not None:
                        aiclk_samples.append(clk)
                if sr_acc is None:
                    sr_acc = sr
                    si_acc = si
                else:
                    nr = ttnn.add(sr_acc, sr)
                    ni = ttnn.add(si_acc, si)
                    ttnn.deallocate(sr_acc)
                    ttnn.deallocate(si_acc)
                    ttnn.deallocate(sr)
                    ttnn.deallocate(si)
                    sr_acc = nr
                    si_acc = ni
            if sr_acc is not None:
                acc_re = ttnn.to_torch(sr_acc).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
                acc_im = ttnn.to_torch(si_acc).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
        finally:
            if sr_acc is not None:
                ttnn.deallocate(sr_acc)
            if si_acc is not None:
                ttnn.deallocate(si_acc)
            for t in grid_tt[:4]:
                ttnn.deallocate(t)
    else:
        chunk = 128
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            ctf = eval_ctf_2d(
                kx,
                ky,
                defocus_u=defocus_u[i0:i1],
                defocus_v=defocus_v[i0:i1],
                defocus_angle_deg=defocus_angle_deg[i0:i1],
                voltage_kv=voltage_kv,
                cs_mm=cs_mm,
                amp_contrast=amp_contrast,
            )[:, mask]
            prod = ctf * obs[i0:i1][:, mask] * np.conj(ref[i0:i1][:, mask])
            acc_re += np.sum(prod.real, axis=0)
            acc_im += np.sum(prod.imag, axis=0)

    a_odd = acc_re + 1j * acc_im
    mag = np.abs(a_odd)
    phase_obs = np.angle(a_odd)
    basis = odd_zernike_basis(kx_m, ky_m, k_scale)

    w_lin = mag * (np.abs(phase_obs) < 1.2)
    if np.sum(w_lin) > 0:
        bw = basis * np.sqrt(w_lin)[None, :]
        c0, _, _, _ = np.linalg.lstsq(bw.T, phase_obs * np.sqrt(w_lin), rcond=None)
    else:
        c0 = np.zeros(6, dtype=np.float64)

    mag_norm = mag / max(float(np.sum(mag)), 1e-24)

    def _obj_and_grad(c: np.ndarray) -> tuple[float, np.ndarray]:
        diff = phase_obs - c @ basis
        loss = -float(np.sum(mag_norm * np.cos(diff)))
        grad = -(basis @ (mag_norm * np.sin(diff)))
        return loss, grad

    res = minimize(_obj_and_grad, c0, method="BFGS", jac=True, options={"gtol": 1e-10, "maxiter": 80})
    odd_coeffs = res.x.astype(np.float64)
    bt = odd_zernike_to_beam_tilt(odd_coeffs, voltage_kv=voltage_kv, cs_mm=cs_mm, k_scale=k_scale)
    return odd_coeffs, bt


def estimate_even_aberrations(
    obs_fft: np.ndarray,
    ref_fft: np.ndarray,
    defocus_u: np.ndarray,
    defocus_v: np.ndarray,
    defocus_angle_deg: np.ndarray,
    *,
    pixel_size_a: float = 1.0,
    voltage_kv: float = 300.0,
    cs_mm: float = 2.7,
    amp_contrast: float = 0.1,
    min_res_a: float = 30.0,
    max_res_a: float | None = None,
    device: Any = None,
    chip: int = 0,
    aiclk_samples: list[int] | None = None,
    precomputed_sin_cos: tuple[Any, Any] | None = None,
) -> np.ndarray:
    """Estimate the 9 even Zernike coefficients (``rlnEvenZernike``) via Zivanov et al. 2020."""
    obs = np.asarray(obs_fft)
    ref = np.asarray(ref_fft)
    n_part, h, _ = obs.shape
    kx, ky, k2 = rfft2_freq_grid(h, pixel_size_a)
    mask = _freq_mask(k2, pixel_size_a, min_res_a=min_res_a, max_res_a=max_res_a)
    k_scale = 0.5 / float(pixel_size_a)
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    phi0 = math.asin(float(np.clip(amp_contrast, 0.0, 1.0)))

    kx_m, ky_m, k2_m = kx[mask], ky[mask], k2[mask]
    k_valid = kx_m.size

    h00 = np.zeros(k_valid, dtype=np.float64)
    h01 = np.zeros(k_valid, dtype=np.float64)
    h11 = np.zeros(k_valid, dtype=np.float64)
    g0 = np.zeros(k_valid, dtype=np.float64)
    g1 = np.zeros(k_valid, dtype=np.float64)

    if precomputed_sin_cos is not None:
        import torch

        sg_all, cg_all = precomputed_sin_cos
        mask_idx = torch.from_numpy(np.flatnonzero(mask.ravel()).astype(np.int64))
        obs_c64 = np.ascontiguousarray(obs, dtype=np.complex64)
        ref_c64 = np.ascontiguousarray(ref, dtype=np.complex64)
        obs_ri = torch.from_numpy(obs_c64.view(np.float32).reshape(n_part, -1, 2))
        ref_ri = torch.from_numpy(ref_c64.view(np.float32).reshape(n_part, -1, 2))
        chunk = 256
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            oc_ri = obs_ri[i0:i1].index_select(1, mask_idx)
            rc_ri = ref_ri[i0:i1].index_select(1, mask_idx)
            or_t, oi_t = oc_ri[:, :, 0], oc_ri[:, :, 1]
            rr_t, ri_t = rc_ri[:, :, 0], rc_ri[:, :, 1]
            sg = sg_all[i0:i1]
            cg = cg_all[i0:i1]
            v2_t = rr_t * rr_t + ri_t * ri_t
            xv_t = -(or_t * rr_t + oi_t * ri_t)
            h00 += (v2_t * sg * sg).sum(dim=0).numpy().astype(np.float64)
            h01 += (v2_t * sg * cg).sum(dim=0).numpy().astype(np.float64)
            h11 += (v2_t * cg * cg).sum(dim=0).numpy().astype(np.float64)
            g0 += (xv_t * sg).sum(dim=0).numpy().astype(np.float64)
            g1 += (xv_t * cg).sum(dim=0).numpy().astype(np.float64)
    elif device is not None:
        import torch
        import ttnn

        grid_tt = _make_ctf_grid_tt(kx_m, ky_m, k2_m, lam, cs_a, phi0, device, ttnn, torch)
        k_pad = grid_tt[4]
        mask_idx = torch.from_numpy(np.flatnonzero(mask.ravel()).astype(np.int64))
        obs_c64 = np.asarray(obs, dtype=np.complex64).reshape(n_part, -1)
        ref_c64 = np.asarray(ref, dtype=np.complex64).reshape(n_part, -1)

        chunk = 256
        accs: list[Any] = [None] * 5
        try:
            for i0 in range(0, n_part, chunk):
                i1 = min(n_part, i0 + chunk)
                cb = i1 - i0
                p_pad = max(32, ((cb + 31) // 32) * 32)
                oc_t = torch.from_numpy(obs_c64[i0:i1]).index_select(1, mask_idx)
                rc_t = torch.from_numpy(ref_c64[i0:i1]).index_select(1, mask_idx)
                v2_t = torch.zeros((p_pad, k_pad), dtype=torch.float32)
                xv_t = torch.zeros((p_pad, k_pad), dtype=torch.float32)
                v2_t[:cb, :k_valid] = rc_t.real * rc_t.real + rc_t.imag * rc_t.imag
                xv_t[:cb, :k_valid] = -(oc_t.real * rc_t.real + oc_t.imag * rc_t.imag)

                chi_tt = _compute_ctf_phase_tt(
                    grid_tt, defocus_u[i0:i1], defocus_v[i0:i1], defocus_angle_deg[i0:i1], lam, device, ttnn, torch
                )
                sg = ttnn.sin(chi_tt)
                cg = ttnn.cos(chi_tt)
                ttnn.deallocate(chi_tt)

                v2_tt = ttnn.from_torch(v2_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
                xv_tt = ttnn.from_torch(xv_t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

                cur = [
                    ttnn.sum(ttnn.multiply(v2_tt, ttnn.multiply(sg, sg)), dim=0),
                    ttnn.sum(ttnn.multiply(v2_tt, ttnn.multiply(sg, cg)), dim=0),
                    ttnn.sum(ttnn.multiply(v2_tt, ttnn.multiply(cg, cg)), dim=0),
                    ttnn.sum(ttnn.multiply(xv_tt, sg), dim=0),
                    ttnn.sum(ttnn.multiply(xv_tt, cg), dim=0),
                ]
                ttnn.deallocate(v2_tt)
                ttnn.deallocate(xv_tt)
                ttnn.deallocate(sg)
                ttnn.deallocate(cg)
                if aiclk_samples is not None:
                    clk = sample_aiclk(chip)
                    if clk is not None:
                        aiclk_samples.append(clk)

                for j in range(5):
                    if accs[j] is None:
                        accs[j] = cur[j]
                    else:
                        nxt = ttnn.add(accs[j], cur[j])
                        ttnn.deallocate(accs[j])
                        ttnn.deallocate(cur[j])
                        accs[j] = nxt

            if accs[0] is not None:
                h00 = ttnn.to_torch(accs[0]).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
                h01 = ttnn.to_torch(accs[1]).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
                h11 = ttnn.to_torch(accs[2]).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
                g0 = ttnn.to_torch(accs[3]).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
                g1 = ttnn.to_torch(accs[4]).to(torch.float32).numpy().ravel()[:k_valid].astype(np.float64)
        finally:
            for t in accs:
                if t is not None:
                    ttnn.deallocate(t)
            for t in grid_tt[:4]:
                ttnn.deallocate(t)
    else:
        chunk = 128
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            gamma = eval_ctf_phase_2d(
                kx,
                ky,
                defocus_u=defocus_u[i0:i1],
                defocus_v=defocus_v[i0:i1],
                defocus_angle_deg=defocus_angle_deg[i0:i1],
                voltage_kv=voltage_kv,
                cs_mm=cs_mm,
            )[:, mask] + phi0
            sg = np.sin(gamma)
            cg = np.cos(gamma)
            oc = obs[i0:i1][:, mask]
            rc = ref[i0:i1][:, mask]
            v2 = rc.real * rc.real + rc.imag * rc.imag
            xv = np.real(oc * np.conj(rc))
            h00 += np.sum(v2 * sg * sg, axis=0)
            h01 += np.sum(v2 * sg * cg, axis=0)
            h11 += np.sum(v2 * cg * cg, axis=0)
            g0 += np.sum(-xv * sg, axis=0)
            g1 += np.sum(-xv * cg, axis=0)

    scale_norm = max(float(np.sum(h00 + h11)), 1e-24)
    h00_m = h00 / scale_norm
    h01_m = h01 / scale_norm
    h11_m = h11 / scale_norm
    g0_m = g0 / scale_norm
    g1_m = g1 / scale_norm

    basis = even_zernike_basis(kx_m, ky_m, k_scale)
    det = h00_m * h11_m - h01_m * h01_m
    good = det > 1e-18 * np.max(det)
    c0 = np.zeros(9, dtype=np.float64)
    if np.count_nonzero(good) >= 16:
        cos_est = (h11_m[good] * g0_m[good] - h01_m[good] * g1_m[good]) / det[good]
        sin_est = (-h01_m[good] * g0_m[good] + h00_m[good] * g1_m[good]) / det[good]
        phi_est = np.arctan2(sin_est, cos_est)
        w = np.sqrt(np.maximum(h00_m[good] + h11_m[good], 0.0))
        bw = basis[:, good] * w[None, :]
        c0, _, _, _ = np.linalg.lstsq(bw.T, phi_est * w, rcond=None)

    def _obj_and_grad(c: np.ndarray) -> tuple[float, np.ndarray]:
        phi = c @ basis
        cp = np.cos(phi)
        sp = np.sin(phi)
        loss = float(np.sum(h00_m * cp * cp + 2.0 * h01_m * cp * sp + h11_m * sp * sp - 2.0 * g0_m * cp - 2.0 * g1_m * sp))
        d_dphi = 2.0 * (
            -h00_m * cp * sp
            + h01_m * (cp * cp - sp * sp)
            + h11_m * sp * cp
            + g0_m * sp
            - g1_m * cp
        )
        grad = basis @ d_dphi
        return loss, grad

    res = minimize(_obj_and_grad, c0, method="BFGS", jac=True, options={"gtol": 1e-10, "maxiter": 100})
    return res.x.astype(np.float64)


def estimate_aniso_mag(
    obs_fft: np.ndarray,
    ref_fft: np.ndarray,
    defocus_u: np.ndarray,
    defocus_v: np.ndarray,
    defocus_angle_deg: np.ndarray,
    *,
    pixel_size_a: float = 1.0,
    voltage_kv: float = 300.0,
    cs_mm: float = 2.7,
    amp_contrast: float = 0.1,
    min_res_a: float = 30.0,
    max_res_a: float | None = None,
    device: Any = None,
    chip: int = 0,
    aiclk_samples: list[int] | None = None,
    precomputed_sin_full_mask: tuple[Any, np.ndarray] | None = None,
) -> AnisoMagResult:
    """Estimate 2x2 anisotropic magnification matrix ``M = I + D`` (Zivanov et al. 2020)."""
    obs = np.asarray(obs_fft)
    ref = np.asarray(ref_fft)
    n_part, h, _ = obs.shape
    kx, ky, k2 = rfft2_freq_grid(h, pixel_size_a)
    mask = _freq_mask(k2, pixel_size_a, min_res_a=min_res_a, max_res_a=max_res_a)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    dk = 1.0 / (float(h) * float(pixel_size_a))
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    phi0 = math.asin(float(np.clip(amp_contrast, 0.0, 1.0)))

    kx_m, ky_m, k2_m = kx[mask], ky[mask], k2[mask]
    k_valid = kx_m.size
    axx = np.zeros(k_valid, dtype=np.float64)
    axy = np.zeros(k_valid, dtype=np.float64)
    ayy = np.zeros(k_valid, dtype=np.float64)
    bx = np.zeros(k_valid, dtype=np.float64)
    by = np.zeros(k_valid, dtype=np.float64)

    chunk = 256
    if precomputed_sin_full_mask is not None:
        import torch

        sg_full, full_mask = precomputed_sin_full_mask
        sub_sel = torch.from_numpy(np.flatnonzero(mask[full_mask]).astype(np.int64))
        inner_mask_idx = torch.from_numpy(np.flatnonzero(mask[1:-1, 1:-1].ravel()).astype(np.int64))
        obs_c64 = np.ascontiguousarray(obs, dtype=np.complex64)
        ref_c64 = np.ascontiguousarray(ref, dtype=np.complex64)
        obs_ri = torch.from_numpy(obs_c64.view(np.float32).reshape(n_part, h, obs.shape[2], 2))
        ref_ri = torch.from_numpy(ref_c64.view(np.float32).reshape(n_part, h, obs.shape[2], 2))
        inv_2dk = float(0.5 / dk)
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            cb = i1 - i0
            rc_c = ref_ri[i0:i1]
            oc_c = obs_ri[i0:i1]
            dx_ri = ((rc_c[:, 1:-1, 2:, :] - rc_c[:, 1:-1, :-2, :]) * inv_2dk).reshape(cb, -1, 2).index_select(1, inner_mask_idx)
            dy_ri = ((rc_c[:, 2:, 1:-1, :] - rc_c[:, :-2, 1:-1, :]) * inv_2dk).reshape(cb, -1, 2).index_select(1, inner_mask_idx)
            rc_m = rc_c[:, 1:-1, 1:-1, :].reshape(cb, -1, 2).index_select(1, inner_mask_idx)
            oc_m = oc_c[:, 1:-1, 1:-1, :].reshape(cb, -1, 2).index_select(1, inner_mask_idx)

            dxr, dxi = dx_ri[:, :, 0], dx_ri[:, :, 1]
            dyr, dyi = dy_ri[:, :, 0], dy_ri[:, :, 1]
            rr, ri = rc_m[:, :, 0], rc_m[:, :, 1]
            or_, oi = oc_m[:, :, 0], oc_m[:, :, 1]

            ctf_t = -sg_full[i0:i1].index_select(1, sub_sel)
            ctf2_t = ctf_t * ctf_t

            axx += (ctf2_t * (dxr * dxr + dxi * dxi)).sum(dim=0).numpy().astype(np.float64)
            axy += (ctf2_t * (dxr * dyr + dxi * dyi)).sum(dim=0).numpy().astype(np.float64)
            ayy += (ctf2_t * (dyr * dyr + dyi * dyi)).sum(dim=0).numpy().astype(np.float64)
            bx += (ctf_t * (or_ * dxr + oi * dxi) - ctf2_t * (rr * dxr + ri * dxi)).sum(dim=0).numpy().astype(np.float64)
            by += (ctf_t * (or_ * dyr + oi * dyi) - ctf2_t * (rr * dyr + ri * dyi)).sum(dim=0).numpy().astype(np.float64)
    elif device is not None:
        import torch
        import ttnn

        grid_tt = _make_ctf_grid_tt(kx_m, ky_m, k2_m, lam, cs_a, phi0, device, ttnn, torch)
        k_pad = grid_tt[4]
        w_h = obs.shape[2]
        my, mx = np.nonzero(mask)
        idx_c = torch.from_numpy((my * w_h + mx).astype(np.int64))
        idx_xp = torch.from_numpy((my * w_h + (mx + 1)).astype(np.int64))
        idx_xm = torch.from_numpy((my * w_h + (mx - 1)).astype(np.int64))
        idx_yp = torch.from_numpy(((my + 1) * w_h + mx).astype(np.int64))
        idx_ym = torch.from_numpy(((my - 1) * w_h + mx).astype(np.int64))

        obs_c64 = np.asarray(obs, dtype=np.complex64).reshape(n_part, -1)
        ref_c64 = np.asarray(ref, dtype=np.complex64).reshape(n_part, -1)
        inv_2dk = float(0.5 / dk)

        chunk = 256
        try:
            for i0 in range(0, n_part, chunk):
                i1 = min(n_part, i0 + chunk)
                cb = i1 - i0
                rc_flat = torch.from_numpy(ref_c64[i0:i1])
                oc_flat = torch.from_numpy(obs_c64[i0:i1])

                dx_m = (rc_flat.index_select(1, idx_xp) - rc_flat.index_select(1, idx_xm)) * inv_2dk
                dy_m = (rc_flat.index_select(1, idx_yp) - rc_flat.index_select(1, idx_ym)) * inv_2dk
                rc_m = rc_flat.index_select(1, idx_c)
                oc_m = oc_flat.index_select(1, idx_c)

                chi_tt = _compute_ctf_phase_tt(
                    grid_tt, defocus_u[i0:i1], defocus_v[i0:i1], defocus_angle_deg[i0:i1], lam, device, ttnn, torch
                )
                ctf_tt = ttnn.neg(ttnn.sin(chi_tt))
                ttnn.deallocate(chi_tt)
                if aiclk_samples is not None:
                    clk = sample_aiclk(chip)
                    if clk is not None:
                        aiclk_samples.append(clk)

                # Read back single CTF tensor (7x less PCIe & tilization than uploading 7 gradient buffers)
                ctf_t = ttnn.to_torch(ctf_tt).to(torch.float32)[:cb, :k_valid]
                ttnn.deallocate(ctf_tt)
                ctf2_t = ctf_t * ctf_t

                gxx = dx_m.real * dx_m.real + dx_m.imag * dx_m.imag
                gxy = dx_m.real * dy_m.real + dx_m.imag * dy_m.imag
                gyy = dy_m.real * dy_m.real + dy_m.imag * dy_m.imag
                ox = oc_m.real * dx_m.real + oc_m.imag * dx_m.imag
                rx = rc_m.real * dx_m.real + rc_m.imag * dx_m.imag
                oy = oc_m.real * dy_m.real + oc_m.imag * dy_m.imag
                ry = rc_m.real * dy_m.real + rc_m.imag * dy_m.imag

                axx += (ctf2_t * gxx).sum(dim=0, dtype=torch.float64).numpy()
                axy += (ctf2_t * gxy).sum(dim=0, dtype=torch.float64).numpy()
                ayy += (ctf2_t * gyy).sum(dim=0, dtype=torch.float64).numpy()
                bx += (ctf_t * ox - ctf2_t * rx).sum(dim=0, dtype=torch.float64).numpy()
                by += (ctf_t * oy - ctf2_t * ry).sum(dim=0, dtype=torch.float64).numpy()
        finally:
            for t in grid_tt[:4]:
                ttnn.deallocate(t)
    else:
        for i0 in range(0, n_part, chunk):
            i1 = min(n_part, i0 + chunk)
            ctf = eval_ctf_2d(
                kx,
                ky,
                defocus_u=defocus_u[i0:i1],
                defocus_v=defocus_v[i0:i1],
                defocus_angle_deg=defocus_angle_deg[i0:i1],
                voltage_kv=voltage_kv,
                cs_mm=cs_mm,
                amp_contrast=amp_contrast,
            )[:, mask]
            rc = ref[i0:i1].astype(np.complex128, copy=False)
            oc = obs[i0:i1].astype(np.complex128, copy=False)
            dv_dkx = np.zeros_like(rc)
            dv_dky = np.zeros_like(rc)
            dv_dkx[:, :, 1:-1] = (rc[:, :, 2:] - rc[:, :, :-2]) / (2.0 * dk)
            dv_dky[:, 1:-1, :] = (rc[:, 2:, :] - rc[:, :-2, :]) / (2.0 * dk)
            gx = ctf * dv_dkx[:, mask]
            gy = ctf * dv_dky[:, mask]
            resid = oc[:, mask] - ctf * rc[:, mask]
            axx += np.sum(np.real(gx * np.conj(gx)), axis=0)
            axy += np.sum(np.real(gx * np.conj(gy)), axis=0)
            ayy += np.sum(np.real(gy * np.conj(gy)), axis=0)
            bx += np.sum(np.real(resid * np.conj(gx)), axis=0)
            by += np.sum(np.real(resid * np.conj(gy)), axis=0)

    u_x = np.stack([kx_m, np.zeros_like(kx_m), ky_m, np.zeros_like(kx_m)], axis=0)
    u_y = np.stack([np.zeros_like(kx_m), kx_m, np.zeros_like(kx_m), ky_m], axis=0)
    h4 = (
        (u_x * axx[None, :]) @ u_x.T
        + (u_x * axy[None, :]) @ u_y.T
        + (u_y * axy[None, :]) @ u_x.T
        + (u_y * ayy[None, :]) @ u_y.T
    )
    rhs4 = u_x @ bx + u_y @ by
    d_vec = np.linalg.solve(h4 + 1e-18 * np.eye(4), rhs4)
    d_mat = np.array([[d_vec[0], d_vec[1]], [d_vec[2], d_vec[3]]], dtype=np.float64)
    mag_mat = np.eye(2, dtype=np.float64) + d_mat
    svals = np.linalg.svd(mag_mat, compute_uv=False)
    iso_scale = float(np.mean(svals))
    aniso_pct = float(100.0 * (svals[0] - svals[1]) / max(iso_scale, 1e-12))
    return AnisoMagResult(mag_matrix=mag_mat, aniso_mag_pct=aniso_pct, iso_scale=iso_scale)


def refine_ctf_from_arrays(
    obs_particles: np.ndarray,
    ref_projections: np.ndarray,
    defocus_u: np.ndarray,
    defocus_v: np.ndarray,
    defocus_angle_deg: np.ndarray,
    *,
    config: CtfRefineConfig | None = None,
    device: Any = None,
    inputs_are_fft: bool = False,
) -> CtfRefineResult:
    """Run Blackhole or CPU CTF Refinement directly on in-memory particle/reference arrays."""
    cfg = config or CtfRefineConfig()
    t0 = time.perf_counter()

    owns_device = False
    dev = device
    if cfg.backend == "tt" and dev is None:
        dev = open_device(cfg.chip)
        owns_device = True

    aiclk_samples: list[int] = []
    try:
        engine = BlackholeFourierEngine(
            device=dev if cfg.backend == "tt" else None,
            precision=cfg.precision,
            chip=cfg.chip,
        )
        if inputs_are_fft:
            obs_fft = np.asarray(obs_particles)
            ref_fft = np.asarray(ref_projections)
            n_part, box, _ = obs_fft.shape
        else:
            n_part, box, _ = obs_particles.shape
            obs_fft = engine.batched_rfft2(obs_particles)
            ref_fft = engine.batched_rfft2(ref_projections)
            aiclk_samples.extend(engine.aiclk_samples_mhz)

        du_cur = np.asarray(defocus_u, dtype=np.float64).copy()
        dv_cur = np.asarray(defocus_v, dtype=np.float64).copy()
        ang = np.asarray(defocus_angle_deg, dtype=np.float64)
        dz = np.zeros(n_part, dtype=np.float64)
        active_dev = dev if cfg.backend == "tt" else None

        if cfg.fit_defocus:
            du_cur, dv_cur, dz = refine_defocus_per_particle(
                obs_fft,
                ref_fft,
                du_cur,
                dv_cur,
                ang,
                pixel_size_a=cfg.pixel_size_a,
                voltage_kv=cfg.voltage_kv,
                cs_mm=cfg.cs_mm,
                amp_contrast=cfg.amp_contrast,
                defocus_range_a=cfg.defocus_range_a,
                grid_steps=cfg.defocus_grid_steps,
                min_res_a=cfg.min_res_a,
                max_res_a=cfg.max_res_a,
                device=active_dev,
                chip=cfg.chip,
                aiclk_samples=aiclk_samples,
            )

        odd_z = np.zeros(6, dtype=np.float64)
        beam_tilt = (0.0, 0.0)
        obs_for_even = obs_fft

        # Share a single Blackhole CTF phase/sin/cos pass across odd, even, and aniso-mag modes
        n_post_modes = int(cfg.fit_beamtilt or cfg.fit_aberrations) + int(cfg.fit_aberrations) + int(cfg.fit_aniso_mag)
        shared_sg: Any = None
        shared_cg: Any = None
        shared_mask: np.ndarray | None = None
        if active_dev is not None and n_post_modes >= 2:
            kx_s, ky_s, k2_s = rfft2_freq_grid(box, cfg.pixel_size_a)
            shared_mask = _freq_mask(k2_s, cfg.pixel_size_a, min_res_a=cfg.min_res_a, max_res_a=cfg.max_res_a)
            lam_s = electron_wavelength_angstrom(cfg.voltage_kv)
            cs_s = float(cfg.cs_mm) * 1.0e7
            phi0_s = math.asin(float(np.clip(cfg.amp_contrast, 0.0, 1.0)))
            shared_sg, shared_cg = _precompute_ctf_trig_tt(
                kx_s[shared_mask],
                ky_s[shared_mask],
                k2_s[shared_mask],
                du_cur,
                dv_cur,
                ang,
                lam_s,
                cs_s,
                phi0_s,
                active_dev,
                cfg.chip,
                aiclk_samples,
                need_cos=bool(cfg.fit_aberrations),
            )

        if cfg.fit_beamtilt or cfg.fit_aberrations:
            odd_z, beam_tilt = estimate_odd_aberrations(
                obs_fft,
                ref_fft,
                du_cur,
                dv_cur,
                ang,
                pixel_size_a=cfg.pixel_size_a,
                voltage_kv=cfg.voltage_kv,
                cs_mm=cfg.cs_mm,
                amp_contrast=cfg.amp_contrast,
                min_res_a=cfg.min_res_a,
                max_res_a=cfg.max_res_a,
                device=active_dev,
                chip=cfg.chip,
                aiclk_samples=aiclk_samples,
                precomputed_sin=shared_sg,
            )
            if cfg.fit_aberrations or cfg.fit_aniso_mag:
                kx, ky, _ = rfft2_freq_grid(box, cfg.pixel_size_a)
                k_scale = 0.5 / float(cfg.pixel_size_a)
                odd_phase = np.tensordot(odd_z, odd_zernike_basis(kx, ky, k_scale), axes=([0], [0]))
                dephase = np.exp(-1j * odd_phase)
                if obs_fft.dtype == np.complex64:
                    obs_for_even = obs_fft * dephase.astype(np.complex64)[None, :, :]
                else:
                    obs_for_even = obs_fft * dephase[None, :, :]

        even_z = np.zeros(9, dtype=np.float64)
        if cfg.fit_aberrations:
            even_z = estimate_even_aberrations(
                obs_for_even,
                ref_fft,
                du_cur,
                dv_cur,
                ang,
                pixel_size_a=cfg.pixel_size_a,
                voltage_kv=cfg.voltage_kv,
                cs_mm=cfg.cs_mm,
                amp_contrast=cfg.amp_contrast,
                min_res_a=cfg.min_res_a,
                max_res_a=cfg.max_res_a,
                device=active_dev,
                chip=cfg.chip,
                aiclk_samples=aiclk_samples,
                precomputed_sin_cos=(shared_sg, shared_cg) if (shared_sg is not None and shared_cg is not None) else None,
            )

        mag_res = AnisoMagResult(mag_matrix=np.eye(2, dtype=np.float64), aniso_mag_pct=0.0, iso_scale=1.0)
        if cfg.fit_aniso_mag:
            mag_res = estimate_aniso_mag(
                obs_for_even,
                ref_fft,
                du_cur,
                dv_cur,
                ang,
                pixel_size_a=cfg.pixel_size_a,
                voltage_kv=cfg.voltage_kv,
                cs_mm=cfg.cs_mm,
                amp_contrast=cfg.amp_contrast,
                min_res_a=cfg.min_res_a,
                max_res_a=cfg.max_res_a,
                device=active_dev,
                chip=cfg.chip,
                aiclk_samples=aiclk_samples,
                precomputed_sin_full_mask=(shared_sg, shared_mask) if (shared_sg is not None and shared_mask is not None) else None,
            )

        elapsed_s = time.perf_counter() - t0
        shift_rms = float(np.sqrt(np.mean(dz * dz))) if dz.size else 0.0
        clk_med = int(np.median(aiclk_samples)) if aiclk_samples else None
        clk_min = int(min(aiclk_samples)) if aiclk_samples else None

        return CtfRefineResult(
            defocus_u=du_cur,
            defocus_v=dv_cur,
            defocus_shifts_a=dz,
            defocus_shift_rms_a=shift_rms,
            beam_tilt_mrad=beam_tilt,
            odd_zernike=odd_z,
            even_zernike=even_z,
            mag_matrix=mag_res.mag_matrix,
            aniso_mag_pct=mag_res.aniso_mag_pct,
            n_particles=n_part,
            box_size=box,
            backend=cfg.backend,
            elapsed_s=elapsed_s,
            particles_per_s=n_part / max(elapsed_s, 1e-9),
            aiclk_mhz=clk_med,
            aiclk_min_mhz=clk_min,
        )
    finally:
        if owns_device and dev is not None:
            import ttnn

            ttnn.close_device(dev)


def _load_particle_images(rows: list[dict[str, Any]], base_dir: Path) -> np.ndarray:
    """Load particle 2D images from ``_rlnImageName`` (``idx@stack.mrcs``)."""
    stack_cache: dict[str, np.ndarray] = {}
    imgs: list[np.ndarray] = []
    for row in rows:
        spec = str(row["_rlnImageName"])
        if "@" in spec:
            idx_str, fname = spec.split("@", 1)
            idx = int(idx_str) - 1
        else:
            idx, fname = 0, spec
        path = Path(fname)
        if not path.is_file():
            path = base_dir / fname
        key = str(path)
        if key not in stack_cache:
            arr, _ = read_mrc(path)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            stack_cache[key] = arr.astype(np.float32, copy=False)
        imgs.append(stack_cache[key][idx])
    return np.stack(imgs, axis=0)


def refine_ctf(
    particles_star: str | Path,
    out_dir: str | Path,
    *,
    half1_map: str | Path,
    half2_map: str | Path | None = None,
    mask_map: str | Path | None = None,
    config: CtfRefineConfig | None = None,
    device: Any = None,
) -> CtfRefineResult:
    """STAR-native entry point for RELION-5 CTF Refinement writing ``particles_ctf_refine.star``."""
    cfg = config or CtfRefineConfig()
    star_path = Path(particles_star)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    blocks = read_star(star_path)
    p_block = blocks.get("particles") or next(b for b in blocks.values() if b.is_loop)
    o_block = blocks.get("optics")
    opt_row = dict(o_block.rows[0]) if (o_block and o_block.rows) else {}

    pixel_size_a = float(opt_row.get("_rlnImagePixelSize", cfg.pixel_size_a))
    voltage_kv = float(opt_row.get("_rlnVoltage", cfg.voltage_kv))
    cs_mm = float(opt_row.get("_rlnSphericalAberration", cfg.cs_mm))
    amp_contrast = float(opt_row.get("_rlnAmplitudeContrast", cfg.amp_contrast))

    obs_imgs = _load_particle_images(p_block.rows, star_path.parent)
    v1, _ = read_mrc(half1_map)
    v2, _ = read_mrc(half2_map) if half2_map and Path(half2_map).is_file() else (v1, None)
    if mask_map and Path(mask_map).is_file():
        mask, _ = read_mrc(mask_map)
        v1 = v1 * mask
        v2 = v2 * mask
    fft1 = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(v1.astype(np.float64))))
    fft2 = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(v2.astype(np.float64))))

    n_part = len(p_block.rows)
    box = obs_imgs.shape[1]
    ref_ffts = np.empty((n_part, box, box // 2 + 1), dtype=np.complex128)
    du = np.empty(n_part, dtype=np.float64)
    dv = np.empty(n_part, dtype=np.float64)
    ang = np.empty(n_part, dtype=np.float64)

    for idx, row in enumerate(p_block.rows):
        subset = int(row.get("_rlnRandomSubset", 1))
        rot = float(row.get("_rlnAngleRot", 0.0))
        tilt = float(row.get("_rlnAngleTilt", 0.0))
        psi = float(row.get("_rlnAnglePsi", 0.0))
        du[idx] = float(row.get("_rlnDefocusU", 15000.0))
        dv[idx] = float(row.get("_rlnDefocusV", du[idx]))
        ang[idx] = float(row.get("_rlnDefocusAngle", 0.0))
        ref_ffts[idx] = project_volume_central_slice(fft1 if subset == 1 else fft2, rot, tilt, psi)

    run_cfg = CtfRefineConfig(
        fit_defocus=cfg.fit_defocus,
        fit_beamtilt=cfg.fit_beamtilt,
        fit_aberrations=cfg.fit_aberrations,
        fit_aniso_mag=cfg.fit_aniso_mag,
        defocus_range_a=cfg.defocus_range_a,
        defocus_grid_steps=cfg.defocus_grid_steps,
        min_res_a=cfg.min_res_a,
        max_res_a=cfg.max_res_a,
        pixel_size_a=pixel_size_a,
        voltage_kv=voltage_kv,
        cs_mm=cs_mm,
        amp_contrast=amp_contrast,
        backend=cfg.backend,
        chip=cfg.chip,
        precision=cfg.precision,
    )

    owns_device = False
    dev = device
    if run_cfg.backend == "tt" and dev is None:
        dev = open_device(run_cfg.chip)
        owns_device = True
    try:
        engine = BlackholeFourierEngine(device=dev if run_cfg.backend == "tt" else None, precision=run_cfg.precision, chip=run_cfg.chip)
        obs_ffts = engine.batched_rfft2(obs_imgs)
        result = refine_ctf_from_arrays(
            obs_ffts,
            ref_ffts,
            du,
            dv,
            ang,
            config=run_cfg,
            device=dev,
            inputs_are_fft=True,
        )
    finally:
        if owns_device and dev is not None:
            import ttnn

            ttnn.close_device(dev)

    opt_cols = list(o_block.columns) if o_block else [
        "_rlnOpticsGroup",
        "_rlnOpticsGroupName",
        "_rlnImagePixelSize",
        "_rlnImageSize",
        "_rlnVoltage",
        "_rlnSphericalAberration",
        "_rlnAmplitudeContrast",
    ]
    if not o_block:
        opt_row.setdefault("_rlnOpticsGroup", 1)
        opt_row.setdefault("_rlnOpticsGroupName", "opticsGroup1")
        opt_row.setdefault("_rlnImagePixelSize", pixel_size_a)
        opt_row.setdefault("_rlnImageSize", box)
        opt_row.setdefault("_rlnVoltage", voltage_kv)
        opt_row.setdefault("_rlnSphericalAberration", cs_mm)
        opt_row.setdefault("_rlnAmplitudeContrast", amp_contrast)

    extra_opt = {
        "_rlnBeamTiltX": float(result.beam_tilt_mrad[0]),
        "_rlnBeamTiltY": float(result.beam_tilt_mrad[1]),
        "_rlnOddZernike": "[" + ",".join(f"{v:.6f}" for v in result.odd_zernike) + "]",
        "_rlnEvenZernike": "[" + ",".join(f"{v:.6f}" for v in result.even_zernike) + "]",
        "_rlnMagMatrix00": float(result.mag_matrix[0, 0]),
        "_rlnMagMatrix01": float(result.mag_matrix[0, 1]),
        "_rlnMagMatrix10": float(result.mag_matrix[1, 0]),
        "_rlnMagMatrix11": float(result.mag_matrix[1, 1]),
    }
    for col, val in extra_opt.items():
        if col not in opt_cols:
            opt_cols.append(col)
        opt_row[col] = val

    out_optics = StarBlock(name="optics", columns=opt_cols, rows=[opt_row])

    p_cols = list(p_block.columns)
    for col in ("_rlnDefocusU", "_rlnDefocusV"):
        if col not in p_cols:
            p_cols.append(col)
    out_p_rows = []
    for idx, row in enumerate(p_block.rows):
        nr = dict(row)
        nr["_rlnDefocusU"] = float(result.defocus_u[idx])
        nr["_rlnDefocusV"] = float(result.defocus_v[idx])
        out_p_rows.append(nr)
    out_particles = StarBlock(name="particles", columns=p_cols, rows=out_p_rows)

    out_star = out_path / "particles_ctf_refine.star"
    write_star(out_star, [out_optics, out_particles])
    result.output_star = str(out_star)
    return result
