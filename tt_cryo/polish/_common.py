"""Shared cryo-EM physics, Zernike optics, and Blackhole batched Fourier primitives."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from ..primitives.device import aiclk as _read_aiclk
from ..primitives.fft2d_fp32 import FFT2DFP32, _dft_matrix
from ._fast_host import f32_to_bf16_u16_fast


def sample_aiclk(chip: int) -> int | None:
    """Read Blackhole AI clock in MHz, returning None if sysfs is unavailable."""
    try:
        return int(_read_aiclk(chip))
    except (OSError, ValueError):
        return None


def electron_wavelength_angstrom(voltage_kv: float) -> float:
    """Relativistic de Broglie electron wavelength in Angstroms (RELION convention)."""
    volts = float(voltage_kv) * 1000.0
    return 12.2639 / math.sqrt(volts + 0.97845e-6 * volts * volts)


def padded_fft_box(box: int) -> int:
    """Return the smallest even multiple of 32 >= box (128->128, 192->192, 256->256, 360->384)."""
    if box <= 0:
        raise ValueError(f"box must be positive, got {box}")
    n = ((int(box) + 31) // 32) * 32
    if (n // 2) % 32 != 0:
        # Ensure N//2 is also a multiple of 32 so central [c-32, c+32) slices are tile-aligned
        n = ((n + 63) // 64) * 64
    return max(n, 64)


def rfft2_freq_grid(box: int, pixel_size_a: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(kx, ky, k2)`` in 1/Angstrom for an ``rfft2`` grid of shape ``(box, box//2+1)``."""
    ky_1d = np.fft.fftfreq(box, d=pixel_size_a).astype(np.float64)
    kx_1d = np.fft.rfftfreq(box, d=pixel_size_a).astype(np.float64)
    ky, kx = np.meshgrid(ky_1d, kx_1d, indexing="ij")
    k2 = kx * kx + ky * ky
    return kx, ky, k2


def fft2_freq_grid(box: int, pixel_size_a: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(kx, ky, k2)`` in 1/Angstrom for a full ``fft2`` grid of shape ``(box, box)``."""
    k_1d = np.fft.fftfreq(box, d=pixel_size_a).astype(np.float64)
    ky, kx = np.meshgrid(k_1d, k_1d, indexing="ij")
    k2 = kx * kx + ky * ky
    return kx, ky, k2


def odd_zernike_basis(kx: np.ndarray, ky: np.ndarray, k_scale: float) -> np.ndarray:
    """Evaluate the 6 RELION odd Zernike polynomials (n=1, 3) on ``(kx, ky)``.

    Order matches RELION ``rlnOddZernike``:
    ``[Z_1^-1, Z_1^1, Z_3^-3, Z_3^-1, Z_3^1, Z_3^3]``.
    Returns shape ``(6, *kx.shape)`` in float64.
    """
    x = np.asarray(kx, dtype=np.float64) / float(k_scale)
    y = np.asarray(ky, dtype=np.float64) / float(k_scale)
    r2 = x * x + y * y
    return np.stack(
        [
            y,                             # Z_1^-1
            x,                             # Z_1^1
            3.0 * x * x * y - y * y * y,   # Z_3^-3 (trefoil y)
            (3.0 * r2 - 2.0) * y,          # Z_3^-1 (axial coma y)
            (3.0 * r2 - 2.0) * x,          # Z_3^1  (axial coma x)
            x * x * x - 3.0 * x * y * y,   # Z_3^3  (trefoil x)
        ],
        axis=0,
    )


def even_zernike_basis(kx: np.ndarray, ky: np.ndarray, k_scale: float) -> np.ndarray:
    """Evaluate the 9 RELION even Zernike polynomials (n=0, 2, 4) on ``(kx, ky)``.

    Order matches RELION ``rlnEvenZernike``:
    ``[Z_0^0, Z_2^-2, Z_2^0, Z_2^2, Z_4^-4, Z_4^-2, Z_4^0, Z_4^2, Z_4^4]``.
    Returns shape ``(9, *kx.shape)`` in float64.
    """
    x = np.asarray(kx, dtype=np.float64) / float(k_scale)
    y = np.asarray(ky, dtype=np.float64) / float(k_scale)
    r2 = x * x + y * y
    r4 = r2 * r2
    x2 = x * x
    y2 = y * y
    return np.stack(
        [
            np.ones_like(x),                                      # Z_0^0
            2.0 * x * y,                                          # Z_2^-2
            2.0 * r2 - 1.0,                                       # Z_2^0
            x2 - y2,                                              # Z_2^2
            4.0 * x * y * (x2 - y2),                              # Z_4^-4 (tetrafoil sin)
            (4.0 * r2 - 3.0) * (2.0 * x * y),                     # Z_4^-2
            6.0 * r4 - 6.0 * r2 + 1.0,                            # Z_4^0  (Cs / spherical)
            (4.0 * r2 - 3.0) * (x2 - y2),                         # Z_4^2
            x2 * x2 - 6.0 * x2 * y2 + y2 * y2,                    # Z_4^4  (tetrafoil cos)
        ],
        axis=0,
    )


def beam_tilt_to_odd_zernike(
    bx_mrad: float,
    by_mrad: float,
    *,
    voltage_kv: float,
    cs_mm: float,
    k_scale: float,
) -> np.ndarray:
    """Convert beam tilt ``(bx, by)`` in mrad to the 6-element odd Zernike vector.

    Beam tilt induces cubic phase ``2 * pi * Cs * lambda^2 * (bx*kx + by*ky) * k^2``.
    Since ``x * r^2 = (1/3) * (Z_3^1 + 2 * Z_1^1)``, the mapping is exact.
    """
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    pref = 2.0 * math.pi * cs_a * (lam * lam) * (float(k_scale) ** 3) * 1.0e-3
    cx = pref * float(bx_mrad)
    cy = pref * float(by_mrad)
    return np.array(
        [
            (2.0 / 3.0) * cy,  # Z_1^-1
            (2.0 / 3.0) * cx,  # Z_1^1
            0.0,               # Z_3^-3
            (1.0 / 3.0) * cy,  # Z_3^-1
            (1.0 / 3.0) * cx,  # Z_3^1
            0.0,               # Z_3^3
        ],
        dtype=np.float64,
    )


def odd_zernike_to_beam_tilt(
    odd_coeffs: np.ndarray,
    *,
    voltage_kv: float,
    cs_mm: float,
    k_scale: float,
) -> tuple[float, float]:
    """Extract beam tilt ``(bx_mrad, by_mrad)`` from the ``Z_3^1`` and ``Z_3^-1`` odd Zernike terms."""
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    pref = 2.0 * math.pi * cs_a * (lam * lam) * (float(k_scale) ** 3) * 1.0e-3
    if abs(pref) < 1e-30:
        return 0.0, 0.0
    c = np.asarray(odd_coeffs, dtype=np.float64)
    bx_mrad = float(3.0 * c[4] / pref)
    by_mrad = float(3.0 * c[3] / pref)
    return bx_mrad, by_mrad


def eval_ctf_phase_2d(
    kx: np.ndarray,
    ky: np.ndarray,
    *,
    defocus_u: np.ndarray | float,
    defocus_v: np.ndarray | float,
    defocus_angle_deg: np.ndarray | float,
    voltage_kv: float,
    cs_mm: float,
    even_zernike: np.ndarray | None = None,
    k_scale: float | None = None,
) -> np.ndarray:
    """Evaluate symmetric CTF aberration phase ``chi(k)`` in radians (float64).

    Supports scalar defocus (returns ``(H, W)``) or 1D array of ``P`` particles (returns ``(P, H, W)``).
    """
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    du = np.asarray(defocus_u, dtype=np.float64)
    dv = np.asarray(defocus_v, dtype=np.float64)
    ang = np.deg2rad(np.asarray(defocus_angle_deg, dtype=np.float64))

    batched = du.ndim > 0
    if batched:
        du = du[:, None, None]
        dv = dv[:, None, None]
        ca = np.cos(ang)[:, None, None]
        sa = np.sin(ang)[:, None, None]
        kx_b = kx[None, :, :]
        ky_b = ky[None, :, :]
    else:
        ca = np.cos(ang)
        sa = np.sin(ang)
        kx_b = kx
        ky_b = ky

    ku = kx_b * ca + ky_b * sa
    kv = -kx_b * sa + ky_b * ca
    k2 = kx_b * kx_b + ky_b * ky_b
    chi = math.pi * lam * (du * ku * ku + dv * kv * kv) - 0.5 * math.pi * cs_a * (lam ** 3) * (k2 * k2)
    if even_zernike is not None:
        ks = float(k_scale) if k_scale is not None else float(np.max(np.abs(kx)))
        basis = even_zernike_basis(kx, ky, ks)
        even_phase = np.tensordot(np.asarray(even_zernike, dtype=np.float64), basis, axes=([0], [0]))
        chi = chi + (even_phase[None, :, :] if batched else even_phase)
    return chi


def eval_ctf_2d(
    kx: np.ndarray,
    ky: np.ndarray,
    *,
    defocus_u: np.ndarray | float,
    defocus_v: np.ndarray | float,
    defocus_angle_deg: np.ndarray | float,
    voltage_kv: float,
    cs_mm: float,
    amp_contrast: float = 0.1,
    even_zernike: np.ndarray | None = None,
    k_scale: float | None = None,
) -> np.ndarray:
    """Evaluate real-valued 2D CTF ``-sin(chi + arcsin(Q0))`` in float64."""
    chi = eval_ctf_phase_2d(
        kx,
        ky,
        defocus_u=defocus_u,
        defocus_v=defocus_v,
        defocus_angle_deg=defocus_angle_deg,
        voltage_kv=voltage_kv,
        cs_mm=cs_mm,
        even_zernike=even_zernike,
        k_scale=k_scale,
    )
    phi0 = math.asin(float(np.clip(amp_contrast, 0.0, 1.0)))
    return -np.sin(chi + phi0)


def relion_euler_matrix(rot_deg: float, tilt_deg: float, psi_deg: float) -> np.ndarray:
    """RELION ZYZ Euler rotation matrix ``R = Rz(psi) @ Ry(tilt) @ Rz(rot)``."""
    r = math.radians(rot_deg)
    t = math.radians(tilt_deg)
    p = math.radians(psi_deg)
    cr, sr = math.cos(r), math.sin(r)
    ct, st = math.cos(t), math.sin(t)
    cp, sp = math.cos(p), math.sin(p)
    rz_p = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry_t = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], dtype=np.float64)
    rz_r = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_p @ ry_t @ rz_r


def project_volume_central_slice(
    vol_fft_shifted: np.ndarray,
    rot_deg: float,
    tilt_deg: float,
    psi_deg: float,
) -> np.ndarray:
    """Extract a 2D central Fourier slice ``(box, box//2+1)`` from a 3D shifted FFT volume."""
    n = vol_fft_shifted.shape[0]
    half = n // 2
    ky_1d = np.fft.fftfreq(n) * n
    kx_1d = np.fft.rfftfreq(n) * n
    ky, kx = np.meshgrid(ky_1d, kx_1d, indexing="ij")
    kz = np.zeros_like(kx)
    rot_m = relion_euler_matrix(rot_deg, tilt_deg, psi_deg)
    # Central slice in 3D Fourier space: k_3d = R^T @ [kx, ky, 0]^T
    rt = rot_m.T
    gx = rt[0, 0] * kx + rt[0, 1] * ky + rt[0, 2] * kz + half
    gy = rt[1, 0] * kx + rt[1, 1] * ky + rt[1, 2] * kz + half
    gz = rt[2, 0] * kx + rt[2, 1] * ky + rt[2, 2] * kz + half
    coords = np.stack([gz.ravel(), gy.ravel(), gx.ravel()], axis=0)
    re = map_coordinates(vol_fft_shifted.real, coords, order=1, mode="constant", cval=0.0)
    im = map_coordinates(vol_fft_shifted.imag, coords, order=1, mode="constant", cval=0.0)
    return (re + 1j * im).reshape(kx.shape)


def grant_grigorieff_dose_weights(
    n_frames: int,
    dose_per_frame: float,
    k2: np.ndarray,
    *,
    a: float = 0.245,
    b: float = -1.665,
    c: float = 2.81,
) -> np.ndarray:
    """Grant & Grigorieff (2015) per-frame frequency-dependent dose weights ``(F, *k2.shape)``."""
    k = np.sqrt(np.maximum(k2, 1e-12))
    ne = a * np.power(k, b) + c
    doses = (np.arange(1, n_frames + 1, dtype=np.float64)) * float(dose_per_frame)
    # Exposure weighting: exp(-dose / (2 * Ne))
    raw = np.exp(-doses[:, None, None] / (2.0 * ne[None, :, :]))
    raw[:, k2 < 1e-12] = 1.0
    denom = np.sqrt(np.maximum(np.sum(raw * raw, axis=0, keepdims=True), 1e-12))
    return raw / denom


def quadratic_subpixel_peak_batch(patches: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sub-pixel ``(dx, dy)`` peaks and peak curvature from centered ``(B, W, W)`` patches.

    Zero-shift is at ``(W // 2, W // 2)``.
    Returns ``(dx, dy, peak_val)`` of shape ``(B,)`` in float64.
    """
    p = np.asarray(patches)
    b, h, w = p.shape
    cy, cx = h // 2, w // 2
    flat = p.reshape(b, h * w)
    idx = np.argmax(flat, axis=1)
    py = idx // w
    px = idx % w
    bi = np.arange(b)
    v0 = p[bi, py, px].astype(np.float64)

    py_m = np.clip(py - 1, 0, h - 1)
    py_p = np.clip(py + 1, 0, h - 1)
    px_m = np.clip(px - 1, 0, w - 1)
    px_p = np.clip(px + 1, 0, w - 1)

    vym = p[bi, py_m, px].astype(np.float64)
    vyp = p[bi, py_p, px].astype(np.float64)
    vxm = p[bi, py, px_m].astype(np.float64)
    vxp = p[bi, py, px_p].astype(np.float64)

    denom_y = vym - 2.0 * v0 + vyp
    denom_x = vxm - 2.0 * v0 + vxp
    sub_y = np.where((py > 0) & (py < h - 1) & (np.abs(denom_y) > 1e-12), 0.5 * (vym - vyp) / np.where(np.abs(denom_y) > 1e-12, denom_y, 1.0), 0.0)
    sub_x = np.where((px > 0) & (px < w - 1) & (np.abs(denom_x) > 1e-12), 0.5 * (vxm - vxp) / np.where(np.abs(denom_x) > 1e-12, denom_x, 1.0), 0.0)
    sub_y = np.clip(sub_y, -0.5, 0.5)
    sub_x = np.clip(sub_x, -0.5, 0.5)

    dx = (px - cx) + sub_x
    dy = (py - cy) + sub_y
    return dx, dy, v0


class BlackholeFourierEngine:
    """Device-resident batched 2D FFT and cross-correlation engine for Blackhole and CPU.

    Uses ``FFT2DFP32`` (with direct tile-aligned 1-stage DFT matmul for N <= 512)
    and fixed-shape batching so ``ttnn`` compiles kernels once and hits the program
    cache on every chunk.
    """

    def __init__(
        self,
        device: Any = None,
        *,
        precision: str = "fast",
        chip: int = 0,
    ) -> None:
        self.device = device
        self.precision = precision
        self.chip = int(chip)
        self._fft = FFT2DFP32(device=device, precision=precision) if device is not None else None
        self._ttnn: Any = None
        self._torch: Any = None
        self._compute_cfg: Any = None
        self._dft_cache: dict[tuple[int, bool], tuple[Any, Any, Any]] = {}
        self._rfft_row_cache: dict[int, tuple[Any, int]] = {}
        self._ifft_patch_cache: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
        self._irfft_half_cache: dict[int, tuple[Any, Any, Any]] = {}
        self.aiclk_samples_mhz: list[int] = []

        if device is not None:
            import torch
            import ttnn

            self._ttnn = ttnn
            self._torch = torch
            self._compute_cfg = ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )

    def record_aiclk(self) -> int | None:
        if self.device is None:
            return None
        clk = sample_aiclk(self.chip)
        if clk is not None:
            self.aiclk_samples_mhz.append(clk)
        return clk

    def _upload_tile_fp32(self, arr: np.ndarray) -> Any:
        """Upload contiguous float32 array to device TILE_LAYOUT, using device tilize for large aligned buffers."""
        ttnn, torch = self._ttnn, self._torch
        a = np.ascontiguousarray(arr, dtype=np.float32)
        t = torch.from_numpy(a)
        if a.ndim >= 2 and a.size >= 65536 and (a.shape[-2] % 32 == 0) and (a.shape[-1] % 32 == 0):
            x_rm = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            x_tile = ttnn.tilize(x_rm)
            ttnn.deallocate(x_rm)
            return x_tile
        return ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _upload_tile_real_input(self, arr: np.ndarray) -> Any:
        """Upload real image batch to device FP32 TILE_LAYOUT; halves PCIe via BF16 wire in fast mode."""
        ttnn, torch = self._ttnn, self._torch
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if (
            self.precision != "fp32"
            and a.ndim >= 2
            and a.size >= 262144
            and (a.shape[-2] % 32 == 0)
            and (a.shape[-1] % 32 == 0)
        ):
            u16 = f32_to_bf16_u16_fast(a)
            if u16 is not None:
                t_bf16 = torch.from_numpy(u16).view(torch.bfloat16)
            else:
                t_bf16 = torch.from_numpy(a).to(torch.bfloat16).contiguous()
            x_rm = ttnn.from_torch(t_bf16, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            x_tile = ttnn.tilize(x_rm)
            ttnn.deallocate(x_rm)
            x_f32 = ttnn.typecast(x_tile, ttnn.float32)
            ttnn.deallocate(x_tile)
            return x_f32
        return self._upload_tile_fp32(a)

    def _download_fp32(self, tt_tensor: Any) -> np.ndarray:
        """Read device TILE_LAYOUT float32 tensor to host numpy, using device untilize for large tensors."""
        ttnn, torch = self._ttnn, self._torch
        shape = tuple(int(d) for d in tt_tensor.shape)
        numel = 1
        for d in shape:
            numel *= d
        if len(shape) >= 2 and numel >= 65536 and (shape[-2] % 32 == 0) and (shape[-1] % 32 == 0):
            u = ttnn.untilize(tt_tensor)
            out = ttnn.to_torch(u).to(torch.float32).numpy()
            ttnn.deallocate(u)
            return out
        return ttnn.to_torch(tt_tensor).to(torch.float32).numpy()

    @staticmethod
    def half_width_pad(n: int) -> int:
        w_half = n // 2 + 1
        return ((w_half + 31) // 32) * 32

    def _get_dft_1d(self, n: int, inverse: bool) -> tuple[Any, Any, Any]:
        """Cached ``(F_r, F_i, F_ri)`` device tensors for direct 1-stage DFT matmul (N <= 512)."""
        key = (n, inverse)
        cached = self._dft_cache.get(key)
        if cached is not None:
            return cached
        fr_np, fi_np = _dft_matrix(n, inverse=inverse)
        if inverse:
            scale = np.float32(1.0 / n)
            fr_np = fr_np * scale
            fi_np = fi_np * scale
        ttnn, torch = self._ttnn, self._torch
        fr = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(fr_np)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        fi = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(fi_np)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        fri = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(np.concatenate([fr_np, fi_np], axis=1))),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        self._dft_cache[key] = (fr, fi, fri)
        return fr, fi, fri

    def _get_rfft_row_1d(self, n: int) -> tuple[Any, int]:
        """Cached half-spectrum forward row DFT ``(N, 2 * W_pad)`` for real inputs."""
        cached = self._rfft_row_cache.get(n)
        if cached is not None:
            return cached
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)
        fr_np, fi_np = _dft_matrix(n, inverse=False)
        fr_h = np.zeros((n, w_pad), dtype=np.float32)
        fi_h = np.zeros((n, w_pad), dtype=np.float32)
        fr_h[:, :w_half] = fr_np[:, :w_half]
        fi_h[:, :w_half] = fi_np[:, :w_half]
        ttnn, torch = self._ttnn, self._torch
        fri_h = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(np.concatenate([fr_h, fi_h], axis=1))),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        self._rfft_row_cache[n] = (fri_h, w_pad)
        return fri_h, w_pad

    def _get_ifft_patch_1d(self, n: int, slice_size: int) -> tuple[Any, Any, Any]:
        """Cached cropped inverse DFT matrices for exact centered ``(slice_size, slice_size)`` patch.

        Input spectrum is Hermitian-weighted half-spectrum of width ``W_pad``.
        Returns ``(W_vx_ri [W_pad, 2*slice_size], W_uy_r [N, slice_size], W_uy_i [N, slice_size])``.
        """
        key = (n, slice_size)
        cached = self._ifft_patch_cache.get(key)
        if cached is not None:
            return cached
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)
        s_half = slice_size // 2
        shifts = (np.arange(-s_half, s_half, dtype=np.float64) % n)[None, :]  # (1, S)
        v_idx = np.arange(w_half, dtype=np.float64)[:, None]  # (W_h, 1)
        u_idx = np.arange(n, dtype=np.float64)[:, None]  # (N, 1)
        inv_n = 1.0 / float(n)

        ang_vx = (2.0 * math.pi * inv_n) * (v_idx @ shifts)
        w_vx_r = np.zeros((w_pad, slice_size), dtype=np.float32)
        w_vx_i = np.zeros((w_pad, slice_size), dtype=np.float32)
        w_vx_r[:w_half, :] = (inv_n * np.cos(ang_vx)).astype(np.float32)
        w_vx_i[:w_half, :] = (inv_n * np.sin(ang_vx)).astype(np.float32)

        ang_uy = (2.0 * math.pi * inv_n) * (u_idx @ shifts)
        w_uy_r = (inv_n * np.cos(ang_uy)).astype(np.float32)
        w_uy_i = (inv_n * np.sin(ang_uy)).astype(np.float32)

        ttnn, torch = self._ttnn, self._torch
        w_vx_ri_tt = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(np.concatenate([w_vx_r, w_vx_i], axis=1))),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        w_uy_r_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_uy_r)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        w_uy_i_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_uy_i)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        self._ifft_patch_cache[key] = (w_vx_ri_tt, w_uy_r_tt, w_uy_i_tt)
        return w_vx_ri_tt, w_uy_r_tt, w_uy_i_tt

    def _get_irfft_half_1d(self, n: int) -> tuple[Any, Any, Any]:
        """Cached inverse DFT matrices from un-weighted half-spectrum ``(N, W_pad)`` to real ``(N, N)``."""
        cached = self._irfft_half_cache.get(n)
        if cached is not None:
            return cached
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)
        x_idx = np.arange(n, dtype=np.float64)[None, :]
        v_idx = np.arange(w_half, dtype=np.float64)[:, None]
        u_idx = np.arange(n, dtype=np.float64)[:, None]
        inv_n = 1.0 / float(n)

        mult = np.full((w_half, 1), 2.0, dtype=np.float64)
        mult[0, 0] = 1.0
        if n % 2 == 0:
            mult[w_half - 1, 0] = 1.0

        ang_vx = (2.0 * math.pi * inv_n) * (v_idx @ x_idx)
        w_vx_r = np.zeros((w_pad, n), dtype=np.float32)
        w_vx_i = np.zeros((w_pad, n), dtype=np.float32)
        w_vx_r[:w_half, :] = (inv_n * mult * np.cos(ang_vx)).astype(np.float32)
        w_vx_i[:w_half, :] = (inv_n * mult * np.sin(ang_vx)).astype(np.float32)

        ang_uy = (2.0 * math.pi * inv_n) * (u_idx @ x_idx)
        w_uy_r = (inv_n * np.cos(ang_uy)).astype(np.float32)
        w_uy_i = (inv_n * np.sin(ang_uy)).astype(np.float32)

        ttnn, torch = self._ttnn, self._torch
        w_vx_ri_tt = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(np.concatenate([w_vx_r, w_vx_i], axis=1))),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        w_uy_r_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_uy_r)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        w_uy_i_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_uy_i)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        self._irfft_half_cache[n] = (w_vx_ri_tt, w_uy_r_tt, w_uy_i_tt)
        return w_vx_ri_tt, w_uy_r_tt, w_uy_i_tt

    def _fft1d_direct_tt(self, xr: Any, xi: Any | None, rows: int, n: int, inverse: bool) -> tuple[Any, Any]:
        """Direct tile-aligned 1D DFT ``(rows, n)`` -> ``(yr, yi)`` on Blackhole FPU."""
        ttnn = self._ttnn
        fr, fi, fri = self._get_dft_1d(n, inverse=inverse)
        if xi is None:
            out = ttnn.matmul(xr, fri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
            yr = ttnn.slice(out, [0, 0], [rows, n])
            yi = ttnn.slice(out, [0, n], [rows, 2 * n])
            ttnn.deallocate(out)
            return yr, yi
        ar = ttnn.matmul(xr, fri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ai = ttnn.matmul(xi, fri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        xr_fr = ttnn.slice(ar, [0, 0], [rows, n])
        xr_fi = ttnn.slice(ar, [0, n], [rows, 2 * n])
        xi_fr = ttnn.slice(ai, [0, 0], [rows, n])
        xi_fi = ttnn.slice(ai, [0, n], [rows, 2 * n])
        ttnn.deallocate(ar)
        ttnn.deallocate(ai)
        yr = ttnn.subtract(xr_fr, xi_fi)
        yi = ttnn.add(xr_fi, xi_fr)
        ttnn.deallocate(xr_fr)
        ttnn.deallocate(xr_fi)
        ttnn.deallocate(xi_fr)
        ttnn.deallocate(xi_fi)
        return yr, yi

    def _rfft2_batched_device(self, xr: Any, b: int, n: int) -> tuple[Any, Any]:
        """Batched half-spectrum 2D rfft of real ``(B, N, N)`` -> ``(yr_h, yi_h)`` of shape ``(B, N, W_pad)``."""
        ttnn = self._ttnn
        fri_h, w_pad = self._get_rfft_row_1d(n)
        xr_2d = ttnn.reshape(xr, (b * n, n))
        out0 = ttnn.matmul(xr_2d, fri_h, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        r0_2d = ttnn.slice(out0, [0, 0], [b * n, w_pad])
        i0_2d = ttnn.slice(out0, [0, w_pad], [b * n, 2 * w_pad])
        ttnn.deallocate(out0)

        r0_3d = ttnn.reshape(r0_2d, (b, n, w_pad))
        i0_3d = ttnn.reshape(i0_2d, (b, n, w_pad))
        r0t = ttnn.reshape(ttnn.permute(r0_3d, (0, 2, 1)), (b * w_pad, n))
        i0t = ttnn.reshape(ttnn.permute(i0_3d, (0, 2, 1)), (b * w_pad, n))
        ttnn.deallocate(r0_3d)
        ttnn.deallocate(i0_3d)

        r1t, i1t = self._fft1d_direct_tt(r0t, i0t, b * w_pad, n, inverse=False)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)

        yr = ttnn.permute(ttnn.reshape(r1t, (b, w_pad, n)), (0, 2, 1))
        yi = ttnn.permute(ttnn.reshape(i1t, (b, w_pad, n)), (0, 2, 1))
        ttnn.deallocate(r1t)
        ttnn.deallocate(i1t)
        return yr, yi

    def _ifft2_half_to_patch_device(
        self,
        pr_h: Any,
        pi_h: Any,
        b: int,
        n: int,
        slice_size: int,
    ) -> Any:
        """Exact centered ``(B, slice_size, slice_size)`` real IFFT2 from Hermitian-weighted half-spectrum."""
        ttnn = self._ttnn
        w_pad = self.half_width_pad(n)
        w_vx_ri, w_uy_r, w_uy_i = self._get_ifft_patch_1d(n, slice_size)

        pr_2d = ttnn.reshape(pr_h, (b * n, w_pad))
        pi_2d = ttnn.reshape(pi_h, (b * n, w_pad))
        ar = ttnn.matmul(pr_2d, w_vx_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ai = ttnn.matmul(pi_2d, w_vx_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)

        tr = ttnn.subtract(
            ttnn.slice(ar, [0, 0], [b * n, slice_size]),
            ttnn.slice(ai, [0, slice_size], [b * n, 2 * slice_size]),
        )
        ti = ttnn.add(
            ttnn.slice(ar, [0, slice_size], [b * n, 2 * slice_size]),
            ttnn.slice(ai, [0, 0], [b * n, slice_size]),
        )
        ttnn.deallocate(ar)
        ttnn.deallocate(ai)

        tr_t = ttnn.reshape(ttnn.permute(ttnn.reshape(tr, (b, n, slice_size)), (0, 2, 1)), (b * slice_size, n))
        ti_t = ttnn.reshape(ttnn.permute(ttnn.reshape(ti, (b, n, slice_size)), (0, 2, 1)), (b * slice_size, n))
        ttnn.deallocate(tr)
        ttnn.deallocate(ti)

        # Real part only: Re((tr + i*ti) * (W_uy_r + i*W_uy_i)) = tr @ W_uy_r - ti @ W_uy_i
        m_rr = ttnn.matmul(tr_t, w_uy_r, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        m_ii = ttnn.matmul(ti_t, w_uy_i, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ttnn.deallocate(tr_t)
        ttnn.deallocate(ti_t)
        cc_t = ttnn.subtract(m_rr, m_ii)
        ttnn.deallocate(m_rr)
        ttnn.deallocate(m_ii)
        cc = ttnn.permute(ttnn.reshape(cc_t, (b, slice_size, slice_size)), (0, 2, 1))
        ttnn.deallocate(cc_t)
        return cc

    def _irfft2_half_device(self, sr_h: Any, si_h: Any, b: int, n: int) -> Any:
        """Exact real 2D ``irfft2`` from half-spectrum ``(B, N, W_pad)`` -> ``(B, N, N)``."""
        ttnn = self._ttnn
        w_pad = self.half_width_pad(n)
        w_vx_ri, w_uy_r, w_uy_i = self._get_irfft_half_1d(n)

        sr_2d = ttnn.reshape(sr_h, (b * n, w_pad))
        si_2d = ttnn.reshape(si_h, (b * n, w_pad))
        ar = ttnn.matmul(sr_2d, w_vx_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ai = ttnn.matmul(si_2d, w_vx_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)

        tr = ttnn.subtract(
            ttnn.slice(ar, [0, 0], [b * n, n]),
            ttnn.slice(ai, [0, n], [b * n, 2 * n]),
        )
        ti = ttnn.add(
            ttnn.slice(ar, [0, n], [b * n, 2 * n]),
            ttnn.slice(ai, [0, 0], [b * n, n]),
        )
        ttnn.deallocate(ar)
        ttnn.deallocate(ai)

        tr_t = ttnn.reshape(ttnn.permute(ttnn.reshape(tr, (b, n, n)), (0, 2, 1)), (b * n, n))
        ti_t = ttnn.reshape(ttnn.permute(ttnn.reshape(ti, (b, n, n)), (0, 2, 1)), (b * n, n))
        ttnn.deallocate(tr)
        ttnn.deallocate(ti)

        m_rr = ttnn.matmul(tr_t, w_uy_r, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        m_ii = ttnn.matmul(ti_t, w_uy_i, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ttnn.deallocate(tr_t)
        ttnn.deallocate(ti_t)
        out_t = ttnn.subtract(m_rr, m_ii)
        ttnn.deallocate(m_rr)
        ttnn.deallocate(m_ii)
        out = ttnn.permute(ttnn.reshape(out_t, (b, n, n)), (0, 2, 1))
        ttnn.deallocate(out_t)
        return out

    def _fft2_batched_device(
        self,
        xr: Any,
        xi: Any | None,
        b: int,
        n: int,
        *,
        inverse: bool = False,
    ) -> tuple[Any, Any]:
        """Batched 2D FFT on device-resident ``(B, N, N)`` tensor (N divisible by 32)."""
        ttnn = self._ttnn
        if n <= 256 and self.precision == "fp32" and self._fft is not None:
            return self._fft.fft2_device_batched(xr, xi, b, n, n, inverse=inverse)
        # Direct 1-stage DFT matmul for N <= 512 (covers 128, 192, 256, 384 cleanly)
        xr_2d = ttnn.reshape(xr, (b * n, n))
        xi_2d = ttnn.reshape(xi, (b * n, n)) if xi is not None else None
        r0_2d, i0_2d = self._fft1d_direct_tt(xr_2d, xi_2d, b * n, n, inverse=inverse)
        r0_3d = ttnn.reshape(r0_2d, (b, n, n))
        i0_3d = ttnn.reshape(i0_2d, (b, n, n))
        r0t = ttnn.reshape(ttnn.permute(r0_3d, (0, 2, 1)), (b * n, n))
        i0t = ttnn.reshape(ttnn.permute(i0_3d, (0, 2, 1)), (b * n, n))
        ttnn.deallocate(r0_3d)
        ttnn.deallocate(i0_3d)
        r1t, i1t = self._fft1d_direct_tt(r0t, i0t, b * n, n, inverse=inverse)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)
        yr = ttnn.permute(ttnn.reshape(r1t, (b, n, n)), (0, 2, 1))
        yi = ttnn.permute(ttnn.reshape(i1t, (b, n, n)), (0, 2, 1))
        ttnn.deallocate(r1t)
        ttnn.deallocate(i1t)
        return yr, yi

    def _chunk_size(self, n: int) -> int:
        if n <= 128:
            return 160
        if n <= 192:
            return 96
        if n <= 256:
            return 80
        return 32

    def batched_rfft2(self, images: np.ndarray) -> np.ndarray:
        """Compute batched 2D rfft2 of real ``(B, H, W)`` images -> ``complex64 (B, H, W//2+1)``."""
        arr = np.asarray(images, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (B, H, W) array, got shape {arr.shape}")
        b, h, w = arr.shape
        if self.device is None or h != w:
            return np.fft.rfft2(arr).astype(np.complex64, copy=False)

        n = padded_fft_box(h)
        if n != h:
            # Non-32-aligned sizes (e.g. 360) use exact host rfft2 for unpadded spectrum
            return np.fft.rfft2(arr).astype(np.complex64, copy=False)

        ttnn, torch = self._ttnn, self._torch
        chunk = self._chunk_size(n)
        w_half = n // 2 + 1
        out = np.empty((b, n, w_half), dtype=np.complex64)
        for i0 in range(0, b, chunk):
            sub = arr[i0 : i0 + chunk]
            cb = sub.shape[0]
            if cb < chunk:
                pad = np.zeros((chunk, n, n), dtype=np.float32)
                pad[:cb] = sub
                sub_in = pad
            else:
                sub_in = np.ascontiguousarray(sub)
            xr = ttnn.from_torch(torch.from_numpy(sub_in), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            yr_h, yi_h = self._rfft2_batched_device(xr, chunk, n)
            ttnn.deallocate(xr)
            self.record_aiclk()
            hr = ttnn.to_torch(yr_h).to(torch.float32).numpy()[:cb, :, :w_half]
            hi = ttnn.to_torch(yi_h).to(torch.float32).numpy()[:cb, :, :w_half]
            ttnn.deallocate(yr_h)
            ttnn.deallocate(yi_h)
            out[i0 : i0 + cb].real = hr
            out[i0 : i0 + cb].imag = hi
        return out

    def batched_xcorr_patches(
        self,
        frames: np.ndarray,
        ref_specs_full: np.ndarray,
        *,
        patch_size: int = 64,
    ) -> np.ndarray:
        """Compute centered 2D cross-correlation patches ``(B, P, P)`` for ``(B, H, W)`` frames.

        ``ref_specs_full`` has shape ``(B, N_fft, N_fft)`` (or ``(1, N_fft, N_fft)``) and
        already contains ``conj(FFT2(ref_padded)) * weight * (-1)^(kx+ky)`` so that zero
        shift lands at ``(N_fft // 2, N_fft // 2)`` and only a centered ``64x64`` slice
        crosses PCIe.
        """
        arr = np.asarray(frames, dtype=np.float32)
        b, h, w = arr.shape
        n = padded_fft_box(max(h, w))
        half = n // 2
        p_half = patch_size // 2
        if patch_size > n:
            raise ValueError(f"patch_size={patch_size} exceeds padded FFT box {n}")

        if self.device is None:
            if h != n or w != n:
                padded = np.zeros((b, n, n), dtype=np.float64)
                padded[:, :h, :w] = arr
            else:
                padded = arr.astype(np.float64, copy=False)
            f_mov = np.fft.fft2(padded, axes=(-2, -1))
            prod = f_mov * ref_specs_full
            surf = np.fft.ifft2(prod, axes=(-2, -1)).real
            return surf[:, half - p_half : half + p_half, half - p_half : half + p_half].astype(np.float64)

        ttnn, torch = self._ttnn, self._torch
        chunk = self._chunk_size(n)
        slice_size = max(64, ((patch_size + 31) // 32) * 32)
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)

        # Undo checkerboard from ref_specs_full and apply Hermitian multiplicity on half-spectrum
        idx_y = np.arange(n)[:, None]
        idx_x = np.arange(w_half)[None, :]
        checker_h = (((idx_y + idx_x) % 2) * (-2.0) + 1.0).astype(np.float32)
        mult_h = np.full((1, w_half), 2.0, dtype=np.float32)
        mult_h[0, 0] = 1.0
        if n % 2 == 0:
            mult_h[0, w_half - 1] = 1.0
        scale_h = checker_h * mult_h

        out = np.empty((b, patch_size, patch_size), dtype=np.float32)
        for i0 in range(0, b, chunk):
            cb = min(chunk, b - i0)
            sub = arr[i0 : i0 + cb]
            if cb == chunk and h == n and w == n:
                buf = np.ascontiguousarray(sub, dtype=np.float32)
            else:
                buf = np.zeros((chunk, n, n), dtype=np.float32)
                buf[:cb, :h, :w] = sub

            ref_r = np.zeros((chunk, n, w_pad), dtype=np.float32)
            ref_i = np.zeros((chunk, n, w_pad), dtype=np.float32)
            if ref_specs_full.shape[0] == 1:
                rh = ref_specs_full[0, :, :w_half]
                ref_r[:, :, :w_half] = rh.real * scale_h
                ref_i[:, :, :w_half] = rh.imag * scale_h
            else:
                rh = ref_specs_full[i0 : i0 + cb, :, :w_half]
                ref_r[:cb, :, :w_half] = rh.real * scale_h[None, :, :]
                ref_i[:cb, :, :w_half] = rh.imag * scale_h[None, :, :]

            xr = ttnn.from_torch(torch.from_numpy(buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            fr, fi = self._rfft2_batched_device(xr, chunk, n)
            ttnn.deallocate(xr)

            rr = ttnn.from_torch(torch.from_numpy(ref_r), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            ri = ttnn.from_torch(torch.from_numpy(ref_i), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)

            pr = ttnn.subtract(ttnn.multiply(fr, rr), ttnn.multiply(fi, ri))
            pi = ttnn.add(ttnn.multiply(fr, ri), ttnn.multiply(fi, rr))
            ttnn.deallocate(fr)
            ttnn.deallocate(fi)
            ttnn.deallocate(rr)
            ttnn.deallocate(ri)

            cc_patch = self._ifft2_half_to_patch_device(pr, pi, chunk, n, slice_size)
            ttnn.deallocate(pr)
            ttnn.deallocate(pi)
            self.record_aiclk()

            host_patch = ttnn.to_torch(cc_patch).to(torch.float32).numpy()[:cb]
            ttnn.deallocate(cc_patch)

            if slice_size != patch_size:
                off = (slice_size - patch_size) // 2
                host_patch = host_patch[:, off : off + patch_size, off : off + patch_size]
            out[i0 : i0 + cb] = host_patch

        return out

    def prepare_ref_specs_half_for_xcorr(
        self,
        refs_real: np.ndarray,
        *,
        bfactor: float = 0.0,
        highpass_px: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build Hermitian-weighted half-spectrum ``(P, N, W_pad)`` reference spectra for xcorr.

        Returns ``(ref_xcorr_r, ref_xcorr_i, ref_rfft)`` where ``ref_rfft`` is the unweighted
        ``(P, N, N//2+1)`` complex64 half-spectrum (reused in B-factor estimation).
        """
        arr = np.asarray(refs_real, dtype=np.float32)
        p, h, w = arr.shape
        n = padded_fft_box(max(h, w))
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)

        if h != n or w != n:
            padded = np.zeros((p, n, n), dtype=np.float32)
            padded[:, :h, :w] = arr
            f_ref_h = np.fft.rfft2(padded.astype(np.float64), axes=(-2, -1))
        elif self.device is not None:
            f_ref_h = self.batched_rfft2(arr)
        else:
            f_ref_h = np.fft.rfft2(arr.astype(np.float64), axes=(-2, -1))

        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        k2 = fx * fx + fy * fy
        weight = np.ones((n, w_half), dtype=np.float64)
        weight[0, 0] = 0.0
        if highpass_px > 0.0:
            k_min = float(highpass_px) / float(n)
            weight[k2 < k_min * k_min] = 0.0
        if bfactor > 0.0:
            weight *= np.exp(-0.25 * float(bfactor) * k2)
        mult = np.full((1, w_half), 2.0, dtype=np.float64)
        mult[0, 0] = 1.0
        if n % 2 == 0:
            mult[0, w_half - 1] = 1.0
        wm = (weight * mult).astype(np.float32)

        ref_r = np.zeros((p, n, w_pad), dtype=np.float32)
        ref_i = np.zeros((p, n, w_pad), dtype=np.float32)
        ref_r[:, :, :w_half] = f_ref_h.real.astype(np.float32, copy=False) * wm[None, :, :]
        ref_i[:, :, :w_half] = (-f_ref_h.imag.astype(np.float32, copy=False)) * wm[None, :, :]
        return ref_r, ref_i, f_ref_h.astype(np.complex64, copy=False)

    def polish_xcorr_resident_tt(
        self,
        frames: np.ndarray,
        refs_real: np.ndarray,
        *,
        bfactor: float = 0.0,
        highpass_px: float = 2.0,
        patch_size: int = 64,
        keep_resident: bool = True,
    ) -> tuple[np.ndarray, list[tuple[int, int, Any, Any]], np.ndarray]:
        """Single-pass Blackhole xcorr that uploads each particle ref ONCE and caches frame half-spectra in DRAM.

        Returns ``(cc_patches [P, F, patch, patch], resident_chunks, ref_rfft [P, N, W_h])``.
        Caller MUST deallocate tensors in ``resident_chunks`` (or pass them to ``polish_reextract_resident_tt``).
        """
        ttnn, torch = self._ttnn, self._torch
        arr = np.asarray(frames, dtype=np.float32)
        n_part, n_frames, h, w = arr.shape
        n = padded_fft_box(max(h, w))
        w_pad = self.half_width_pad(n)
        slice_size = max(64, ((patch_size + 31) // 32) * 32)

        ref_r_all, ref_i_all, ref_rfft = self.prepare_ref_specs_half_for_xcorr(
            refs_real,
            bfactor=bfactor,
            highpass_px=highpass_px,
        )

        # Larger particle chunks amortize dispatch, H2D, and dim=0 reduction overhead on Blackhole
        if n <= 128:
            p_chunk = max(1, min(n_part, 16))
        elif n <= 256:
            p_chunk = max(1, min(n_part, 16))
        else:
            p_chunk = max(1, min(n_part, 2))

        # Keep frame half-spectra resident in Blackhole DRAM if <= 4 GB and box is unpadded
        est_bytes = n_part * n_frames * n * w_pad * 8
        can_keep = bool(keep_resident and h == n and w == n and est_bytes <= 4 * 1024 * 1024 * 1024)

        cc_patches = np.empty((n_part, n_frames, patch_size, patch_size), dtype=np.float32)
        resident_chunks: list[tuple[int, int, Any, Any]] = []
        pending_cc: list[tuple[int, int, Any]] = []

        try:
            for chunk_idx, p0 in enumerate(range(0, n_part, p_chunk)):
                p1 = min(n_part, p0 + p_chunk)
                cp = p1 - p0
                b_fixed = p_chunk * n_frames
                if cp == p_chunk and h == n and w == n:
                    buf = np.ascontiguousarray(arr[p0:p1].reshape(b_fixed, n, n))
                    rr_np = np.ascontiguousarray(ref_r_all[p0:p1, None, :, :])
                    ri_np = np.ascontiguousarray(ref_i_all[p0:p1, None, :, :])
                else:
                    buf = np.zeros((b_fixed, n, n), dtype=np.float32)
                    buf[: cp * n_frames, :h, :w] = arr[p0:p1].reshape(cp * n_frames, h, w)
                    rr_np = np.zeros((p_chunk, 1, n, w_pad), dtype=np.float32)
                    ri_np = np.zeros((p_chunk, 1, n, w_pad), dtype=np.float32)
                    rr_np[:cp, 0] = ref_r_all[p0:p1]
                    ri_np[:cp, 0] = ref_i_all[p0:p1]

                xr = self._upload_tile_real_input(buf)
                fr_3d, fi_3d = self._rfft2_batched_device(xr, b_fixed, n)
                ttnn.deallocate(xr)

                fr_4d = ttnn.reshape(fr_3d, (p_chunk, n_frames, n, w_pad))
                fi_4d = ttnn.reshape(fi_3d, (p_chunk, n_frames, n, w_pad))

                rr_4d = self._upload_tile_fp32(rr_np)
                ri_4d = self._upload_tile_fp32(ri_np)

                pr_4d = ttnn.subtract(ttnn.multiply(fr_4d, rr_4d), ttnn.multiply(fi_4d, ri_4d))
                pi_4d = ttnn.add(ttnn.multiply(fr_4d, ri_4d), ttnn.multiply(fi_4d, rr_4d))
                ttnn.deallocate(rr_4d)
                ttnn.deallocate(ri_4d)

                if can_keep:
                    resident_chunks.append((p0, p1, fr_4d, fi_4d))
                else:
                    ttnn.deallocate(fr_4d)
                    ttnn.deallocate(fi_4d)

                cc_patch = self._ifft2_half_to_patch_device(pr_4d, pi_4d, b_fixed, n, slice_size)
                ttnn.deallocate(pr_4d)
                ttnn.deallocate(pi_4d)
                if chunk_idx % 4 == 0:
                    self.record_aiclk()
                pending_cc.append((p0, p1, cc_patch))

            self.record_aiclk()
            for p0, p1, cc_patch in pending_cc:
                cp = p1 - p0
                host_patch = self._download_fp32(cc_patch)[: cp * n_frames]
                ttnn.deallocate(cc_patch)
                if slice_size != patch_size:
                    off = (slice_size - patch_size) // 2
                    host_patch = host_patch[:, off : off + patch_size, off : off + patch_size]
                cc_patches[p0:p1] = host_patch.reshape(cp, n_frames, patch_size, patch_size)
            pending_cc.clear()
        except Exception:
            for _, _, cc_t in pending_cc:
                ttnn.deallocate(cc_t)
            for _, _, fr_t, fi_t in resident_chunks:
                ttnn.deallocate(fr_t)
                ttnn.deallocate(fi_t)
            raise

        return cc_patches, resident_chunks, ref_rfft

    def polish_reextract_resident_tt(
        self,
        resident_chunks: list[tuple[int, int, Any, Any]],
        ref_rfft: np.ndarray,
        trajectories_px: np.ndarray,
        dose_weights: np.ndarray,
        k2: np.ndarray,
        *,
        dose_per_frame: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """On-device separable phase-shift, dose-weighted sum, B-factor reduction, and batched irfft2."""
        ttnn, torch = self._ttnn, self._torch
        n_part, n_frames, _ = trajectories_px.shape
        n = ref_rfft.shape[1]
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)

        ky_1d = (2.0 * math.pi * np.fft.fftfreq(n)).astype(np.float32).reshape(1, 1, n, 1)
        kx_1d = np.zeros((1, 1, 1, w_pad), dtype=np.float32)
        kx_1d[0, 0, 0, :w_half] = (2.0 * math.pi * np.fft.rfftfreq(n)).astype(np.float32)
        ky_tt = ttnn.from_torch(torch.from_numpy(ky_1d), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        kx_tt = ttnn.from_torch(torch.from_numpy(kx_1d), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)

        dw_pad = np.zeros((1, n_frames, n, w_pad), dtype=np.float32)
        dw_pad[0, :, :, :w_half] = dose_weights.astype(np.float32, copy=False)
        dw_tt = self._upload_tile_fp32(dw_pad)

        polished = np.empty((n_part, n, n), dtype=np.float32)
        num_acc: Any = None
        pow_acc: Any = None
        sum_chunks: list[tuple[int, int, Any, Any]] = []

        try:
            for chunk_idx, (p0, p1, fr_4d, fi_4d) in enumerate(resident_chunks):
                cp = p1 - p0
                p_chunk = int(fr_4d.shape[0])
                try:
                    dx = np.zeros((p_chunk, n_frames, 1, 1), dtype=np.float32)
                    dy = np.zeros((p_chunk, n_frames, 1, 1), dtype=np.float32)
                    dx[:cp, :, 0, 0] = trajectories_px[p0:p1, :, 0].astype(np.float32)
                    dy[:cp, :, 0, 0] = trajectories_px[p0:p1, :, 1].astype(np.float32)

                    dx_tt = ttnn.from_torch(torch.from_numpy(dx), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
                    dy_tt = ttnn.from_torch(torch.from_numpy(dy), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
                    ang_y_tt = ttnn.multiply(dy_tt, ky_tt)
                    ang_x_tt = ttnn.multiply(dx_tt, kx_tt)
                    ttnn.deallocate(dx_tt)
                    ttnn.deallocate(dy_tt)

                    py_r = ttnn.cos(ang_y_tt)
                    py_i = ttnn.sin(ang_y_tt)
                    ttnn.deallocate(ang_y_tt)
                    px_r = ttnn.cos(ang_x_tt)
                    px_i = ttnn.sin(ang_x_tt)
                    ttnn.deallocate(ang_x_tt)

                    # Apply separable phase shift: aligned = frame_fft * py * px
                    tr = ttnn.subtract(ttnn.multiply(fr_4d, py_r), ttnn.multiply(fi_4d, py_i))
                    ti = ttnn.add(ttnn.multiply(fr_4d, py_i), ttnn.multiply(fi_4d, py_r))
                    ttnn.deallocate(py_r)
                    ttnn.deallocate(py_i)

                    al_r = ttnn.subtract(ttnn.multiply(tr, px_r), ttnn.multiply(ti, px_i))
                    al_i = ttnn.add(ttnn.multiply(tr, px_i), ttnn.multiply(ti, px_r))
                    ttnn.deallocate(tr)
                    ttnn.deallocate(ti)
                    ttnn.deallocate(px_r)
                    ttnn.deallocate(px_i)

                    # Dose-weighted sum over frames (dim=1) -> (p_chunk, N, W_pad)
                    sum_r = ttnn.sum(ttnn.multiply(al_r, dw_tt), dim=1)
                    sum_i = ttnn.sum(ttnn.multiply(al_i, dw_tt), dim=1)
                    sum_chunks.append((p0, p1, sum_r, sum_i))

                    # B-factor numerator & power reduction across particles (dim=0) -> (F, N, W_pad)
                    ref_r_np = np.zeros((p_chunk, 1, n, w_pad), dtype=np.float32)
                    ref_i_np = np.zeros((p_chunk, 1, n, w_pad), dtype=np.float32)
                    ref_r_np[:cp, 0, :, :w_half] = ref_rfft[p0:p1].real
                    ref_i_np[:cp, 0, :, :w_half] = ref_rfft[p0:p1].imag
                    ref_r_4d = self._upload_tile_fp32(ref_r_np)
                    ref_i_4d = self._upload_tile_fp32(ref_i_np)

                    num_c = ttnn.sum(ttnn.add(ttnn.multiply(al_r, ref_r_4d), ttnn.multiply(al_i, ref_i_4d)), dim=0)
                    pow_c = ttnn.sum(ttnn.add(ttnn.multiply(al_r, al_r), ttnn.multiply(al_i, al_i)), dim=0)
                    ttnn.deallocate(ref_r_4d)
                    ttnn.deallocate(ref_i_4d)
                    ttnn.deallocate(al_r)
                    ttnn.deallocate(al_i)

                    if num_acc is None:
                        num_acc = num_c
                        pow_acc = pow_c
                    else:
                        new_num = ttnn.add(num_acc, num_c)
                        new_pow = ttnn.add(pow_acc, pow_c)
                        ttnn.deallocate(num_acc)
                        ttnn.deallocate(pow_acc)
                        ttnn.deallocate(num_c)
                        ttnn.deallocate(pow_c)
                        num_acc = new_num
                        pow_acc = new_pow

                    if chunk_idx % 4 == 0:
                        self.record_aiclk()
                finally:
                    ttnn.deallocate(fr_4d)
                    ttnn.deallocate(fi_4d)

            # Batched on-device irfft2 across all chunks with zero mid-loop D2H stalls
            pol_chunks: list[tuple[int, int, Any]] = []
            try:
                for p0, p1, sr, si in sum_chunks:
                    pc = int(sr.shape[0])
                    pol_tt = self._irfft2_half_device(sr, si, pc, n)
                    ttnn.deallocate(sr)
                    ttnn.deallocate(si)
                    pol_chunks.append((p0, p1, pol_tt))
                sum_chunks.clear()
                self.record_aiclk()
                for p0, p1, pol_tt in pol_chunks:
                    cp = p1 - p0
                    polished[p0:p1] = self._download_fp32(pol_tt)[:cp]
                    ttnn.deallocate(pol_tt)
                pol_chunks.clear()
            finally:
                for _, _, sr, si in sum_chunks:
                    ttnn.deallocate(sr)
                    ttnn.deallocate(si)
                for _, _, pt in pol_chunks:
                    ttnn.deallocate(pt)

            num_host = self._download_fp32(num_acc)[:, :, :w_half].astype(np.float64)
            pow_host = self._download_fp32(pow_acc)[:, :, :w_half].astype(np.float64)
        finally:
            ttnn.deallocate(ky_tt)
            ttnn.deallocate(kx_tt)
            ttnn.deallocate(dw_tt)
            if num_acc is not None:
                ttnn.deallocate(num_acc)
            if pow_acc is not None:
                ttnn.deallocate(pow_acc)

        # Compute empirical B-factors from the reduced (F, N, W_h) spectra
        k_max = float(np.sqrt(np.max(k2)))
        n_shells = min(12, max(4, n // 16))
        edges = np.linspace(0.05 * k_max, 0.85 * k_max, n_shells + 1)
        k_mag = np.sqrt(k2)
        shell_k2 = 0.5 * (edges[:-1] ** 2 + edges[1:] ** 2)
        shell_masks = [(k_mag >= edges[s]) & (k_mag < edges[s + 1]) for s in range(n_shells)]

        ref_pow = np.sum(ref_rfft.real.astype(np.float64) ** 2 + ref_rfft.imag.astype(np.float64) ** 2, axis=0)
        cc2d = num_host / np.sqrt(np.maximum(pow_host * ref_pow[None, :, :], 1e-24))
        shell_corr = np.zeros((n_frames, n_shells), dtype=np.float64)
        for s, sm in enumerate(shell_masks):
            if np.any(sm):
                shell_corr[:, s] = np.mean(cc2d[:, sm], axis=1)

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

        return polished, bfactors

    def prepare_ref_specs_for_xcorr(
        self,
        refs_real: np.ndarray,
        *,
        bfactor: float = 0.0,
        highpass_px: float = 2.0,
    ) -> np.ndarray:
        """Build centered, weighted, conjugated full-FFT reference spectra ``(P, N_fft, N_fft)``.

        Applies checkerboard ``(-1)^(kx + ky)`` so inverse FFT places zero-shift at ``(N//2, N//2)``.
        """
        arr = np.asarray(refs_real, dtype=np.float64)
        p, h, w = arr.shape
        n = padded_fft_box(max(h, w))
        if h != n or w != n:
            padded = np.zeros((p, n, n), dtype=np.float64)
            padded[:, :h, :w] = arr
        else:
            padded = arr
        f_ref = np.fft.fft2(padded, axes=(-2, -1))
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.fftfreq(n)[None, :]
        k2 = fx * fx + fy * fy
        weight = np.ones((n, n), dtype=np.float64)
        weight[0, 0] = 0.0
        if highpass_px > 0.0:
            k_min = float(highpass_px) / float(n)
            weight[k2 < k_min * k_min] = 0.0
        if bfactor > 0.0:
            weight *= np.exp(-0.25 * float(bfactor) * k2)
        idx = np.arange(n)
        checker = ((idx[:, None] + idx[None, :]) % 2) * (-2.0) + 1.0  # (-1)^(ky + kx)
        spec = np.conj(f_ref) * (weight * checker)[None, :, :]
        return spec.astype(np.complex64 if self.device is not None else np.complex128)
