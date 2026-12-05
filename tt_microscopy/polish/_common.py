"""Shared cryo-EM physics, Zernike optics, and Blackhole batched Fourier primitives."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from ..primitives.device import aiclk as _read_aiclk
from ..primitives.fft2d_fp32 import FFT2DFP32, _dft_matrix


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
    p = np.asarray(patches, dtype=np.float64)
    b, h, w = p.shape
    cy, cx = h // 2, w // 2
    flat = p.reshape(b, h * w)
    idx = np.argmax(flat, axis=1)
    py = idx // w
    px = idx % w
    bi = np.arange(b)
    v0 = p[bi, py, px]

    py_m = np.clip(py - 1, 0, h - 1)
    py_p = np.clip(py + 1, 0, h - 1)
    px_m = np.clip(px - 1, 0, w - 1)
    px_p = np.clip(px + 1, 0, w - 1)

    vym, vyp = p[bi, py_m, px], p[bi, py_p, px]
    vxm, vxp = p[bi, py, px_m], p[bi, py, px_p]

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
                packer_l1_acc=False,
            )

    def record_aiclk(self) -> int | None:
        if self.device is None:
            return None
        clk = sample_aiclk(self.chip)
        if clk is not None:
            self.aiclk_samples_mhz.append(clk)
        return clk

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
            return 128
        if n <= 192:
            return 64
        if n <= 256:
            return 64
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
            yr, yi = self._fft2_batched_device(xr, None, chunk, n, inverse=False)
            ttnn.deallocate(xr)
            self.record_aiclk()
            # Slice half-spectrum on device before D2H (almost 2x less PCIe traffic)
            w_pad = ((w_half + 31) // 32) * 32
            yr_h = ttnn.slice(yr, [0, 0, 0], [chunk, n, w_pad])
            yi_h = ttnn.slice(yi, [0, 0, 0], [chunk, n, w_pad])
            ttnn.deallocate(yr)
            ttnn.deallocate(yi)
            hr = ttnn.to_torch(yr_h).to(torch.float32).numpy()[:cb, :, :w_half]
            hi = ttnn.to_torch(yi_h).to(torch.float32).numpy()[:cb, :, :w_half]
            ttnn.deallocate(yr_h)
            ttnn.deallocate(yi_h)
            out[i0 : i0 + cb] = hr + 1j * hi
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
        # Tile-aligned slice size (64x64)
        slice_size = max(64, ((patch_size + 31) // 32) * 32)
        s_half = slice_size // 2
        out = np.empty((b, patch_size, patch_size), dtype=np.float32)

        for i0 in range(0, b, chunk):
            cb = min(chunk, b - i0)
            sub = arr[i0 : i0 + cb]
            buf = np.zeros((chunk, n, n), dtype=np.float32)
            buf[:cb, :h, :w] = sub

            if ref_specs_full.shape[0] == 1:
                ref_sub = np.broadcast_to(ref_specs_full, (chunk, n, n))
            else:
                ref_sub = np.zeros((chunk, n, n), dtype=np.complex64)
                ref_sub[:cb] = ref_specs_full[i0 : i0 + cb]

            xr = ttnn.from_torch(torch.from_numpy(buf), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
            fr, fi = self._fft2_batched_device(xr, None, chunk, n, inverse=False)
            ttnn.deallocate(xr)

            rr = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(ref_sub.real, dtype=np.float32)),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            )
            ri = ttnn.from_torch(
                torch.from_numpy(np.ascontiguousarray(ref_sub.imag, dtype=np.float32)),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
            )
            # (fr + i*fi) * (rr + i*ri) where ref_sub already stores conj(R) * weight * checkerboard
            pr = ttnn.subtract(ttnn.multiply(fr, rr), ttnn.multiply(fi, ri))
            pi = ttnn.add(ttnn.multiply(fr, ri), ttnn.multiply(fi, rr))
            ttnn.deallocate(fr)
            ttnn.deallocate(fi)
            ttnn.deallocate(rr)
            ttnn.deallocate(ri)

            cc_r, cc_i = self._fft2_batched_device(pr, pi, chunk, n, inverse=True)
            ttnn.deallocate(pr)
            ttnn.deallocate(pi)
            ttnn.deallocate(cc_i)
            self.record_aiclk()

            # Slice ONLY central tile-aligned window on device before D2H
            sl = ttnn.slice(cc_r, [0, half - s_half, half - s_half], [chunk, half + s_half, half + s_half])
            ttnn.deallocate(cc_r)
            host_patch = ttnn.to_torch(sl).to(torch.float32).numpy()[:cb]
            ttnn.deallocate(sl)

            if slice_size != patch_size:
                off = (slice_size - patch_size) // 2
                host_patch = host_patch[:, off : off + patch_size, off : off + patch_size]
            out[i0 : i0 + cb] = host_patch

        return out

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
