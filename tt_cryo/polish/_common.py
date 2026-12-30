"""Shared cryo-EM physics, Zernike optics, and Blackhole batched Fourier primitives."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import scipy.fft
from scipy.ndimage import map_coordinates

from ..primitives.device import aiclk as _read_aiclk, guard_concat as _guard_concat, pin as _pin
from ..primitives.fft2d_fp32 import FFT2DFP32, _dft_matrix
from ._fast_host import f32_to_bf16_u16_fast, f32_to_bf16_u16_into

_POLISH_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_DEVICE_MULTI_CQ: dict[int, bool] = {}


def default_num_command_queues() -> int:
    """Return configured command queue count (TT_CRYO_NUM_CQS, default 2; 1 forces 1-CQ fallback)."""
    raw = os.environ.get("TT_CRYO_NUM_CQS", "2").strip()
    try:
        v = int(raw)
        return 1 if v <= 1 else 2
    except ValueError:
        return 2


def open_device_2cq(chip: int = 0, *, num_command_queues: int | None = None) -> Any:
    """Open a single Blackhole chip with 2 command queues by default (automatic 1-CQ fallback)."""
    _pin(chip)
    import ttnn

    _guard_concat(ttnn)
    n_cqs = default_num_command_queues() if num_command_queues is None else int(num_command_queues)
    if n_cqs >= 2:
        try:
            dev = ttnn.open_device(device_id=0, num_command_queues=2)
            _DEVICE_MULTI_CQ[id(dev)] = True
            return dev
        except Exception:
            pass
    dev = ttnn.open_device(device_id=0)
    _DEVICE_MULTI_CQ[id(dev)] = False
    return dev


def has_multi_cq(device: Any) -> bool:
    """Return True if ``device`` has >= 2 hardware command queues and TT_CRYO_NUM_CQS != 1."""
    if device is None or default_num_command_queues() <= 1:
        return False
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
    if device is None:
        _DEVICE_MULTI_CQ.clear()
    else:
        _DEVICE_MULTI_CQ.pop(id(device), None)


def _cb_fp32(ttnn: Any, idx: int, grid: Any, depth: int = 2) -> Any:
    return ttnn.CBDescriptor(
        total_size=depth * 4096,
        core_ranges=grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)],
    )


def _make_compute_cfg(ttnn: Any, max_cb: int = 24) -> Any:
    c_cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, math_fidelity=ttnn.MathFidelity.HiFi4)
    c_modes = [ttnn.UnpackToDestMode.Default] * 64
    for ci in range(max_cb):
        c_modes[ci] = ttnn.UnpackToDestMode.UnpackToDestFp32
    c_cfg.unpack_to_dest_mode = c_modes
    return c_cfg


_HOST_U16_POOL: dict[tuple[int, ...], list[np.ndarray]] = {}


_MALLOPT_DONE = False


def _enable_fast_host_malloc() -> None:
    """Raise glibc mmap threshold so repeated 16-64 MB host tensor copies reuse heap instead of mmap page faults."""
    global _MALLOPT_DONE
    if _MALLOPT_DONE:
        return
    _MALLOPT_DONE = True
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-3, 128 * 1024 * 1024)  # M_MMAP_THRESHOLD = 128 MB
        libc.mallopt(-1, -1)                 # M_TRIM_THRESHOLD = disabled
    except Exception:
        pass


def _get_u16_slots(shape: tuple[int, ...]) -> list[np.ndarray]:
    slots = _HOST_U16_POOL.get(shape)
    if slots is None:
        slots = [np.empty(shape, dtype=np.uint16), np.empty(shape, dtype=np.uint16)]
        _HOST_U16_POOL[shape] = slots
    return slots


class AsyncBF16Uploader:
    """2-CQ ping-pong BF16 H2D streamer with background host f32->bf16 + from_torch prefetch.

    Overlaps CPU float32->bfloat16 conversion and CQ1 PCIe DMA with CQ0 compute.
    Automatically falls back to synchronous 1-CQ when ``not has_multi_cq(device)``.
    """

    def __init__(self, device: Any, ttnn: Any, torch: Any, shape: tuple[int, ...], *, use_bf16: bool = True) -> None:
        self.device = device
        self.ttnn = ttnn
        self.torch = torch
        self.shape = tuple(int(d) for d in shape)
        self.use_bf16 = bool(use_bf16)
        self.multi_cq = has_multi_cq(device)
        _enable_fast_host_malloc()

    def _prep_host(self, arr_f32: np.ndarray, slot_u16: np.ndarray | None) -> Any:
        ttnn, torch = self.ttnn, self.torch
        a = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if self.use_bf16:
            if slot_u16 is not None and f32_to_bf16_u16_into(a, slot_u16):
                t_bf = torch.from_numpy(slot_u16).view(torch.bfloat16)
            else:
                u16 = f32_to_bf16_u16_fast(a)
                t_bf = torch.from_numpy(u16).view(torch.bfloat16) if u16 is not None else torch.from_numpy(a).to(torch.bfloat16).contiguous()
            return ttnn.Tensor(t_bf)
        return ttnn.Tensor(torch.from_numpy(a))

    def stream_tilized_fp32(self, chunk_arrays: list[np.ndarray]) -> Iterator[Any]:
        """Yield device FP32 TILE_LAYOUT tensors of ``self.shape`` for each array in ``chunk_arrays``."""
        if not chunk_arrays:
            return
        ttnn = self.ttnn
        dtype = ttnn.bfloat16 if self.use_bf16 else ttnn.float32
        n_chunks = len(chunk_arrays)

        if (not self.multi_cq) or n_chunks == 1:
            u16_buf = _get_u16_slots(self.shape)[0] if self.use_bf16 else None
            dev_buf = ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(self.shape)), dtype, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            )
            try:
                for arr in chunk_arrays:
                    h_tt = self._prep_host(arr, u16_buf)
                    ttnn.copy_host_to_device_tensor(h_tt, dev_buf)
                    x_tl = ttnn.tilize(dev_buf)
                    if self.use_bf16:
                        x_f32 = ttnn.typecast(x_tl, ttnn.float32)
                        ttnn.deallocate(x_tl)
                        yield x_f32
                    else:
                        yield x_tl
            finally:
                ttnn.synchronize_device(self.device)
                ttnn.deallocate(dev_buf)
            return

        # 2-CQ ping-pong: yield x_f32 BEFORE awaiting next host prep so CQ0 compute runs concurrently!
        u16_slots = _get_u16_slots(self.shape) if self.use_bf16 else [None, None]
        dev_bufs = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(self.shape)), dtype, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            ),
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(self.shape)), dtype, ttnn.ROW_MAJOR_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG
            ),
        ]
        ev_h2d: list[Any] = [None, None]
        ev_tilize: list[Any] = [None, None]
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            # Kick off chunk 0 H2D on CQ1 and prefetch chunk 1 host prep in background
            h0 = self._prep_host(chunk_arrays[0], u16_slots[0])
            fut_next = pool.submit(self._prep_host, chunk_arrays[1], u16_slots[1]) if n_chunks > 1 else None
            ttnn.copy_host_to_device_tensor(h0, dev_bufs[0], cq_id=1)
            ev_h2d[0] = ttnn.record_event(self.device, 1)

            for idx in range(n_chunks):
                cur = idx & 1
                nxt = 1 - cur
                ttnn.wait_for_event(0, ev_h2d[cur])
                x_tl = ttnn.tilize(dev_bufs[cur])
                ev_tilize[cur] = ttnn.record_event(self.device, 0)
                if self.use_bf16:
                    x_f32 = ttnn.typecast(x_tl, ttnn.float32)
                    ttnn.deallocate(x_tl)
                else:
                    x_f32 = x_tl

                # Yield immediately so caller enqueues heavy CQ0 compute (rfft2 + cmul + ifft)
                # while background thread finishes chunk idx+1 host prep!
                yield x_f32

                # Now kick off chunk idx+1 H2D on CQ1 (device-side wait on ev_tilize[nxt], zero host sync)
                if idx + 1 < n_chunks:
                    assert fut_next is not None
                    h_nxt = fut_next.result()
                    if ev_tilize[nxt] is not None:
                        ttnn.wait_for_event(1, ev_tilize[nxt])
                    ttnn.copy_host_to_device_tensor(h_nxt, dev_bufs[nxt], cq_id=1)
                    ev_h2d[nxt] = ttnn.record_event(self.device, 1)
                    if idx + 2 < n_chunks:
                        fut_next = pool.submit(self._prep_host, chunk_arrays[idx + 2], u16_slots[cur])
                    else:
                        fut_next = None
        finally:
            pool.shutdown(wait=True)
            ttnn.synchronize_device(self.device)
            for b in dev_bufs:
                ttnn.deallocate(b)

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


def rfft2_freq_grid(box: int, pixel_size_a: float, mag: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(kx, ky, k2)`` in 1/Angstrom for an ``rfft2`` grid of shape ``(box, box//2+1)``.

    ``mag`` is RELION's 2x2 ``rlnMagMat``: the CTF and even/odd aberrations of an image are evaluated at ``mag @ k``.
    """
    ky_1d = np.fft.fftfreq(box, d=pixel_size_a).astype(np.float64)
    kx_1d = np.fft.rfftfreq(box, d=pixel_size_a).astype(np.float64)
    ky, kx = np.meshgrid(ky_1d, kx_1d, indexing="ij")
    if mag is not None:
        m = np.asarray(mag, dtype=np.float64)
        kx, ky = m[0, 0] * kx + m[0, 1] * ky, m[1, 0] * kx + m[1, 1] * ky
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
    The sign is RELION's (``TiltHelper::insertTilt``): positive tilt gives a negative phase.
    """
    lam = electron_wavelength_angstrom(voltage_kv)
    cs_a = float(cs_mm) * 1.0e7
    pref = -2.0 * math.pi * cs_a * (lam * lam) * (float(k_scale) ** 3) * 1.0e-3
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
    pref = -2.0 * math.pi * cs_a * (lam * lam) * (float(k_scale) ** 3) * 1.0e-3
    if abs(pref) < 1e-30:
        return 0.0, 0.0
    c = np.asarray(odd_coeffs, dtype=np.float64)
    bx_mrad = float(3.0 * c[4] / pref)
    by_mrad = float(3.0 * c[3] / pref)
    return bx_mrad, by_mrad


def zernike_to_relion(
    odd: np.ndarray,
    even: np.ndarray,
    *,
    voltage_kv: float,
    cs_mm: float,
    k_scale: float,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Convert fitted coefficients to what RELION reads from the optics table.

    The fit uses ``k / k_scale`` and adds the even phase to ``chi``. RELION evaluates its
    polynomials on ``k`` in 1/A and adds the even phase to ``gamma = -chi - phi0``, so the
    even terms change sign. Returns ``(odd, even, (tilt_x, tilt_y))``. The tilt terms are
    taken out of ``odd`` because RELION adds ``rlnBeamTiltX/Y`` back on top of it.
    """
    o = np.asarray(odd, dtype=np.float64)
    e = np.asarray(even, dtype=np.float64)
    a, b = 1.0 / float(k_scale), 1.0 / float(k_scale) ** 2

    ro = o * a**3
    ro[0] = o[0] * a + 2.0 * o[3] * (a**3 - a)
    ro[1] = o[1] * a + 2.0 * o[4] * (a**3 - a)

    re = e * b**2
    re[0] = e[0] + e[2] * (b - 1.0) + e[6] * (1.0 - 3.0 * b + 2.0 * b**2)
    re[1] = e[1] * b + 3.0 * e[5] * (b**2 - b)
    re[2] = e[2] * b + 3.0 * e[6] * (b**2 - b)
    re[3] = e[3] * b + 3.0 * e[7] * (b**2 - b)
    re = -re

    # TiltHelper::extractTilt
    scale = float(cs_mm) * 20000.0 * electron_wavelength_angstrom(voltage_kv) ** 2 * math.pi
    tilt = (0.0, 0.0)
    if abs(scale) > 1e-30:
        z3x, z3y = ro[4], ro[3]
        ro[1] -= 2.0 * z3x
        ro[0] -= 2.0 * z3y
        ro[3] = ro[4] = 0.0
        tilt = (float(-3.0 * z3x / scale), float(-3.0 * z3y / scale))
    return ro, re, tilt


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
    """RELION ``Euler_angles2matrix``: passive ZYZ, the inverse of the active rotations built below."""
    r = -math.radians(rot_deg)
    t = -math.radians(tilt_deg)
    p = -math.radians(psi_deg)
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
    *,
    pad: int = 1,
    mag: np.ndarray | None = None,
) -> np.ndarray:
    """Extract a 2D central Fourier slice ``(box, box//2+1)`` from a 3D shifted FFT volume.

    ``pad`` is the oversampling of the volume: its side is ``pad * box``. ``mag`` is RELION's 2x2 anisotropic magnification matrix.
    """
    n = vol_fft_shifted.shape[0] // pad
    half = vol_fft_shifted.shape[0] // 2
    ky_1d = np.fft.fftfreq(n) * n * pad
    kx_1d = np.fft.rfftfreq(n) * n * pad
    ky, kx = np.meshgrid(ky_1d, kx_1d, indexing="ij")
    if mag is not None:
        # RELION projects with mag^-1 @ R and its projector inverts that: R^T @ mag @ k.
        kx, ky = mag[0, 0] * kx + mag[0, 1] * ky, mag[1, 0] * kx + mag[1, 1] * ky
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


def reference_volume_fft(vol: np.ndarray) -> np.ndarray:
    """2x padded, gridding-corrected shifted FFT of a map, for :func:`particle_reference_slice`.

    Trilinear slicing of an unpadded transform is off by about 5 percent in amplitude, which
    biases a defocus fit by hundreds of Angstrom.
    """
    n = vol.shape[0]
    big = np.zeros((2 * n,) * 3, dtype=np.float32)
    lo = n - n // 2
    big[lo : lo + n, lo : lo + n, lo : lo + n] = vol
    s = (np.sinc((np.arange(2 * n) - n) / (2 * n)) ** 2).astype(np.float32)
    big /= s[:, None, None]
    big /= s[None, :, None]
    big /= s[None, None, :]
    return scipy.fft.fftshift(scipy.fft.fftn(scipy.fft.ifftshift(big), workers=-1))


def particle_reference_slice(
    vol_fft_shifted: np.ndarray,
    rot_deg: float,
    tilt_deg: float,
    psi_deg: float,
    mag: np.ndarray | None = None,
) -> np.ndarray:
    """Central slice ready to compare with a particle image under :func:`eval_ctf_2d`.

    Two conventions are folded in here so the host and device paths share them. The particle
    sits at ``box // 2`` while the slice is centred on pixel 0, and RELION's CTF is
    ``+sin(chi + phi0)`` (see ``refine/prep.py``) while :func:`eval_ctf_2d` returns the negative.
    """
    proj = project_volume_central_slice(vol_fft_shifted, rot_deg, tilt_deg, psi_deg, pad=2, mag=mag)
    n = vol_fft_shifted.shape[0] // 2
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.rfftfreq(n)[None, :]
    return -proj * np.exp(-2j * np.pi * (n // 2) * (kx + ky))


def particle_origin_px(row: dict, pixel_size_a: float) -> tuple[float, float]:
    """``(x, y)`` shift in pixels that RELION applies to centre this particle."""
    return (
        float(row.get("_rlnOriginXAngst", 0.0)) / pixel_size_a,
        float(row.get("_rlnOriginYAngst", 0.0)) / pixel_size_a,
    )


def resolve_star_path(name: str, star_dir: Path) -> Path:
    """Resolve a path written in a STAR file.

    RELION writes paths relative to the project directory, which is the working directory or
    an ancestor of the STAR file's directory.
    """
    path = Path(name)
    if path.is_file():
        return path
    base = Path(star_dir).resolve()
    for root in (base, *base.parents):
        if (root / path).is_file():
            return root / path
    return Path(star_dir) / path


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
        self._ifft_patch_t_cache: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
        self._irfft_half_cache: dict[int, tuple[Any, Any, Any]] = {}
        self._irfft_half_t_cache: dict[int, tuple[Any, Any, Any]] = {}
        self._multi_cq: bool = has_multi_cq(device)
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

    def _download_fast_f32(self, tt_tensor: Any) -> np.ndarray:
        """Read device FP32 TILE_LAYOUT tensor to host float32, halving PCIe via BF16 wire in fast mode."""
        ttnn, torch = self._ttnn, self._torch
        shape = tuple(int(d) for d in tt_tensor.shape)
        numel = 1
        for d in shape:
            numel *= d
        if (
            self.precision != "fp32"
            and len(shape) >= 2
            and numel >= 262144
            and (shape[-2] % 32 == 0)
            and (shape[-1] % 32 == 0)
        ):
            bf = ttnn.typecast(tt_tensor, ttnn.bfloat16)
            u = ttnn.untilize(bf)
            ttnn.deallocate(bf)
            out = ttnn.to_torch(u).to(torch.float32).numpy()
            ttnn.deallocate(u)
            return out
        return self._download_fp32(tt_tensor)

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

    def _get_ifft_patch_t_1d(self, n: int, slice_size: int) -> tuple[Any, Any, Any]:
        """Cached cropped inverse DFT matrices for transposed half-spectrum ``(B, W_pad, N) -> (B, S, S)``."""
        key = (n, slice_size)
        cached = self._ifft_patch_t_cache.get(key)
        if cached is not None:
            return cached
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)
        s_half = slice_size // 2
        shifts = (np.arange(-s_half, s_half, dtype=np.float64) % n)[None, :]
        v_idx = np.arange(w_half, dtype=np.float64)[:, None]
        u_idx = np.arange(n, dtype=np.float64)[:, None]
        inv_n = 1.0 / float(n)

        ang_uy = (2.0 * math.pi * inv_n) * (u_idx @ shifts)
        w_uy_r = (inv_n * np.cos(ang_uy)).astype(np.float32)
        w_uy_i = (inv_n * np.sin(ang_uy)).astype(np.float32)

        ang_vx = (2.0 * math.pi * inv_n) * (v_idx @ shifts)
        w_vx_r = np.zeros((w_pad, slice_size), dtype=np.float32)
        w_vx_i = np.zeros((w_pad, slice_size), dtype=np.float32)
        w_vx_r[:w_half, :] = (inv_n * np.cos(ang_vx)).astype(np.float32)
        w_vx_i[:w_half, :] = (inv_n * np.sin(ang_vx)).astype(np.float32)

        ttnn, torch = self._ttnn, self._torch
        w_uy_ri_tt = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(np.concatenate([w_uy_r, w_uy_i], axis=1))),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        w_vx_r_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_vx_r)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        w_vx_i_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_vx_i)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        self._ifft_patch_t_cache[key] = (w_uy_ri_tt, w_vx_r_tt, w_vx_i_tt)
        return w_uy_ri_tt, w_vx_r_tt, w_vx_i_tt

    def _get_irfft_half_t_1d(self, n: int) -> tuple[Any, Any, Any]:
        """Cached inverse DFT matrices for transposed half-spectrum ``(B, W_pad, N) -> (B, N, N)``."""
        cached = self._irfft_half_t_cache.get(n)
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

        ang_uy = (2.0 * math.pi * inv_n) * (u_idx @ x_idx)
        w_uy_r = (inv_n * np.cos(ang_uy)).astype(np.float32)
        w_uy_i = (inv_n * np.sin(ang_uy)).astype(np.float32)

        ang_vx = (2.0 * math.pi * inv_n) * (v_idx @ x_idx)
        w_vx_r = np.zeros((w_pad, n), dtype=np.float32)
        w_vx_i = np.zeros((w_pad, n), dtype=np.float32)
        w_vx_r[:w_half, :] = (inv_n * mult * np.cos(ang_vx)).astype(np.float32)
        w_vx_i[:w_half, :] = (inv_n * mult * np.sin(ang_vx)).astype(np.float32)

        ttnn, torch = self._ttnn, self._torch
        w_uy_ri_tt = ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(np.concatenate([w_uy_r, w_uy_i], axis=1))),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
        )
        w_vx_r_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_vx_r)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        w_vx_i_tt = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(w_vx_i)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
        self._irfft_half_t_cache[n] = (w_uy_ri_tt, w_vx_r_tt, w_vx_i_tt)
        return w_uy_ri_tt, w_vx_r_tt, w_vx_i_tt

    def _rfft2_batched_transposed_device(self, xr: Any, b: int, n: int) -> tuple[Any, Any]:
        """Batched half-spectrum 2D rfft ``(B, N, N)`` -> transposed ``(B, W_pad, N)`` (zero final permute)."""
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

        return ttnn.reshape(r1t, (b, w_pad, n)), ttnn.reshape(i1t, (b, w_pad, n))

    def _ifft2_half_transposed_to_patch_device(
        self,
        pr_t: Any,
        pi_t: Any,
        b: int,
        n: int,
        slice_size: int,
    ) -> Any:
        """Exact centered ``(B, slice_size, slice_size)`` real IFFT2 from transposed ``(B, W_pad, N)`` (zero final permute)."""
        ttnn = self._ttnn
        w_pad = self.half_width_pad(n)
        w_uy_ri, w_vx_r, w_vx_i = self._get_ifft_patch_t_1d(n, slice_size)

        pr_2d = ttnn.reshape(pr_t, (b * w_pad, n))
        pi_2d = ttnn.reshape(pi_t, (b * w_pad, n))
        ar = ttnn.matmul(pr_2d, w_uy_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ai = ttnn.matmul(pi_2d, w_uy_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)

        tr = ttnn.subtract(
            ttnn.slice(ar, [0, 0], [b * w_pad, slice_size]),
            ttnn.slice(ai, [0, slice_size], [b * w_pad, 2 * slice_size]),
        )
        ti = ttnn.add(
            ttnn.slice(ar, [0, slice_size], [b * w_pad, 2 * slice_size]),
            ttnn.slice(ai, [0, 0], [b * w_pad, slice_size]),
        )
        ttnn.deallocate(ar)
        ttnn.deallocate(ai)

        # Permute (B, W_pad, S) -> (B, S, W_pad), then Row IDFT -> (B, S, S) directly in (y, x) order
        tr_p = ttnn.reshape(ttnn.permute(ttnn.reshape(tr, (b, w_pad, slice_size)), (0, 2, 1)), (b * slice_size, w_pad))
        ti_p = ttnn.reshape(ttnn.permute(ttnn.reshape(ti, (b, w_pad, slice_size)), (0, 2, 1)), (b * slice_size, w_pad))
        ttnn.deallocate(tr)
        ttnn.deallocate(ti)

        m_rr = ttnn.matmul(tr_p, w_vx_r, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        m_ii = ttnn.matmul(ti_p, w_vx_i, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ttnn.deallocate(tr_p)
        ttnn.deallocate(ti_p)
        cc_2d = ttnn.subtract(m_rr, m_ii)
        ttnn.deallocate(m_rr)
        ttnn.deallocate(m_ii)
        return ttnn.reshape(cc_2d, (b, slice_size, slice_size))

    def _irfft2_half_transposed_device(self, sr_t: Any, si_t: Any, b: int, n: int) -> Any:
        """Exact real 2D ``irfft2`` from transposed half-spectrum ``(B, W_pad, N)`` -> ``(B, N, N)`` (zero final permute)."""
        ttnn = self._ttnn
        w_pad = self.half_width_pad(n)
        w_uy_ri, w_vx_r, w_vx_i = self._get_irfft_half_t_1d(n)

        sr_2d = ttnn.reshape(sr_t, (b * w_pad, n))
        si_2d = ttnn.reshape(si_t, (b * w_pad, n))
        ar = ttnn.matmul(sr_2d, w_uy_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ai = ttnn.matmul(si_2d, w_uy_ri, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)

        tr = ttnn.subtract(
            ttnn.slice(ar, [0, 0], [b * w_pad, n]),
            ttnn.slice(ai, [0, n], [b * w_pad, 2 * n]),
        )
        ti = ttnn.add(
            ttnn.slice(ar, [0, n], [b * w_pad, 2 * n]),
            ttnn.slice(ai, [0, 0], [b * w_pad, n]),
        )
        ttnn.deallocate(ar)
        ttnn.deallocate(ai)

        tr_p = ttnn.reshape(ttnn.permute(ttnn.reshape(tr, (b, w_pad, n)), (0, 2, 1)), (b * n, w_pad))
        ti_p = ttnn.reshape(ttnn.permute(ttnn.reshape(ti, (b, w_pad, n)), (0, 2, 1)), (b * n, w_pad))
        ttnn.deallocate(tr)
        ttnn.deallocate(ti)

        m_rr = ttnn.matmul(tr_p, w_vx_r, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        m_ii = ttnn.matmul(ti_p, w_vx_i, dtype=ttnn.float32, compute_kernel_config=self._compute_cfg)
        ttnn.deallocate(tr_p)
        ttnn.deallocate(ti_p)
        out_2d = ttnn.subtract(m_rr, m_ii)
        ttnn.deallocate(m_rr)
        ttnn.deallocate(m_ii)
        return ttnn.reshape(out_2d, (b, n, n))

    def _run_polish_cmul_bcast(self, fr: Any, fi: Any, rr: Any, ri: Any) -> tuple[Any, Any]:
        """Fused FP32 complex multiply with frame broadcast: ``(P, F, W_pad, N) * (P, 1, W_pad, N)``."""
        ttnn = self._ttnn
        from ..primitives import core_split

        p, f_frames, w_pad, n = (int(d) for d in fr.shape)
        s_tiles = (w_pad // 32) * (n // 32)
        n_tiles = p * f_frames * s_tiles
        pr = ttnn.allocate_tensor_on_device(ttnn.Shape([p, f_frames, w_pad, n]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        pi = ttnn.allocate_tensor_on_device(ttnn.Shape([p, f_frames, w_pad, n]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)

        grid_sz = self.device.compute_with_storage_grid_size()
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(grid_sz, n_tiles, 0)
        cbs = [_cb_fp32(ttnn, i, grid, 2) for i in (0, 1, 2, 3, 16, 17)]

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

        in_t = [fr, fi, rr, ri]
        ct_r = [f_frames, s_tiles]
        for ten in in_t:
            ct_r += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())
        ct_w: list[int] = []
        for ten in (pr, pi):
            ct_w += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())

        kdir = _POLISH_KERNELS_DIR / "polish_cmul_bcast"
        k_r = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[ten.buffer_address() for ten in in_t],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=_make_compute_cfg(ttnn, 18),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_w,
            common_runtime_args=[pr.buffer_address(), pi.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        ttnn.generic_op([fr, fi, rr, ri, pr, pi], ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs))
        return pr, pi

    def _run_polish_reextract_dw_sum(
        self,
        fr: Any,
        fi: Any,
        px_r: Any,
        px_i: Any,
        py_r: Any,
        py_i: Any,
        dw: Any,
    ) -> tuple[Any, Any]:
        """Fused FP32 separable phase shift + dose-weighted sum over frames -> ``(P, W_pad, N)``."""
        ttnn = self._ttnn
        from ..primitives import core_split

        p, f_frames, w_pad, n = (int(d) for d in fr.shape)
        tw, tn = w_pad // 32, n // 32
        n_tiles = p * tw * tn
        sr = ttnn.allocate_tensor_on_device(ttnn.Shape([p, w_pad, n]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        si = ttnn.allocate_tensor_on_device(ttnn.Shape([p, w_pad, n]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)

        grid_sz = self.device.compute_with_storage_grid_size()
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(grid_sz, n_tiles, 0)
        cbs = (
            [_cb_fp32(ttnn, i, grid, 2) for i in range(7)]
            + [_cb_fp32(ttnn, i, grid, 1) for i in (12, 13, 14, 15)]
            + [_cb_fp32(ttnn, i, grid, 2) for i in (16, 17)]
        )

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

        in_t = [fr, fi, px_r, px_i, py_r, py_i, dw]
        ct_r = [f_frames, tw, tn]
        for ten in in_t:
            ct_r += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())
        ct_w: list[int] = []
        for ten in (sr, si):
            ct_w += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())

        kdir = _POLISH_KERNELS_DIR / "polish_reextract_dw_sum"
        k_r = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[ten.buffer_address() for ten in in_t],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[f_frames],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=_make_compute_cfg(ttnn, 18),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_w,
            common_runtime_args=[sr.buffer_address(), si.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        ttnn.generic_op(in_t + [sr, si], ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs))
        return sr, si

    def _run_polish_reextract_bfac_accum(
        self,
        fr: Any,
        fi: Any,
        px_r: Any,
        px_i: Any,
        py_r: Any,
        py_i: Any,
        ref_r: Any,
        ref_i: Any,
        num_acc: Any,
        pow_acc: Any,
        *,
        p_valid: int,
        accum_prev: bool,
    ) -> None:
        """Fused FP32 separable phase shift + B-factor num/pow accumulation across particles (in-place)."""
        ttnn = self._ttnn
        from ..primitives import core_split

        _, f_frames, w_pad, n = (int(d) for d in fr.shape)
        tw, tn = w_pad // 32, n // 32
        n_tiles = f_frames * tw * tn

        grid_sz = self.device.compute_with_storage_grid_size()
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(grid_sz, n_tiles, 0)
        cbs = (
            [_cb_fp32(ttnn, i, grid, 2) for i in range(8)]
            + [_cb_fp32(ttnn, i, grid, 1) for i in (8, 9, 10, 11, 12, 13)]
            + [_cb_fp32(ttnn, i, grid, 2) for i in (16, 17)]
        )

        acc_flag = 1 if accum_prev else 0
        rt_r, rt_c, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx_i in range(cr.start.x, cr.end.x + 1):
                    for cy_i in range(cr.start.y, cr.end.y + 1):
                        rt_r[cx_i][cy_i] = [first, per, int(p_valid), acc_flag]
                        rt_c[cx_i][cy_i] = [first, per, int(p_valid), acc_flag]
                        rt_w[cx_i][cy_i] = [first, per]
                        first += per

        in_t = [fr, fi, px_r, px_i, py_r, py_i, ref_r, ref_i, num_acc, pow_acc]
        ct_r = [f_frames, tw, tn]
        for ten in in_t:
            ct_r += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())
        ct_w: list[int] = []
        for ten in (num_acc, pow_acc):
            ct_w += list(ttnn.TensorAccessorArgs(ten).get_compile_time_args())

        kdir = _POLISH_KERNELS_DIR / "polish_reextract_bfac_accum"
        k_r = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_r,
            common_runtime_args=[ten.buffer_address() for ten in in_t],
            runtime_args=rt_r,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[],
            common_runtime_args=[],
            runtime_args=rt_c,
            config=_make_compute_cfg(ttnn, 18),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=str(kdir / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct_w,
            common_runtime_args=[num_acc.buffer_address(), pow_acc.buffer_address()],
            runtime_args=rt_w,
            config=ttnn.WriterConfigDescriptor(),
        )
        ttnn.generic_op(in_t, ttnn.ProgramDescriptor(kernels=[k_r, k_c, k_w], semaphores=[], cbs=cbs))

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
    ) -> tuple[np.ndarray, list[tuple[int, int, Any, Any, Any, Any]], np.ndarray]:
        """Single-pass 2-CQ Blackhole xcorr with device-resident refs, transposed FFT, and fused cmul."""
        ttnn = self._ttnn
        arr = np.asarray(frames, dtype=np.float32)
        refs_arr = np.asarray(refs_real, dtype=np.float32)
        n_part, n_frames, h, w = arr.shape
        n = padded_fft_box(max(h, w))
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)
        slice_size = max(64, ((patch_size + 31) // 32) * 32)

        if n <= 128:
            p_chunk = max(1, min(n_part, 32))
        elif n <= 256:
            p_chunk = max(1, min(n_part, 8))
        else:
            p_chunk = max(1, min(n_part, 2))

        est_bytes = n_part * n_frames * n * w_pad * 8
        can_keep = bool(keep_resident and h == n and w == n and est_bytes <= 4 * 1024 * 1024 * 1024)

        # Precompute Hermitian + highpass/B-factor xcorr weight in transposed (1, W_pad, N) layout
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
        wm_t = np.zeros((1, w_pad, n), dtype=np.float32)
        wm_t[0, :w_half, :] = (weight * mult).T.astype(np.float32)
        wm_tt = self._upload_tile_fp32(wm_t)
        neg_wm_tt = self._upload_tile_fp32(-wm_t)

        # Compute all reference half-spectra ONCE on device (transposed (P_pad, W_pad, N))
        # and keep ref_pow (N, W_h) for B-factor estimation without downloading full ref spectra.
        n_pad_refs = ((n_part + p_chunk - 1) // p_chunk) * p_chunk
        ref_buf = np.zeros((n_pad_refs, n, n), dtype=np.float32)
        ref_buf[:n_part, :h, :w] = refs_arr
        ref_chunks_dev: list[tuple[Any, Any]] = []
        ref_pow_acc: Any = None
        try:
            for p0 in range(0, n_part, p_chunk):
                p1 = min(n_part, p0 + p_chunk)
                cp = p1 - p0
                ref_x = self._upload_tile_fp32(ref_buf[p0 : p0 + p_chunk])
                rr_t, ri_t = self._rfft2_batched_transposed_device(ref_x, p_chunk, n)
                ttnn.deallocate(ref_x)
                # Accumulate ref_pow over valid particles (zero-padded refs contribute 0)
                rp_c = ttnn.sum(ttnn.add(ttnn.multiply(rr_t, rr_t), ttnn.multiply(ri_t, ri_t)), dim=0)
                if ref_pow_acc is None:
                    ref_pow_acc = rp_c
                else:
                    nxt_rp = ttnn.add(ref_pow_acc, rp_c)
                    ttnn.deallocate(ref_pow_acc)
                    ttnn.deallocate(rp_c)
                    ref_pow_acc = nxt_rp
                ref_chunks_dev.append((rr_t, ri_t))

            b_fixed = p_chunk * n_frames
            chunk_ranges: list[tuple[int, int]] = []
            chunk_bufs: list[np.ndarray] = []
            for p0 in range(0, n_part, p_chunk):
                p1 = min(n_part, p0 + p_chunk)
                cp = p1 - p0
                chunk_ranges.append((p0, p1))
                if cp == p_chunk and h == n and w == n:
                    chunk_bufs.append(arr[p0:p1].reshape(b_fixed, n, n))
                else:
                    buf = np.zeros((b_fixed, n, n), dtype=np.float32)
                    buf[: cp * n_frames, :h, :w] = arr[p0:p1].reshape(cp * n_frames, h, w)
                    chunk_bufs.append(buf)

            use_bf16_wire = bool(self.precision != "fp32" and (b_fixed * n * n) >= 262144)
            uploader = AsyncBF16Uploader(self.device, ttnn, self._torch, (b_fixed, n, n), use_bf16=use_bf16_wire)

            cc_patches = np.empty((n_part, n_frames, patch_size, patch_size), dtype=np.float32)
            resident_chunks: list[tuple[int, int, Any, Any, Any, Any]] = []
            pending_cc: list[tuple[int, int, Any]] = []

            for chunk_idx, ((p0, p1), xr) in enumerate(zip(chunk_ranges, uploader.stream_tilized_fp32(chunk_bufs))):
                rr_raw, ri_raw = ref_chunks_dev[chunk_idx]
                fr_3d, fi_3d = self._rfft2_batched_transposed_device(xr, b_fixed, n)
                ttnn.deallocate(xr)

                fr_4d = ttnn.reshape(fr_3d, (p_chunk, n_frames, w_pad, n))
                fi_4d = ttnn.reshape(fi_3d, (p_chunk, n_frames, w_pad, n))

                rr_xc = ttnn.reshape(ttnn.multiply(rr_raw, wm_tt), (p_chunk, 1, w_pad, n))
                ri_xc = ttnn.reshape(ttnn.multiply(ri_raw, neg_wm_tt), (p_chunk, 1, w_pad, n))

                pr_4d, pi_4d = self._run_polish_cmul_bcast(fr_4d, fi_4d, rr_xc, ri_xc)
                ttnn.deallocate(rr_xc)
                ttnn.deallocate(ri_xc)

                if can_keep:
                    resident_chunks.append((p0, p1, fr_4d, fi_4d, rr_raw, ri_raw))
                    ref_chunks_dev[chunk_idx] = (None, None)
                else:
                    ttnn.deallocate(fr_4d)
                    ttnn.deallocate(fi_4d)
                    ttnn.deallocate(rr_raw)
                    ttnn.deallocate(ri_raw)
                    ref_chunks_dev[chunk_idx] = (None, None)

                cc_patch = self._ifft2_half_transposed_to_patch_device(pr_4d, pi_4d, b_fixed, n, slice_size)
                ttnn.deallocate(pr_4d)
                ttnn.deallocate(pi_4d)
                if self.precision != "fp32":
                    cc_out = ttnn.typecast(cc_patch, ttnn.bfloat16)
                    ttnn.deallocate(cc_patch)
                else:
                    cc_out = cc_patch
                if chunk_idx % 4 == 0:
                    self.record_aiclk()
                pending_cc.append((p0, p1, cc_out))

            self.record_aiclk()
            from concurrent.futures import ThreadPoolExecutor

            def _copy_cc(p0_i: int, p1_i: int, cp_i: int, t_host: Any) -> None:
                hp = t_host.float().numpy()[: cp_i * n_frames]
                if slice_size != patch_size:
                    off = (slice_size - patch_size) // 2
                    hp = hp[:, off : off + patch_size, off : off + patch_size]
                cc_patches[p0_i:p1_i] = hp.reshape(cp_i, n_frames, patch_size, patch_size)

            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = []
                for p0, p1, cc_out in pending_cc:
                    cp = p1 - p0
                    t_host = ttnn.to_torch(cc_out)
                    ttnn.deallocate(cc_out)
                    futs.append(pool.submit(_copy_cc, p0, p1, cp, t_host))
                for f in futs:
                    f.result()
            pending_cc.clear()

            ref_pow_host = self._download_fp32(ref_pow_acc).T[:, :w_half].astype(np.float64)
        except Exception:
            for _, _, cc_t in pending_cc:
                ttnn.deallocate(cc_t)
            for _, _, fr_t, fi_t, rr_t, ri_t in resident_chunks:
                ttnn.deallocate(fr_t)
                ttnn.deallocate(fi_t)
                if rr_t is not None:
                    ttnn.deallocate(rr_t)
                if ri_t is not None:
                    ttnn.deallocate(ri_t)
            for rr_t, ri_t in ref_chunks_dev:
                if rr_t is not None:
                    ttnn.deallocate(rr_t)
                if ri_t is not None:
                    ttnn.deallocate(ri_t)
            raise
        finally:
            ttnn.deallocate(wm_tt)
            ttnn.deallocate(neg_wm_tt)
            if ref_pow_acc is not None:
                ttnn.deallocate(ref_pow_acc)

        return cc_patches, resident_chunks, ref_pow_host

    def polish_reextract_resident_tt(
        self,
        resident_chunks: list[tuple[int, int, Any, Any, Any, Any]],
        ref_pow: np.ndarray,
        trajectories_px: np.ndarray,
        dose_weights: np.ndarray,
        k2: np.ndarray,
        *,
        dose_per_frame: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fused on-device separable phase-shift, dose-weighted sum, B-factor reduction, and batched irfft2."""
        ttnn, torch = self._ttnn, self._torch
        n_part, n_frames, _ = trajectories_px.shape
        n = int(ref_pow.shape[0])
        w_half = n // 2 + 1
        w_pad = self.half_width_pad(n)

        kx_col = np.zeros((1, 1, w_pad, 32), dtype=np.float32)
        kx_col[0, 0, :w_half, :] = (2.0 * math.pi * np.fft.rfftfreq(n)).astype(np.float32)[:, None]
        ky_row = np.broadcast_to((2.0 * math.pi * np.fft.fftfreq(n)).astype(np.float32).reshape(1, 1, 1, n), (1, 1, 32, n)).copy()
        kx_tt = self._upload_tile_fp32(kx_col)
        ky_tt = self._upload_tile_fp32(ky_row)

        dw_t = np.zeros((n_frames, w_pad, n), dtype=np.float32)
        dw_t[:, :w_half, :] = np.transpose(dose_weights.astype(np.float32, copy=False), (0, 2, 1))
        dw_tt = self._upload_tile_fp32(dw_t)

        num_acc = ttnn.allocate_tensor_on_device(ttnn.Shape([n_frames, w_pad, n]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)
        pow_acc = ttnn.allocate_tensor_on_device(ttnn.Shape([n_frames, w_pad, n]), ttnn.float32, ttnn.TILE_LAYOUT, self.device, ttnn.DRAM_MEMORY_CONFIG)

        polished = np.empty((n_part, n, n), dtype=np.float32)
        sum_chunks: list[tuple[int, int, Any, Any]] = []

        try:
            for chunk_idx, (p0, p1, fr_4d, fi_4d, ref_r_3d, ref_i_3d) in enumerate(resident_chunks):
                cp = p1 - p0
                p_chunk = int(fr_4d.shape[0])
                try:
                    dx = np.zeros((p_chunk, n_frames, 1, 1), dtype=np.float32)
                    dy = np.zeros((p_chunk, n_frames, 1, 1), dtype=np.float32)
                    dx[:cp, :, 0, 0] = trajectories_px[p0:p1, :, 0].astype(np.float32)
                    dy[:cp, :, 0, 0] = trajectories_px[p0:p1, :, 1].astype(np.float32)

                    dx_tt = ttnn.from_torch(torch.from_numpy(dx), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
                    dy_tt = ttnn.from_torch(torch.from_numpy(dy), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)
                    ang_x = ttnn.multiply(dx_tt, kx_tt)
                    ang_y = ttnn.multiply(dy_tt, ky_tt)
                    ttnn.deallocate(dx_tt)
                    ttnn.deallocate(dy_tt)

                    px_r = ttnn.cos(ang_x)
                    px_i = ttnn.sin(ang_x)
                    ttnn.deallocate(ang_x)
                    py_r = ttnn.cos(ang_y)
                    py_i = ttnn.sin(ang_y)
                    ttnn.deallocate(ang_y)

                    sum_r, sum_i = self._run_polish_reextract_dw_sum(fr_4d, fi_4d, px_r, px_i, py_r, py_i, dw_tt)
                    sum_chunks.append((p0, p1, sum_r, sum_i))

                    self._run_polish_reextract_bfac_accum(
                        fr_4d,
                        fi_4d,
                        px_r,
                        px_i,
                        py_r,
                        py_i,
                        ref_r_3d,
                        ref_i_3d,
                        num_acc,
                        pow_acc,
                        p_valid=cp,
                        accum_prev=(chunk_idx > 0),
                    )
                    ttnn.deallocate(px_r)
                    ttnn.deallocate(px_i)
                    ttnn.deallocate(py_r)
                    ttnn.deallocate(py_i)

                    if chunk_idx % 4 == 0:
                        self.record_aiclk()
                finally:
                    ttnn.deallocate(fr_4d)
                    ttnn.deallocate(fi_4d)
                    ttnn.deallocate(ref_r_3d)
                    ttnn.deallocate(ref_i_3d)

            # Concatenate sum_r / sum_i across all chunks into ONE batched irfft2 call
            pol_chunks: list[tuple[int, int, Any]] = []
            try:
                if len(sum_chunks) > 1 and all(int(c[2].shape[0]) == int(sum_chunks[0][2].shape[0]) for c in sum_chunks):
                    sr_all = ttnn.concat([c[2] for c in sum_chunks], dim=0)
                    si_all = ttnn.concat([c[3] for c in sum_chunks], dim=0)
                    for _, _, sr, si in sum_chunks:
                        ttnn.deallocate(sr)
                        ttnn.deallocate(si)
                    total_p = int(sr_all.shape[0])
                    sum_chunks.clear()
                    pol_all = self._irfft2_half_transposed_device(sr_all, si_all, total_p, n)
                    ttnn.deallocate(sr_all)
                    ttnn.deallocate(si_all)
                    self.record_aiclk()
                    polished[:] = self._download_fp32(pol_all)[:n_part]
                    ttnn.deallocate(pol_all)
                else:
                    for p0, p1, sr, si in sum_chunks:
                        pc = int(sr.shape[0])
                        pol_tt = self._irfft2_half_transposed_device(sr, si, pc, n)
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

            num_host = np.transpose(self._download_fp32(num_acc), (0, 2, 1))[:, :, :w_half].astype(np.float64)
            pow_host = np.transpose(self._download_fp32(pow_acc), (0, 2, 1))[:, :, :w_half].astype(np.float64)
        finally:
            ttnn.deallocate(ky_tt)
            ttnn.deallocate(kx_tt)
            ttnn.deallocate(dw_tt)
            ttnn.deallocate(num_acc)
            ttnn.deallocate(pow_acc)

        k_max = float(np.sqrt(np.max(k2)))
        n_shells = min(12, max(4, n // 16))
        edges = np.linspace(0.05 * k_max, 0.85 * k_max, n_shells + 1)
        k_mag = np.sqrt(k2)
        shell_k2 = 0.5 * (edges[:-1] ** 2 + edges[1:] ** 2)
        shell_masks = [(k_mag >= edges[s]) & (k_mag < edges[s + 1]) for s in range(n_shells)]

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
