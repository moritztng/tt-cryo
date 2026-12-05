"""Reusable FP32 2D FFT primitive for Tenstorrent Blackhole and host CPU.

Implements a tile-aligned four-step (Bailey) Cooley-Tukey 2D FFT that executes
the small radix-N1 and radix-N2 DFT stages on Blackhole's Tensix FPU matrix
engine (``FLOAT32``, ``HiFi4``, ``fp32_dest_acc_en=True``) instead of the scalar
SFPU. Supports arbitrary factorizable sizes (512, 1024, 2048, 4096, K3
5760x4092, K2/Arctica 3838x3710) and both full complex (``fft2``/``ifft2``) and
real-to-complex (``rfft2``/``irfft2``) transforms.

    from tt_microscopy.primitives.fft2d_fp32 import FFT2DFP32

    fft = FFT2DFP32(device=None)          # CPU reference (NumPy)
    spec = fft.rfft2(frame)               # float32 (H, W) -> complex64 (H, W//2+1)
    rec  = fft.irfft2(spec, s=frame.shape)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def factor_length(n: int) -> tuple[int, int]:
    """Factor ``n = n1 * n2`` for a four-step 1D FFT.

    Prefers factors near ``sqrt(n)`` with multiples of 32 (Blackhole tile width)
    so the resulting DFT matrices map cleanly onto the Tensix FPU.
    """
    if n <= 0:
        raise ValueError(f"FFT length must be positive, got {n}")
    if n <= 64:
        return (n, 1)

    root = math.isqrt(n)
    best: tuple[int, int] | None = None
    best_score: tuple[int, int, int] | None = None

    for d in range(1, root + 1):
        if n % d != 0:
            continue
        n1, n2 = n // d, d
        if n2 == 1 and n > 64:
            continue
        # Score: prefer both factors divisible by 32, then one divisible by 32,
        # then balanced aspect ratio (minimizing max(n1, n2)).
        tile_align = int(n1 % 32 == 0) + int(n2 % 32 == 0)
        pow2_bonus = int((n1 & (n1 - 1)) == 0) + int((n2 & (n2 - 1)) == 0)
        score = (tile_align, pow2_bonus, -max(n1, n2))
        if best_score is None or score > best_score:
            best_score = score
            best = (n1, n2)

    if best is None:
        return (n, 1)
    return best


def next_fast_fft_size(n: int, align: int = 64) -> int:
    """Return the smallest size ``>= n`` divisible by ``align`` with tile-friendly factors."""
    if n <= 0:
        raise ValueError(f"Size must be positive, got {n}")
    m = ((n + align - 1) // align) * align
    return max(m, align)


def _dft_matrix(n: int, inverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cos, sin)`` float32 DFT matrix of shape ``(n, n)``.

    Entry ``(m, k)`` is ``exp(sign * 2pi*i * m * k / n)`` with ``sign = -1`` for
    forward and ``+1`` for inverse (unscaled; inverse scales by ``1/N`` once).
    """
    idx = np.arange(n, dtype=np.float64)
    sign = 1.0 if inverse else -1.0
    angles = sign * 2.0 * np.pi * np.outer(idx, idx) / float(n)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _twiddle_matrix(n1: int, n2: int, inverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cos, sin)`` float32 four-step twiddle factors of shape ``(n2, n1)``.

    Entry ``(j, k1)`` is ``exp(sign * 2pi*i * j * k1 / (n1 * n2))``.
    """
    n = n1 * n2
    j = np.arange(n2, dtype=np.float64)[:, None]
    k1 = np.arange(n1, dtype=np.float64)[None, :]
    sign = 1.0 if inverse else -1.0
    angles = sign * 2.0 * np.pi * (j * k1) / float(n)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def four_step_fft1d_numpy(
    xr: np.ndarray,
    xi: np.ndarray | None = None,
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference four-step 1D FFT along the last axis in float32.

    Mirrors the exact matrix-multiply and twiddle sequence executed on Blackhole
    so host tests validate the decomposition directly against ``np.fft.fft``.
    """
    xr = np.asarray(xr, dtype=np.float32)
    orig_shape = xr.shape
    n = orig_shape[-1]
    batch = int(np.prod(orig_shape[:-1])) if xr.ndim > 1 else 1
    xr2 = xr.reshape(batch, n)
    xi2 = None if xi is None else np.asarray(xi, dtype=np.float32).reshape(batch, n)

    n1, n2 = factor_length(n)
    if n2 == 1:
        fr, fi = _dft_matrix(n, inverse=inverse)
        if xi2 is None:
            yr = xr2 @ fr
            yi = xr2 @ fi
        else:
            yr = xr2 @ fr - xi2 @ fi
            yi = xr2 @ fi + xi2 @ fr
        if inverse:
            scale = np.float32(1.0 / n)
            yr = yr * scale
            yi = yi * scale
        return yr.reshape(orig_shape), yi.reshape(orig_shape)

    f1r, f1i = _dft_matrix(n1, inverse=inverse)
    f2r, f2i = _dft_matrix(n2, inverse=inverse)
    twr, twi = _twiddle_matrix(n1, n2, inverse=inverse)

    # Step 1: (B, N1, N2) -> (B, N2, N1) @ F1 -> (B, N2, N1)
    a_r = np.ascontiguousarray(xr2.reshape(batch, n1, n2).transpose(0, 2, 1)).reshape(batch * n2, n1)
    if xi2 is None:
        s1r = (a_r @ f1r).reshape(batch, n2, n1)
        s1i = (a_r @ f1i).reshape(batch, n2, n1)
    else:
        a_i = np.ascontiguousarray(xi2.reshape(batch, n1, n2).transpose(0, 2, 1)).reshape(batch * n2, n1)
        s1r = (a_r @ f1r - a_i @ f1i).reshape(batch, n2, n1)
        s1i = (a_r @ f1i + a_i @ f1r).reshape(batch, n2, n1)

    # Step 2: twiddle multiply (B, N2, N1) * (1, N2, N1)
    t_r = s1r * twr[None, :, :] - s1i * twi[None, :, :]
    t_i = s1r * twi[None, :, :] + s1i * twr[None, :, :]

    # Step 3: transpose to (B, N1, N2) -> (B*N1, N2) @ F2 -> (B, N1, N2)
    b_r = np.ascontiguousarray(t_r.transpose(0, 2, 1)).reshape(batch * n1, n2)
    b_i = np.ascontiguousarray(t_i.transpose(0, 2, 1)).reshape(batch * n1, n2)
    s2r = (b_r @ f2r - b_i @ f2i).reshape(batch, n1, n2)
    s2i = (b_r @ f2i + b_i @ f2r).reshape(batch, n1, n2)

    # Step 4: transpose to (B, N2, N1) -> (B, N)
    yr = np.ascontiguousarray(s2r.transpose(0, 2, 1)).reshape(orig_shape)
    yi = np.ascontiguousarray(s2i.transpose(0, 2, 1)).reshape(orig_shape)

    if inverse:
        scale = np.float32(1.0 / n)
        yr = yr * scale
        yi = yi * scale
    return yr, yi


@dataclass
class _TTPlan1D:
    """Cached device DFT and twiddle tensors for one 1D FFT length and direction."""

    n: int
    n1: int
    n2: int
    inverse: bool
    f1r: Any
    f1i: Any
    f2r: Any | None
    f2i: Any | None
    twr: Any | None
    twi: Any | None


class FFT2DFP32:
    """Reusable FP32 2D FFT primitive (Blackhole FPU four-step or CPU NumPy).

    When ``device`` is ``None``, runs the exact NumPy path (for CPU fallback and
    unit tests). When ``device`` is an open ``ttnn`` Blackhole device, caches
    device-resident DFT/twiddle tables per ``(length, inverse)`` and executes
    the four-step transform on the Tensix FPU in ``FLOAT32`` with ``HiFi4`` and
    ``fp32_dest_acc_en=True``.
    """

    def __init__(
        self,
        device: Any = None,
        *,
        fidelity: str = "HiFi4",
        fp32_acc: bool = True,
    ) -> None:
        self.device = device
        self.fidelity = fidelity
        self.fp32_acc = fp32_acc
        self._ttnn: Any = None
        self._torch: Any = None
        self._compute_cfg: Any = None
        self._plans: dict[tuple[int, bool], _TTPlan1D] = {}

        if device is not None:
            import torch
            import ttnn

            self._ttnn = ttnn
            self._torch = torch
            self._compute_cfg = ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, fidelity),
                math_approx_mode=False,
                fp32_dest_acc_en=fp32_acc,
                packer_l1_acc=True,
            )

    def _to_tt(self, arr: np.ndarray, *, tile: bool = True) -> Any:
        ttnn, torch = self._ttnn, self._torch
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        return ttnn.from_torch(
            t,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )

    def _from_tt(self, tensor: Any) -> np.ndarray:
        return self._ttnn.to_torch(tensor).to(self._torch.float32).numpy()

    def _plan_1d(self, n: int, inverse: bool) -> _TTPlan1D:
        key = (n, inverse)
        plan = self._plans.get(key)
        if plan is not None:
            return plan

        n1, n2 = factor_length(n)
        f1r_np, f1i_np = _dft_matrix(n1, inverse=inverse)
        f1r = self._to_tt(f1r_np, tile=True)
        f1i = self._to_tt(f1i_np, tile=True)

        if n2 == 1:
            plan = _TTPlan1D(n=n, n1=n1, n2=1, inverse=inverse, f1r=f1r, f1i=f1i, f2r=None, f2i=None, twr=None, twi=None)
        else:
            f2r_np, f2i_np = _dft_matrix(n2, inverse=inverse)
            twr_np, twi_np = _twiddle_matrix(n1, n2, inverse=inverse)
            plan = _TTPlan1D(
                n=n,
                n1=n1,
                n2=n2,
                inverse=inverse,
                f1r=f1r,
                f1i=f1i,
                f2r=self._to_tt(f2r_np, tile=True),
                f2i=self._to_tt(f2i_np, tile=True),
                twr=self._to_tt(twr_np[None, :, :], tile=True),
                twi=self._to_tt(twi_np[None, :, :], tile=True),
            )
        self._plans[key] = plan
        return plan

    def _mm(self, a: Any, b: Any) -> Any:
        return self._ttnn.matmul(
            a,
            b,
            dtype=self._ttnn.float32,
            compute_kernel_config=self._compute_cfg,
        )

    def _reshape_permute_2d(
        self,
        t: Any,
        shape3: tuple[int, int, int],
        perm: tuple[int, int, int],
        shape2: tuple[int, int],
        *,
        tile_aligned: bool,
    ) -> Any:
        """Reshape ``(B, M)`` -> ``shape3`` -> ``permute`` -> ``shape2`` safely on Blackhole.

        Stays purely in ``TILE_LAYOUT`` when both inner factors are multiples of 32
        (e.g. 1024=32x32, 2048=64x32, 4096=64x64) and falls back to ``ROW_MAJOR_LAYOUT``
        around the reshape only for non-tile-aligned detector dimensions.
        """
        ttnn = self._ttnn
        if tile_aligned:
            return ttnn.reshape(ttnn.permute(ttnn.reshape(t, shape3), perm), shape2)
        rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
        out_rm = ttnn.reshape(ttnn.permute(ttnn.reshape(rm, shape3), perm), shape2)
        return ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)

    def _fft1d_tt(
        self,
        xr: Any,
        xi: Any | None,
        batch: int,
        n: int,
        *,
        inverse: bool,
    ) -> tuple[Any, Any]:
        """Run four-step 1D FFT on Blackhole on ``(batch, n)`` TILE FLOAT32 tensors."""
        ttnn = self._ttnn
        plan = self._plan_1d(n, inverse=inverse)
        n1, n2 = plan.n1, plan.n2

        if n2 == 1:
            if xi is None:
                yr = self._mm(xr, plan.f1r)
                yi = self._mm(xr, plan.f1i)
            else:
                yr = ttnn.sub(self._mm(xr, plan.f1r), self._mm(xi, plan.f1i))
                yi = ttnn.add(self._mm(xr, plan.f1i), self._mm(xi, plan.f1r))
            if inverse:
                inv_n = 1.0 / float(n)
                yr = ttnn.mul(yr, inv_n)
                yi = ttnn.mul(yi, inv_n)
            return yr, yi

        tile_aligned = (n1 % 32 == 0) and (n2 % 32 == 0)

        # Step 1: (B, N) -> (B, N1, N2) -> (B, N2, N1) -> (B*N2, N1) @ (N1, N1)
        ar = self._reshape_permute_2d(xr, (batch, n1, n2), (0, 2, 1), (batch * n2, n1), tile_aligned=tile_aligned)
        if xi is None:
            s1r = ttnn.reshape(self._mm(ar, plan.f1r), (batch, n2, n1))
            s1i = ttnn.reshape(self._mm(ar, plan.f1i), (batch, n2, n1))
        else:
            ai = self._reshape_permute_2d(xi, (batch, n1, n2), (0, 2, 1), (batch * n2, n1), tile_aligned=tile_aligned)
            s1r = ttnn.reshape(ttnn.sub(self._mm(ar, plan.f1r), self._mm(ai, plan.f1i)), (batch, n2, n1))
            s1i = ttnn.reshape(ttnn.add(self._mm(ar, plan.f1i), self._mm(ai, plan.f1r)), (batch, n2, n1))

        # Step 2: twiddle multiply (B, N2, N1) * (1, N2, N1)
        tr = ttnn.sub(ttnn.mul(s1r, plan.twr), ttnn.mul(s1i, plan.twi))
        ti = ttnn.add(ttnn.mul(s1r, plan.twi), ttnn.mul(s1i, plan.twr))

        # Step 3: (B, N2, N1) -> (B, N1, N2) -> (B*N1, N2) @ (N2, N2)
        if tile_aligned:
            br = ttnn.reshape(ttnn.permute(tr, (0, 2, 1)), (batch * n1, n2))
            bi = ttnn.reshape(ttnn.permute(ti, (0, 2, 1)), (batch * n1, n2))
        else:
            br = ttnn.to_layout(
                ttnn.reshape(ttnn.permute(ttnn.to_layout(tr, ttnn.ROW_MAJOR_LAYOUT), (0, 2, 1)), (batch * n1, n2)),
                ttnn.TILE_LAYOUT,
            )
            bi = ttnn.to_layout(
                ttnn.reshape(ttnn.permute(ttnn.to_layout(ti, ttnn.ROW_MAJOR_LAYOUT), (0, 2, 1)), (batch * n1, n2)),
                ttnn.TILE_LAYOUT,
            )
        s2r = ttnn.reshape(ttnn.sub(self._mm(br, plan.f2r), self._mm(bi, plan.f2i)), (batch, n1, n2))
        s2i = ttnn.reshape(ttnn.add(self._mm(br, plan.f2i), self._mm(bi, plan.f2r)), (batch, n1, n2))

        # Step 4: (B, N1, N2) -> (B, N2, N1) -> (B, N)
        if tile_aligned:
            yr = ttnn.reshape(ttnn.permute(s2r, (0, 2, 1)), (batch, n))
            yi = ttnn.reshape(ttnn.permute(s2i, (0, 2, 1)), (batch, n))
        else:
            yr = ttnn.to_layout(
                ttnn.reshape(ttnn.permute(ttnn.to_layout(s2r, ttnn.ROW_MAJOR_LAYOUT), (0, 2, 1)), (batch, n)),
                ttnn.TILE_LAYOUT,
            )
            yi = ttnn.to_layout(
                ttnn.reshape(ttnn.permute(ttnn.to_layout(s2i, ttnn.ROW_MAJOR_LAYOUT), (0, 2, 1)), (batch, n)),
                ttnn.TILE_LAYOUT,
            )

        if inverse:
            inv_n = 1.0 / float(n)
            yr = ttnn.mul(yr, inv_n)
            yi = ttnn.mul(yi, inv_n)
        return yr, yi

    def fft2_device(self, xr: Any, xi: Any | None, h: int, w: int, *, inverse: bool = False) -> tuple[Any, Any]:
        """2D FFT on device-resident ``(H, W)`` TILE FLOAT32 tensors."""
        ttnn = self._ttnn
        # Leg 1: rows (batch=H, length=W)
        r0, i0 = self._fft1d_tt(xr, xi, h, w, inverse=inverse)
        # Transpose to (W, H)
        r0t = ttnn.permute(r0, (1, 0))
        i0t = ttnn.permute(i0, (1, 0))
        # Leg 2: columns (batch=W, length=H)
        r1t, i1t = self._fft1d_tt(r0t, i0t, w, h, inverse=inverse)
        # Transpose back to (H, W)
        return ttnn.permute(r1t, (1, 0)), ttnn.permute(i1t, (1, 0))

    def rfft2_device(self, xr: Any, h: int, w: int) -> tuple[Any, Any]:
        """Real-to-complex 2D FFT on device-resident ``(H, W)`` tensor.

        Slices to a tile-aligned half-spectrum ``w_pad = ceil((w//2+1)/32)*32``
        before Leg 2 so all slices and transposes stay tile-aligned on Blackhole,
        then trims to exact ``w//2+1`` columns.
        """
        ttnn = self._ttnn
        w_half = w // 2 + 1
        w_pad = min(w, ((w_half + 31) // 32) * 32)
        r0, i0 = self._fft1d_tt(xr, None, h, w, inverse=False)
        r0_h = ttnn.slice(r0, [0, 0], [h, w_pad]) if w_pad < w else r0
        i0_h = ttnn.slice(i0, [0, 0], [h, w_pad]) if w_pad < w else i0
        r0t = ttnn.permute(r0_h, (1, 0))
        i0t = ttnn.permute(i0_h, (1, 0))
        r1t, i1t = self._fft1d_tt(r0t, i0t, w_pad, h, inverse=False)
        yr = ttnn.permute(r1t, (1, 0))
        yi = ttnn.permute(i1t, (1, 0))
        if w_pad != w_half:
            yr = ttnn.slice(yr, [0, 0], [h, w_half])
            yi = ttnn.slice(yi, [0, 0], [h, w_half])
        return yr, yi

    def rfft2_device_batched(self, xr: Any, b: int, h: int, w: int) -> tuple[Any, Any]:
        """Batched real-to-complex 2D FFT on device-resident ``(B, H, W)`` tensor."""
        ttnn = self._ttnn
        w_half = w // 2 + 1
        w_pad = min(w, ((w_half + 31) // 32) * 32)
        xr_2d = ttnn.reshape(xr, (b * h, w))
        r0_2d, i0_2d = self._fft1d_tt(xr_2d, None, b * h, w, inverse=False)
        r0_h = ttnn.slice(r0_2d, [0, 0], [b * h, w_pad]) if w_pad < w else r0_2d
        i0_h = ttnn.slice(i0_2d, [0, 0], [b * h, w_pad]) if w_pad < w else i0_2d
        r0_3d = ttnn.reshape(r0_h, (b, h, w_pad))
        i0_3d = ttnn.reshape(i0_h, (b, h, w_pad))
        r0t = ttnn.reshape(ttnn.permute(r0_3d, (0, 2, 1)), (b * w_pad, h))
        i0t = ttnn.reshape(ttnn.permute(i0_3d, (0, 2, 1)), (b * w_pad, h))
        r1t, i1t = self._fft1d_tt(r0t, i0t, b * w_pad, h, inverse=False)
        yr = ttnn.permute(ttnn.reshape(r1t, (b, w_pad, h)), (0, 2, 1))
        yi = ttnn.permute(ttnn.reshape(i1t, (b, w_pad, h)), (0, 2, 1))
        if w_pad != w_half:
            yr = ttnn.slice(yr, [0, 0, 0], [b, h, w_half])
            yi = ttnn.slice(yi, [0, 0, 0], [b, h, w_half])
        return yr, yi

    def fft2(self, x: np.ndarray) -> np.ndarray:
        """Forward 2D complex FFT of shape ``(H, W)`` or ``(B, H, W)`` -> ``complex64``."""
        arr = np.asarray(x)
        if arr.ndim == 2:
            return self._fft2_single(arr, inverse=False)
        if arr.ndim == 3:
            return np.stack([self._fft2_single(arr[i], inverse=False) for i in range(arr.shape[0])], axis=0)
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    def ifft2(self, x: np.ndarray) -> np.ndarray:
        """Inverse 2D complex FFT of shape ``(H, W)`` or ``(B, H, W)`` -> ``complex64``."""
        arr = np.asarray(x)
        if arr.ndim == 2:
            return self._fft2_single(arr, inverse=True)
        if arr.ndim == 3:
            return np.stack([self._fft2_single(arr[i], inverse=True) for i in range(arr.shape[0])], axis=0)
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    def rfft2(self, x: np.ndarray) -> np.ndarray:
        """Forward 2D real-to-complex FFT of shape ``(H, W)`` or ``(B, H, W)`` -> ``complex64``."""
        arr = np.asarray(x, dtype=np.float32)
        if self.device is None:
            return np.fft.rfft2(arr).astype(np.complex64, copy=False)
        if arr.ndim == 2:
            h, w = arr.shape
            xr = self._to_tt(arr, tile=True)
            yr, yi = self.rfft2_device(xr, h, w)
            return (self._from_tt(yr) + 1j * self._from_tt(yi)).astype(np.complex64, copy=False)
        if arr.ndim == 3:
            return np.stack([self.rfft2(arr[i]) for i in range(arr.shape[0])], axis=0)
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    def irfft2(self, spec: np.ndarray, s: tuple[int, int] | None = None) -> np.ndarray:
        """Inverse 2D Hermitian-to-real FFT of shape ``(H, W//2+1)`` or ``(B, H, W//2+1)`` -> ``float32``."""
        arr = np.asarray(spec, dtype=np.complex64)
        if self.device is None:
            return np.fft.irfft2(arr, s=s).astype(np.float32, copy=False)
        if arr.ndim == 2:
            h = s[0] if s is not None else arr.shape[0]
            w = s[1] if s is not None else (arr.shape[1] - 1) * 2
            full = _expand_hermitian_2d(arr, h, w)
            xr = self._to_tt(full.real, tile=True)
            xi = self._to_tt(full.imag, tile=True)
            yr, _ = self.fft2_device(xr, xi, h, w, inverse=True)
            return self._from_tt(yr).astype(np.float32, copy=False)
        if arr.ndim == 3:
            return np.stack([self.irfft2(arr[i], s=s) for i in range(arr.shape[0])], axis=0)
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    def _fft2_single(self, arr: np.ndarray, *, inverse: bool) -> np.ndarray:
        if self.device is None:
            fn = np.fft.ifft2 if inverse else np.fft.fft2
            return fn(arr).astype(np.complex64, copy=False)
        h, w = arr.shape
        if np.iscomplexobj(arr):
            xr = self._to_tt(arr.real, tile=True)
            xi = self._to_tt(arr.imag, tile=True)
        else:
            xr = self._to_tt(arr, tile=True)
            xi = None
        yr, yi = self.fft2_device(xr, xi, h, w, inverse=inverse)
        return (self._from_tt(yr) + 1j * self._from_tt(yi)).astype(np.complex64, copy=False)


def _expand_hermitian_2d(half: np.ndarray, h: int, w: int) -> np.ndarray:
    """Expand a half-spectrum ``(H, W//2+1)`` into a full ``(H, W)`` Hermitian spectrum."""
    w_half = w // 2 + 1
    if half.shape != (h, w_half):
        raise ValueError(f"Expected half-spectrum shape {(h, w_half)}, got {half.shape}")
    full = np.empty((h, w), dtype=np.complex64)
    full[:, :w_half] = half
    neg_cols = w - w_half
    if neg_cols > 0:
        # F[y, w - x] = conj(F[(h - y) % h, x]) for x = 1 .. neg_cols
        y_neg = (-np.arange(h)) % h
        src = half[y_neg, 1 : 1 + neg_cols]
        full[:, w_half:] = np.conj(src[:, ::-1])
    return full


def phase_correlation_shift(
    ref: np.ndarray,
    mov: np.ndarray,
    *,
    fft: FFT2DFP32 | None = None,
    bfactor: float = 0.0,
    search_window: int = 128,
) -> tuple[float, float]:
    """Estimate sub-pixel shift ``(dx, dy)`` moving ``mov`` onto ``ref``.

    Uses FFT cross-correlation with optional Gaussian lowpass and 2D parabolic
    peak refinement around the integer maximum.
    """
    engine = fft if fft is not None else FFT2DFP32(device=None)
    h, w = ref.shape
    f_ref = engine.rfft2(np.asarray(ref, dtype=np.float32))
    f_mov = engine.rfft2(np.asarray(mov, dtype=np.float32))
    xcorr = f_ref * np.conj(f_mov)
    xcorr[0, 0] = 0.0
    if bfactor > 0.0:
        fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
        xcorr *= np.exp(-0.25 * float(bfactor) * (fx * fx + fy * fy)).astype(np.float32)
    surf = engine.irfft2(xcorr, s=(h, w))
    return find_subpixel_peak(surf, search_window=search_window)


def find_subpixel_peak(surface: np.ndarray, *, search_window: int = 128) -> tuple[float, float]:
    """Find sub-pixel peak offset ``(dx, dy)`` in an unshifted correlation surface.

    The zero-lag peak sits at ``(0, 0)``. Restricts the search to ``[-W//2, W//2)``
    around ``(0, 0)`` (wrapped periodically) and refines with 1D parabolic fits.
    """
    h, w = surface.shape
    win_y = min(search_window, h)
    win_x = min(search_window, w)
    centered = np.fft.fftshift(surface)
    cy, cx = h // 2, w // 2
    y0, x0 = cy - win_y // 2, cx - win_x // 2
    patch = centered[y0 : y0 + win_y, x0 : x0 + win_x]

    flat_idx = int(np.argmax(patch))
    py, px = divmod(flat_idx, win_x)

    def _parabola(vm: float, v0: float, vp: float) -> float:
        denom = vm - 2.0 * v0 + vp
        if abs(denom) < 1e-12:
            return 0.0
        delta = 0.5 * (vm - vp) / denom
        return float(np.clip(delta, -0.5, 0.5))

    sub_y = 0.0
    if 0 < py < win_y - 1:
        sub_y = _parabola(float(patch[py - 1, px]), float(patch[py, px]), float(patch[py + 1, px]))
    sub_x = 0.0
    if 0 < px < win_x - 1:
        sub_x = _parabola(float(patch[py, px - 1]), float(patch[py, px]), float(patch[py, px + 1]))

    dy = (y0 + py - cy) + sub_y
    dx = (x0 + px - cx) + sub_x
    return float(dx), float(dy)
