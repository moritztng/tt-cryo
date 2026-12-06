"""Reusable FP32 2D FFT primitive for Tenstorrent Blackhole and host CPU.

Implements a tile-aligned four-step (Bailey) Cooley-Tukey 2D FFT that executes
the small radix-N1 and radix-N2 DFT stages on Blackhole's Tensix FPU matrix
engine instead of the scalar SFPU.

Two device precision modes are supported:
- ``precision="fp32"`` (default): 3-slice fixed-point Ozaki FPU matmul
  (5-bit slices in ``bfloat16`` with ``HiFi2`` and ``fp32_dest_acc_en=True``),
  eliminating Tensix FPU shared-exponent alignment truncation to achieve strict
  FP32 parity (relative L2 error ``< 1e-4`` vs ``numpy.fft.rfft2``).
- ``precision="fast"``: single-pass ``FLOAT32`` ``HiFi4`` matmul with fused
  real/imaginary DFT projections (relative L2 error ``~2.5e-3``, sub-pixel
  shift error ``< 0.02 px``, MotionCor3 dose-weighted PCC ``>= 0.9999``).

Supports power-of-2 sizes (512, 1024, 2048, 4096) and non-power-of-2 detector
frames (K3 5760x4092, K2/Arctica 3838x3710) for ``fft2``, ``ifft2``, ``rfft2``,
and ``irfft2``.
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
    if n <= 256:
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
        tile_align = int(n1 % 32 == 0) + int(n2 % 32 == 0)
        pow2_bonus = int(n1 >= 32 and (n1 & (n1 - 1)) == 0) + int(n2 >= 32 and (n2 & (n2 - 1)) == 0)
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
    """Return ``(cos, sin)`` float32 DFT matrix of shape ``(n, n)``."""
    idx = np.arange(n, dtype=np.float64)
    sign = 1.0 if inverse else -1.0
    angles = sign * 2.0 * np.pi * np.outer(idx, idx) / float(n)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _twiddle_matrix(n1: int, n2: int, inverse: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cos, sin)`` float32 four-step twiddle factors of shape ``(n2, n1)``."""
    n = n1 * n2
    j = np.arange(n2, dtype=np.float64)[:, None]
    k1 = np.arange(n1, dtype=np.float64)[None, :]
    sign = 1.0 if inverse else -1.0
    angles = sign * 2.0 * np.pi * (j * k1) / float(n)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _ozaki_split_np(x: np.ndarray, step: float = 64.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a bounded ``[-1, 1]`` float32 matrix into 3 exact 7-bit fixed-point slices."""
    s0 = step * 0.5  # 32.0 -> integers in [-32, 32]
    s1 = s0 * step   # 2048.0
    x0 = np.round(x * s0) / s0
    r1 = x - x0
    x1 = np.round(r1 * s1) / s1
    x2 = r1 - x1
    return (
        x0.astype(np.float32),
        x1.astype(np.float32),
        x2.astype(np.float32),
    )


def four_step_fft1d_numpy(
    xr: np.ndarray,
    xi: np.ndarray | None = None,
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference four-step 1D FFT along the last axis in float32."""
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

    a_r = np.ascontiguousarray(xr2.reshape(batch, n1, n2).transpose(0, 2, 1)).reshape(batch * n2, n1)
    if xi2 is None:
        s1r = (a_r @ f1r).reshape(batch, n2, n1)
        s1i = (a_r @ f1i).reshape(batch, n2, n1)
    else:
        a_i = np.ascontiguousarray(xi2.reshape(batch, n1, n2).transpose(0, 2, 1)).reshape(batch * n2, n1)
        s1r = (a_r @ f1r - a_i @ f1i).reshape(batch, n2, n1)
        s1i = (a_r @ f1i + a_i @ f1r).reshape(batch, n2, n1)

    t_r = s1r * twr[None, :, :] - s1i * twi[None, :, :]
    t_i = s1r * twi[None, :, :] + s1i * twr[None, :, :]

    b_r = np.ascontiguousarray(t_r.transpose(0, 2, 1)).reshape(batch * n1, n2)
    b_i = np.ascontiguousarray(t_i.transpose(0, 2, 1)).reshape(batch * n1, n2)
    s2r = (b_r @ f2r - b_i @ f2i).reshape(batch, n1, n2)
    s2i = (b_r @ f2i + b_i @ f2r).reshape(batch, n1, n2)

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
    n1_pad: int
    n2_pad: int
    inverse: bool
    # Single-pass FLOAT32 DFT matrices (zero-padded to n1_pad/n2_pad when n2 > 1)
    f1r: Any
    f1i: Any
    f2r: Any | None
    f2i: Any | None
    twr: Any | None
    twi: Any | None
    # 3-slice Ozaki BF16 DFT matrices (separate fr_oz, fi_oz to avoid concat+slice)
    f1r_oz: tuple[Any, Any, Any] | None = None
    f1i_oz: tuple[Any, Any, Any] | None = None
    f2r_oz: tuple[Any, Any, Any] | None = None
    f2i_oz: tuple[Any, Any, Any] | None = None
    # Pruned F2 matrices keyed by n2_keep (for rfft2 half-spectrum)
    f2_pruned: dict[int, tuple[Any, Any, tuple[Any, Any, Any] | None, tuple[Any, Any, Any] | None]] | None = None


class FFT2DFP32:
    """Reusable FP32 2D FFT primitive (Blackhole FPU four-step or CPU NumPy).

    When ``device`` is ``None``, runs NumPy directly (CPU fallback & reference).
    When ``device`` is an open ``ttnn`` Blackhole device:
    - ``precision="fp32"`` uses 3-slice fixed-point Ozaki matmuls for strict
      FP32 parity (``rel_l2 < 1e-4`` vs ``np.fft.rfft2``).
    - ``precision="fast"`` uses single-pass ``FLOAT32`` ``HiFi4`` fused matmuls
      (``rel_l2 ~ 2.5e-3``, sub-pixel shift error ``< 0.02 px``) for maximum
      throughput in MotionCor3 alignment and summation.
    """

    def __init__(
        self,
        device: Any = None,
        *,
        precision: str = "fp32",
        fidelity: str = "HiFi4",
        fp32_acc: bool = True,
    ) -> None:
        if precision not in ("fp32", "fast"):
            raise ValueError(f"precision must be 'fp32' or 'fast', got {precision!r}")
        self.device = device
        self.precision = precision
        self.fidelity = fidelity
        self.fp32_acc = fp32_acc
        self._ttnn: Any = None
        self._torch: Any = None
        self._compute_cfg: Any = None
        self._ozaki_cfg: Any = None
        self._plans: dict[tuple[int, bool], _TTPlan1D] = {}
        self._hermitian_weights: dict[tuple[int, int], Any] = {}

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
                packer_l1_acc=False,
            )
            self._ozaki_cfg = ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )

    def _to_tt(self, arr: np.ndarray, *, tile: bool = True, dtype: Any = None) -> Any:
        ttnn, torch = self._ttnn, self._torch
        dt = ttnn.float32 if dtype is None else dtype
        if isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.flags.c_contiguous:
            t = torch.from_numpy(arr)
        else:
            t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if dt == ttnn.bfloat16:
            t = t.to(torch.bfloat16)
        if (
            tile
            and dt == ttnn.float32
            and t.ndim >= 2
            and t.shape[-2] % 32 == 0
            and t.shape[-1] % 32 == 0
            and t.numel() >= 1024 * 1024
        ):
            rm = ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            out = ttnn.tilize(rm)
            ttnn.deallocate(rm)
            return out
        return ttnn.from_torch(
            t,
            dtype=dt,
            layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
        )

    def _get_hermitian_weights(self, w: int, w_pad: int) -> Any:
        key = (w, w_pad)
        hw_tt = self._hermitian_weights.get(key)
        if hw_tt is None:
            hw = np.zeros((1, w_pad), dtype=np.float32)
            hw[0, 0] = 1.0
            hw[0, 1 : w // 2] = 2.0
            if w % 2 == 0:
                hw[0, w // 2] = 1.0
            elif w > 1:
                hw[0, w // 2] = 2.0
            hw_tt = self._to_tt(hw, tile=True)
            self._hermitian_weights[key] = hw_tt
        return hw_tt

    def rfft2_padded_width(self, h: int, w: int) -> int:
        w_half = w // 2 + 1
        if self._is_4d_tile_aligned(h, w):
            w1, w2 = factor_length(w)
            w2_keep = min(w2, (w_half + w1 - 1) // w1)
            return w2_keep * w1
        return min(w, ((w_half + 31) // 32) * 32)

    def _from_tt(self, tensor: Any) -> np.ndarray:
        return self._ttnn.to_torch(tensor).to(self._torch.float32).numpy()

    def _make_ozaki_pair(
        self, fr_np: np.ndarray, fi_np: np.ndarray
    ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]]:
        ttnn = self._ttnn
        fr0, fr1, fr2 = _ozaki_split_np(fr_np)
        fi0, fi1, fi2 = _ozaki_split_np(fi_np)
        return (
            (
                self._to_tt(fr0, tile=True, dtype=ttnn.bfloat16),
                self._to_tt(fr1, tile=True, dtype=ttnn.bfloat16),
                self._to_tt(fr2, tile=True, dtype=ttnn.bfloat16),
            ),
            (
                self._to_tt(fi0, tile=True, dtype=ttnn.bfloat16),
                self._to_tt(fi1, tile=True, dtype=ttnn.bfloat16),
                self._to_tt(fi2, tile=True, dtype=ttnn.bfloat16),
            ),
        )

    @staticmethod
    def _pad_mat_2d(mat: np.ndarray, r_pad: int, c_pad: int) -> np.ndarray:
        if mat.shape == (r_pad, c_pad):
            return mat
        out = np.zeros((r_pad, c_pad), dtype=np.float32)
        out[: mat.shape[0], : mat.shape[1]] = mat
        return out

    def _plan_1d(self, n: int, inverse: bool) -> _TTPlan1D:
        key = (n, inverse)
        plan = self._plans.get(key)
        if plan is not None:
            if self.precision == "fp32" and plan.f1r_oz is None:
                f1r_np, f1i_np = _dft_matrix(plan.n1, inverse=inverse)
                if plan.n2 > 1:
                    f1r_np = self._pad_mat_2d(f1r_np, plan.n1_pad, plan.n1_pad)
                    f1i_np = self._pad_mat_2d(f1i_np, plan.n1_pad, plan.n1_pad)
                plan.f1r_oz, plan.f1i_oz = self._make_ozaki_pair(f1r_np, f1i_np)
                if plan.n2 > 1:
                    f2r_np, f2i_np = _dft_matrix(plan.n2, inverse=inverse)
                    f2r_np = self._pad_mat_2d(f2r_np, plan.n2_pad, plan.n2_pad)
                    f2i_np = self._pad_mat_2d(f2i_np, plan.n2_pad, plan.n2_pad)
                    plan.f2r_oz, plan.f2i_oz = self._make_ozaki_pair(f2r_np, f2i_np)
            return plan

        n1, n2 = factor_length(n)
        n1_pad = ((n1 + 31) // 32) * 32 if n2 > 1 else n1
        n2_pad = ((n2 + 31) // 32) * 32 if n2 > 1 else 1
        f1r_np, f1i_np = _dft_matrix(n1, inverse=inverse)
        if n2 > 1:
            f1r_np = self._pad_mat_2d(f1r_np, n1_pad, n1_pad)
            f1i_np = self._pad_mat_2d(f1i_np, n1_pad, n1_pad)
        f1r = self._to_tt(f1r_np, tile=True)
        f1i = self._to_tt(f1i_np, tile=True)
        f1r_oz, f1i_oz = self._make_ozaki_pair(f1r_np, f1i_np) if self.precision == "fp32" else (None, None)

        if n2 == 1:
            plan = _TTPlan1D(
                n=n,
                n1=n1,
                n2=1,
                n1_pad=n1_pad,
                n2_pad=1,
                inverse=inverse,
                f1r=f1r,
                f1i=f1i,
                f2r=None,
                f2i=None,
                twr=None,
                twi=None,
                f1r_oz=f1r_oz,
                f1i_oz=f1i_oz,
                f2r_oz=None,
                f2i_oz=None,
                f2_pruned={},
            )
        else:
            f2r_np, f2i_np = _dft_matrix(n2, inverse=inverse)
            f2r_np = self._pad_mat_2d(f2r_np, n2_pad, n2_pad)
            f2i_np = self._pad_mat_2d(f2i_np, n2_pad, n2_pad)
            twr_np, twi_np = _twiddle_matrix(n1, n2, inverse=inverse)
            twr_np = self._pad_mat_2d(twr_np, n2_pad, n1_pad)
            twi_np = self._pad_mat_2d(twi_np, n2_pad, n1_pad)
            f2r_oz, f2i_oz = self._make_ozaki_pair(f2r_np, f2i_np) if self.precision == "fp32" else (None, None)
            plan = _TTPlan1D(
                n=n,
                n1=n1,
                n2=n2,
                n1_pad=n1_pad,
                n2_pad=n2_pad,
                inverse=inverse,
                f1r=f1r,
                f1i=f1i,
                f2r=self._to_tt(f2r_np, tile=True),
                f2i=self._to_tt(f2i_np, tile=True),
                twr=self._to_tt(twr_np[None, :, :], tile=True),
                twi=self._to_tt(twi_np[None, :, :], tile=True),
                f1r_oz=f1r_oz,
                f1i_oz=f1i_oz,
                f2r_oz=f2r_oz,
                f2i_oz=f2i_oz,
                f2_pruned={},
            )
        self._plans[key] = plan
        return plan

    def _get_f2_pruned(
        self, plan: _TTPlan1D, n2_keep: int
    ) -> tuple[Any, Any, tuple[Any, Any, Any] | None, tuple[Any, Any, Any] | None, int]:
        n2_keep_pad = ((n2_keep + 31) // 32) * 32
        if n2_keep_pad >= plan.n2_pad:
            return plan.f2r, plan.f2i, plan.f2r_oz, plan.f2i_oz, plan.n2_pad
        cache = plan.f2_pruned
        assert cache is not None
        entry = cache.get(n2_keep)
        if entry is not None:
            f2r, f2i, f2r_oz, f2i_oz = entry
            if self.precision == "fp32" and f2r_oz is None:
                f2r_np, f2i_np = _dft_matrix(plan.n2, inverse=plan.inverse)
                f2r_np = self._pad_mat_2d(f2r_np[:, :n2_keep], plan.n2_pad, n2_keep_pad)
                f2i_np = self._pad_mat_2d(f2i_np[:, :n2_keep], plan.n2_pad, n2_keep_pad)
                f2r_oz, f2i_oz = self._make_ozaki_pair(f2r_np, f2i_np)
                cache[n2_keep] = (f2r, f2i, f2r_oz, f2i_oz)
            return f2r, f2i, f2r_oz, f2i_oz, n2_keep_pad
        f2r_np, f2i_np = _dft_matrix(plan.n2, inverse=plan.inverse)
        f2r_np = self._pad_mat_2d(f2r_np[:, :n2_keep], plan.n2_pad, n2_keep_pad)
        f2i_np = self._pad_mat_2d(f2i_np[:, :n2_keep], plan.n2_pad, n2_keep_pad)
        f2r = self._to_tt(f2r_np, tile=True)
        f2i = self._to_tt(f2i_np, tile=True)
        f2r_oz, f2i_oz = self._make_ozaki_pair(f2r_np, f2i_np) if self.precision == "fp32" else (None, None)
        cache[n2_keep] = (f2r, f2i, f2r_oz, f2i_oz)
        return f2r, f2i, f2r_oz, f2i_oz, n2_keep_pad

    def _mm_fast(self, a: Any, b: Any) -> Any:
        ttnn = self._ttnn
        shape = tuple(int(d) for d in a.shape)
        if len(shape) > 2 and shape[-2] % 32 == 0 and shape[-1] % 32 == 0 and int(b.shape[-1]) % 32 == 0:
            rows = 1
            for d in shape[:-1]:
                rows *= d
            a2 = ttnn.reshape(a, (rows, shape[-1]))
            y2 = ttnn.matmul(
                a2,
                b,
                dtype=ttnn.float32,
                compute_kernel_config=self._compute_cfg,
            )
            return ttnn.reshape(y2, (*shape[:-1], int(b.shape[-1])))
        return ttnn.matmul(
            a,
            b,
            dtype=ttnn.float32,
            compute_kernel_config=self._compute_cfg,
        )

    def _mm_ozaki_pair(
        self,
        a_f32: Any,
        br_slices: tuple[Any, Any, Any],
        bi_slices: tuple[Any, Any, Any],
    ) -> tuple[Any, Any]:
        """3-slice 6-bit fixed-point Ozaki matmul: returns ``(a @ br, a @ bi)`` in FP32.

        Splits ``a_f32`` once and applies both ``br`` and ``bi`` with 6 HiFi2
        BF16 matmuls each. For ``K > 64``, chunks the BF16 slices into ``<=64``
        K-blocks so ``ttnn.matmul`` keeps partial sums in ``fp32_dest_acc``
        without cross-block K-reduction TF32 truncation.
        """
        ttnn = self._ttnn
        rows, cols = int(a_f32.shape[0]), int(a_f32.shape[1])
        max_rows = 262144
        if rows > max_rows:
            r_parts, i_parts = [], []
            for r0 in range(0, rows, max_rows):
                r1 = min(r0 + max_rows, rows)
                sub = ttnn.slice(a_f32, [r0, 0], [r1, cols])
                pr, pi = self._mm_ozaki_pair(sub, br_slices, bi_slices)
                ttnn.deallocate(sub)
                r_parts.append(pr)
                i_parts.append(pi)
            outr = ttnn.concat(r_parts, dim=0)
            outi = ttnn.concat(i_parts, dim=0)
            for p in r_parts:
                ttnn.deallocate(p)
            for p in i_parts:
                ttnn.deallocate(p)
            return outr, outi

        abs_a = ttnn.abs(a_f32)
        max_val = float(ttnn.to_torch(ttnn.max(abs_a)).item())
        ttnn.deallocate(abs_a)
        cfg = self._ozaki_cfg
        if max_val <= 1e-30:
            a_bf = ttnn.typecast(a_f32, ttnn.bfloat16)
            outr = ttnn.matmul(a_bf, br_slices[0], dtype=ttnn.float32, compute_kernel_config=cfg)
            outi = ttnn.matmul(a_bf, bi_slices[0], dtype=ttnn.float32, compute_kernel_config=cfg)
            ttnn.deallocate(a_bf)
            return outr, outi

        exp = math.ceil(math.log2(max_val))
        s0 = float(2.0 ** (5 - exp))
        s1 = s0 * 64.0

        a0_f32 = ttnn.mul(ttnn.round(ttnn.mul(a_f32, s0)), 1.0 / s0)
        r1 = ttnn.sub(a_f32, a0_f32)
        a1_f32 = ttnn.mul(ttnn.round(ttnn.mul(r1, s1)), 1.0 / s1)
        a2_f32 = ttnn.sub(r1, a1_f32)
        ttnn.deallocate(r1)

        a_sl = [
            ttnn.typecast(a0_f32, ttnn.bfloat16),
            ttnn.typecast(a1_f32, ttnn.bfloat16),
            ttnn.typecast(a2_f32, ttnn.bfloat16),
        ]
        ttnn.deallocate(a0_f32)
        ttnn.deallocate(a1_f32)
        ttnn.deallocate(a2_f32)

        acc_r: Any = None
        acc_i: Any = None
        if cols <= 64:
            for i in range(3):
                for j in range(min(3, 4 - i)):
                    pr = ttnn.matmul(a_sl[i], br_slices[j], dtype=ttnn.float32, compute_kernel_config=cfg)
                    if acc_r is None:
                        acc_r = pr
                    else:
                        ttnn.add_(acc_r, pr)
                        ttnn.deallocate(pr)
                    pi = ttnn.matmul(a_sl[i], bi_slices[j], dtype=ttnn.float32, compute_kernel_config=cfg)
                    if acc_i is None:
                        acc_i = pi
                    else:
                        ttnn.add_(acc_i, pi)
                        ttnn.deallocate(pi)
        else:
            # Leading terms (i+j <= 1) are large enough for cross-block K TF32
            # truncation to matter; tail terms (i+j >= 2, <= 2^-12 scale) run un-chunked.
            out_cols = int(br_slices[0].shape[1])
            for c0 in range(0, cols, 64):
                c1 = min(c0 + 64, cols)
                a_sub = [ttnn.slice(a_sl[0], [0, c0], [rows, c1]), ttnn.slice(a_sl[1], [0, c0], [rows, c1])]
                br_sub = [ttnn.slice(br_slices[0], [c0, 0], [c1, out_cols]), ttnn.slice(br_slices[1], [c0, 0], [c1, out_cols])]
                bi_sub = [ttnn.slice(bi_slices[0], [c0, 0], [c1, out_cols]), ttnn.slice(bi_slices[1], [c0, 0], [c1, out_cols])]
                for i, j in ((0, 0), (0, 1), (1, 0)):
                    pr = ttnn.matmul(a_sub[i], br_sub[j], dtype=ttnn.float32, compute_kernel_config=cfg)
                    if acc_r is None:
                        acc_r = pr
                    else:
                        ttnn.add_(acc_r, pr)
                        ttnn.deallocate(pr)
                    pi = ttnn.matmul(a_sub[i], bi_sub[j], dtype=ttnn.float32, compute_kernel_config=cfg)
                    if acc_i is None:
                        acc_i = pi
                    else:
                        ttnn.add_(acc_i, pi)
                        ttnn.deallocate(pi)
                for t in a_sub:
                    ttnn.deallocate(t)
                for b in br_sub:
                    ttnn.deallocate(b)
                for b in bi_sub:
                    ttnn.deallocate(b)
            for i, j in ((0, 2), (1, 1), (2, 0), (1, 2), (2, 1)):
                pr = ttnn.matmul(a_sl[i], br_slices[j], dtype=ttnn.float32, compute_kernel_config=cfg)
                ttnn.add_(acc_r, pr)
                ttnn.deallocate(pr)
                pi = ttnn.matmul(a_sl[i], bi_slices[j], dtype=ttnn.float32, compute_kernel_config=cfg)
                ttnn.add_(acc_i, pi)
                ttnn.deallocate(pi)

        for t in a_sl:
            ttnn.deallocate(t)
        return acc_r, acc_i

    def _project_dft(
        self,
        ar: Any,
        ai: Any | None,
        fr: Any,
        fi: Any,
        fr_oz: tuple[Any, Any, Any] | None,
        fi_oz: tuple[Any, Any, Any] | None,
    ) -> tuple[Any, Any]:
        """Compute ``(ar + i*ai) @ (fr + i*fi)`` returning ``(yr, yi)``."""
        ttnn = self._ttnn
        if self.precision == "fp32" and fr_oz is not None and fi_oz is not None:
            ar_fr, ar_fi = self._mm_ozaki_pair(ar, fr_oz, fi_oz)
            if ai is None:
                return ar_fr, ar_fi
            ai_fr, ai_fi = self._mm_ozaki_pair(ai, fr_oz, fi_oz)
            ttnn.sub_(ar_fr, ai_fi)
            ttnn.add_(ar_fi, ai_fr)
            ttnn.deallocate(ai_fr)
            ttnn.deallocate(ai_fi)
            return ar_fr, ar_fi

        # Fast path: separate 2D matmuls (1.8x faster than fused [fr|fi] + 2x slice)
        ar_fr = self._mm_fast(ar, fr)
        ar_fi = self._mm_fast(ar, fi)
        if ai is None:
            return ar_fr, ar_fi
        ai_fi = self._mm_fast(ai, fi)
        ttnn.sub_(ar_fr, ai_fi)
        ttnn.deallocate(ai_fi)
        ai_fr = self._mm_fast(ai, fr)
        ttnn.add_(ar_fi, ai_fr)
        ttnn.deallocate(ai_fr)
        return ar_fr, ar_fi

    def _transpose_last2(self, t: Any, *, tile_aligned: bool = True) -> Any:
        """Transpose dims ``(-2, -1)`` in ``TILE_LAYOUT``.

        On Blackhole, ``ttnn.transpose`` on ``FLOAT32`` unpacks through the
        19-bit TF32 SrcA path (``~4e-4`` error per transpose). In
        ``precision="fp32"``, we split ``t = hi(bf16) + rem(f32)``, transpose
        both in ``TILE_LAYOUT`` (``hi`` is exact, ``rem`` is ``2^-8`` smaller),
        and recombine for ``~6e-7`` relative L2 accuracy with zero ROW_MAJOR
        conversion.
        """
        del tile_aligned
        ttnn = self._ttnn
        if self.precision != "fp32":
            return ttnn.transpose(t, -2, -1)
        hi = ttnn.typecast(t, ttnn.bfloat16)
        hi_f32 = ttnn.typecast(hi, ttnn.float32)
        rem = ttnn.sub(t, hi_f32)
        ttnn.deallocate(hi_f32)
        th_bf = ttnn.transpose(hi, -2, -1)
        ttnn.deallocate(hi)
        th = ttnn.typecast(th_bf, ttnn.float32)
        ttnn.deallocate(th_bf)
        tr = ttnn.transpose(rem, -2, -1)
        ttnn.deallocate(rem)
        out = ttnn.add(th, tr)
        ttnn.deallocate(th)
        ttnn.deallocate(tr)
        return out

    def _permute_4d(self, t: Any, perm: tuple[int, int, int, int]) -> Any:
        """4D tiled permute with ``~6e-7`` FP32 preservation in ``precision="fp32"``."""
        ttnn = self._ttnn
        if self.precision != "fp32":
            return ttnn.permute(t, perm)
        hi = ttnn.typecast(t, ttnn.bfloat16)
        hi_f32 = ttnn.typecast(hi, ttnn.float32)
        rem = ttnn.sub(t, hi_f32)
        ttnn.deallocate(hi_f32)
        ph_bf = ttnn.permute(hi, perm)
        ttnn.deallocate(hi)
        ph = ttnn.typecast(ph_bf, ttnn.float32)
        ttnn.deallocate(ph_bf)
        pr = ttnn.permute(rem, perm)
        ttnn.deallocate(rem)
        out = ttnn.add(ph, pr)
        ttnn.deallocate(ph)
        ttnn.deallocate(pr)
        return out

    def _fft1d_3d_tt(
        self,
        xr3: Any,
        xi3: Any | None,
        batch: int,
        n: int,
        *,
        inverse: bool,
        n2_keep: int | None = None,
        skip_unpad: bool = False,
    ) -> tuple[Any, Any]:
        """Four-step 1D FFT on pre-shaped 3D ``(batch, n1, n2)`` TILE FLOAT32 tensors.

        Zero-pads ``(n1, n2)`` to multiples of 32 when non-tile-aligned so every
        internal reshape is zero-copy in TILE_LAYOUT (zero RM<->TILE round-trips).
        When ``n2_keep`` is given (e.g. ``rfft2`` half-spectrum), prunes Step 3
        columns to ``n2_keep`` and returns ``(batch, n2_keep, n1)``.
        """
        ttnn = self._ttnn
        plan = self._plan_1d(n, inverse=inverse)
        n1, n2 = plan.n1, plan.n2
        n1_pad, n2_pad = plan.n1_pad, plan.n2_pad
        need_pad = (int(xr3.shape[1]) != n1_pad) or (int(xr3.shape[2]) != n2_pad)
        if need_pad:
            xr_w = ttnn.pad(xr3, [(0, 0), (0, n1_pad - int(xr3.shape[1])), (0, n2_pad - int(xr3.shape[2]))], 0.0)
            xi_w = (
                ttnn.pad(xi3, [(0, 0), (0, n1_pad - int(xi3.shape[1])), (0, n2_pad - int(xi3.shape[2]))], 0.0)
                if xi3 is not None
                else None
            )
        else:
            xr_w, xi_w = xr3, xi3

        # Step 1: (B, N1p, N2p) -> (B, N2p, N1p) -> (B*N2p, N1p) @ F1 -> (B, N2p, N1p)
        ar_t = self._transpose_last2(xr_w)
        if need_pad:
            ttnn.deallocate(xr_w)
        ar = ttnn.reshape(ar_t, (batch * n2_pad, n1_pad))
        if xi_w is not None:
            ai_t = self._transpose_last2(xi_w)
            if need_pad:
                ttnn.deallocate(xi_w)
            ai = ttnn.reshape(ai_t, (batch * n2_pad, n1_pad))
        else:
            ai = None

        s1r_2d, s1i_2d = self._project_dft(ar, ai, plan.f1r, plan.f1i, plan.f1r_oz, plan.f1i_oz)
        ttnn.deallocate(ar)
        if ai is not None:
            ttnn.deallocate(ai)
        s1r = ttnn.reshape(s1r_2d, (batch, n2_pad, n1_pad))
        s1i = ttnn.reshape(s1i_2d, (batch, n2_pad, n1_pad))

        # Step 2: twiddle multiply (B, N2p, N1p) * (1, N2p, N1p) with in-place combine
        tr = ttnn.mul(s1r, plan.twr)
        m2 = ttnn.mul(s1i, plan.twi)
        ttnn.sub_(tr, m2)
        ttnn.deallocate(m2)
        ti = ttnn.mul(s1r, plan.twi)
        ttnn.deallocate(s1r)
        m4 = ttnn.mul(s1i, plan.twr)
        ttnn.deallocate(s1i)
        ttnn.add_(ti, m4)
        ttnn.deallocate(m4)

        # Step 3: (B, N2p, N1p) -> (B, N1p, N2p) -> (B*N1p, N2p) @ F2[:, :n2_out_pad]
        br_t = self._transpose_last2(tr)
        bi_t = self._transpose_last2(ti)
        ttnn.deallocate(tr)
        ttnn.deallocate(ti)
        br = ttnn.reshape(br_t, (batch * n1_pad, n2_pad))
        bi = ttnn.reshape(bi_t, (batch * n1_pad, n2_pad))

        n2_out = n2 if n2_keep is None else min(n2, n2_keep)
        if n2_out < n2:
            f2r, f2i, f2r_oz, f2i_oz, n2_out_pad = self._get_f2_pruned(plan, n2_out)
        else:
            f2r, f2i, f2r_oz, f2i_oz, n2_out_pad = plan.f2r, plan.f2i, plan.f2r_oz, plan.f2i_oz, n2_pad

        s2r_2d, s2i_2d = self._project_dft(br, bi, f2r, f2i, f2r_oz, f2i_oz)
        ttnn.deallocate(br)
        ttnn.deallocate(bi)
        s2r = ttnn.reshape(s2r_2d, (batch, n1_pad, n2_out_pad))
        s2i = ttnn.reshape(s2i_2d, (batch, n1_pad, n2_out_pad))

        # Step 4: (B, N1p, N2_out_p) -> (B, N2_out_p, N1p)
        yr3 = self._transpose_last2(s2r)
        yi3 = self._transpose_last2(s2i)
        ttnn.deallocate(s2r)
        ttnn.deallocate(s2i)

        if not skip_unpad and (n2_out_pad != n2_out or n1_pad != n1):
            yr3_sl = ttnn.slice(yr3, [0, 0, 0], [batch, n2_out, n1])
            yi3_sl = ttnn.slice(yi3, [0, 0, 0], [batch, n2_out, n1])
            ttnn.deallocate(yr3)
            ttnn.deallocate(yi3)
            yr3, yi3 = yr3_sl, yi3_sl

        if inverse:
            inv_n = 1.0 / float(n)
            yr3_s = ttnn.mul(yr3, inv_n)
            yi3_s = ttnn.mul(yi3, inv_n)
            ttnn.deallocate(yr3)
            ttnn.deallocate(yi3)
            return yr3_s, yi3_s
        return yr3, yi3

    def _fft1d_tt(
        self,
        xr: Any,
        xi: Any | None,
        batch: int,
        n: int,
        *,
        inverse: bool,
        n2_keep: int | None = None,
    ) -> tuple[Any, Any]:
        """Run four-step 1D FFT on ``(batch, n)`` TILE FLOAT32 tensors."""
        ttnn = self._ttnn
        plan = self._plan_1d(n, inverse=inverse)
        n1, n2 = plan.n1, plan.n2

        if n2 == 1:
            yr, yi = self._project_dft(xr, xi, plan.f1r, plan.f1i, plan.f1r_oz, plan.f1i_oz)
            if inverse:
                inv_n = 1.0 / float(n)
                yr_s = ttnn.mul(yr, inv_n)
                yi_s = ttnn.mul(yi, inv_n)
                ttnn.deallocate(yr)
                ttnn.deallocate(yi)
                return yr_s, yi_s
            return yr, yi

        tile_aligned = (n1 % 32 == 0) and (n2 % 32 == 0)
        n1_pad, n2_pad = plan.n1_pad, plan.n2_pad
        if tile_aligned:
            xr3 = ttnn.reshape(xr, (batch, n1, n2))
            xi3 = ttnn.reshape(xi, (batch, n1, n2)) if xi is not None else None
        else:
            rm_r = ttnn.to_layout(xr, ttnn.ROW_MAJOR_LAYOUT)
            rm_r3 = ttnn.reshape(rm_r, (batch, n1, n2))
            rm_rp = ttnn.pad(rm_r3, [(0, 0), (0, n1_pad - n1), (0, n2_pad - n2)], 0.0)
            ttnn.deallocate(rm_r)
            xr3 = ttnn.to_layout(rm_rp, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rm_rp)
            if xi is not None:
                rm_i = ttnn.to_layout(xi, ttnn.ROW_MAJOR_LAYOUT)
                rm_i3 = ttnn.reshape(rm_i, (batch, n1, n2))
                rm_ip = ttnn.pad(rm_i3, [(0, 0), (0, n1_pad - n1), (0, n2_pad - n2)], 0.0)
                ttnn.deallocate(rm_i)
                xi3 = ttnn.to_layout(rm_ip, ttnn.TILE_LAYOUT)
                ttnn.deallocate(rm_ip)
            else:
                xi3 = None

        n2_out = n2 if n2_keep is None else min(n2, n2_keep)
        n_out = n2_out * n1
        yr3, yi3 = self._fft1d_3d_tt(
            xr3, xi3, batch, n, inverse=inverse, n2_keep=n2_keep, skip_unpad=not tile_aligned
        )
        if not tile_aligned:
            ttnn.deallocate(xr3)
            if xi3 is not None:
                ttnn.deallocate(xi3)
        if tile_aligned:
            yr = ttnn.reshape(yr3, (batch, n_out))
            yi = ttnn.reshape(yi3, (batch, n_out))
        else:
            rm_yr = ttnn.to_layout(yr3, ttnn.ROW_MAJOR_LAYOUT)
            rm_yi = ttnn.to_layout(yi3, ttnn.ROW_MAJOR_LAYOUT)
            if int(rm_yr.shape[1]) != n2_out or int(rm_yr.shape[2]) != n1:
                rm_yr_sl = ttnn.slice(rm_yr, [0, 0, 0], [batch, n2_out, n1])
                rm_yi_sl = ttnn.slice(rm_yi, [0, 0, 0], [batch, n2_out, n1])
                ttnn.deallocate(rm_yr)
                ttnn.deallocate(rm_yi)
                rm_yr, rm_yi = rm_yr_sl, rm_yi_sl
            yr = ttnn.to_layout(ttnn.reshape(rm_yr, (batch, n_out)), ttnn.TILE_LAYOUT)
            yi = ttnn.to_layout(ttnn.reshape(rm_yi, (batch, n_out)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(rm_yr)
            ttnn.deallocate(rm_yi)
        ttnn.deallocate(yr3)
        ttnn.deallocate(yi3)
        return yr, yi

    def _is_4d_tile_aligned(self, h: int, w: int) -> bool:
        h1, h2 = factor_length(h)
        w1, w2 = factor_length(w)
        return (h2 > 1 and w2 > 1 and h1 % 32 == 0 and h2 % 32 == 0 and w1 % 32 == 0 and w2 % 32 == 0)

    def fft2_device(self, xr: Any, xi: Any | None, h: int, w: int, *, inverse: bool = False) -> tuple[Any, Any]:
        """2D FFT on device-resident ``(H, W)`` TILE FLOAT32 tensors."""
        ttnn = self._ttnn
        if self._is_4d_tile_aligned(h, w):
            h1, h2 = factor_length(h)
            w1, w2 = factor_length(w)
            xr3 = ttnn.reshape(xr, (h, w1, w2))
            xi3 = ttnn.reshape(xi, (h, w1, w2)) if xi is not None else None
            r0_3, i0_3 = self._fft1d_3d_tt(xr3, xi3, h, w, inverse=inverse)
            ttnn.deallocate(xr3)
            if xi3 is not None:
                ttnn.deallocate(xi3)
            r0_p = self._permute_4d(ttnn.reshape(r0_3, (h1, h2, w2, w1)), (2, 3, 0, 1))
            i0_p = self._permute_4d(ttnn.reshape(i0_3, (h1, h2, w2, w1)), (2, 3, 0, 1))
            ttnn.deallocate(r0_3)
            ttnn.deallocate(i0_3)
            r1_3, i1_3 = self._fft1d_3d_tt(
                ttnn.reshape(r0_p, (w, h1, h2)),
                ttnn.reshape(i0_p, (w, h1, h2)),
                w,
                h,
                inverse=inverse,
            )
            ttnn.deallocate(r0_p)
            ttnn.deallocate(i0_p)
            yr4 = self._permute_4d(ttnn.reshape(r1_3, (w2, w1, h2, h1)), (2, 3, 0, 1))
            yi4 = self._permute_4d(ttnn.reshape(i1_3, (w2, w1, h2, h1)), (2, 3, 0, 1))
            ttnn.deallocate(r1_3)
            ttnn.deallocate(i1_3)
            yr = ttnn.reshape(yr4, (h, w))
            yi = ttnn.reshape(yi4, (h, w))
            ttnn.deallocate(yr4)
            ttnn.deallocate(yi4)
            return yr, yi

        r0, i0 = self._fft1d_tt(xr, xi, h, w, inverse=inverse)
        r0t = self._transpose_last2(r0, tile_aligned=True)
        i0t = self._transpose_last2(i0, tile_aligned=True)
        ttnn.deallocate(r0)
        ttnn.deallocate(i0)
        r1t, i1t = self._fft1d_tt(r0t, i0t, w, h, inverse=inverse)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)
        yr = self._transpose_last2(r1t, tile_aligned=True)
        yi = self._transpose_last2(i1t, tile_aligned=True)
        ttnn.deallocate(r1t)
        ttnn.deallocate(i1t)
        return yr, yi

    def rfft2_device(self, xr: Any, h: int, w: int, *, keep_padded: bool = False) -> tuple[Any, Any]:
        """Real-to-complex 2D FFT on device-resident ``(H, W)`` tensor."""
        ttnn = self._ttnn
        w_half = w // 2 + 1
        if self._is_4d_tile_aligned(h, w):
            h1, h2 = factor_length(h)
            w1, w2 = factor_length(w)
            w2_keep = min(w2, (w_half + w1 - 1) // w1)
            w_keep = w2_keep * w1

            xr3 = ttnn.reshape(xr, (h, w1, w2))
            r0_sl, i0_sl = self._fft1d_3d_tt(xr3, None, h, w, inverse=False, n2_keep=w2_keep)
            ttnn.deallocate(xr3)

            r0_s = self._permute_4d(ttnn.reshape(r0_sl, (h1, h2, w2_keep, w1)), (2, 3, 0, 1))
            i0_s = self._permute_4d(ttnn.reshape(i0_sl, (h1, h2, w2_keep, w1)), (2, 3, 0, 1))
            ttnn.deallocate(r0_sl)
            ttnn.deallocate(i0_sl)

            r1_3, i1_3 = self._fft1d_3d_tt(
                ttnn.reshape(r0_s, (w_keep, h1, h2)),
                ttnn.reshape(i0_s, (w_keep, h1, h2)),
                w_keep,
                h,
                inverse=False,
            )
            ttnn.deallocate(r0_s)
            ttnn.deallocate(i0_s)

            yr4 = self._permute_4d(ttnn.reshape(r1_3, (w2_keep, w1, h2, h1)), (2, 3, 0, 1))
            yi4 = self._permute_4d(ttnn.reshape(i1_3, (w2_keep, w1, h2, h1)), (2, 3, 0, 1))
            ttnn.deallocate(r1_3)
            ttnn.deallocate(i1_3)
            yr_full = ttnn.reshape(yr4, (h, w_keep))
            yi_full = ttnn.reshape(yi4, (h, w_keep))
            ttnn.deallocate(yr4)
            ttnn.deallocate(yi4)
            if not keep_padded and w_keep != w_half:
                yr = ttnn.slice(yr_full, [0, 0], [h, w_half])
                yi = ttnn.slice(yi_full, [0, 0], [h, w_half])
                ttnn.deallocate(yr_full)
                ttnn.deallocate(yi_full)
                return yr, yi
            return yr_full, yi_full

        w1, w2 = factor_length(w)
        w2_keep = min(w2, (w_half + w1 - 1) // w1) if w2 > 1 else None
        w_out = (w2_keep * w1) if w2_keep is not None else w
        w_pad = min(w_out, ((w_half + 31) // 32) * 32)
        r0, i0 = self._fft1d_tt(xr, None, h, w, inverse=False, n2_keep=w2_keep)
        r0_h = ttnn.slice(r0, [0, 0], [h, w_pad]) if w_pad < w_out else r0
        i0_h = ttnn.slice(i0, [0, 0], [h, w_pad]) if w_pad < w_out else i0
        if w_pad < w_out:
            ttnn.deallocate(r0)
            ttnn.deallocate(i0)
        r0t = self._transpose_last2(r0_h, tile_aligned=True)
        i0t = self._transpose_last2(i0_h, tile_aligned=True)
        ttnn.deallocate(r0_h)
        ttnn.deallocate(i0_h)
        r1t, i1t = self._fft1d_tt(r0t, i0t, w_pad, h, inverse=False)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)
        yr = self._transpose_last2(r1t, tile_aligned=True)
        yi = self._transpose_last2(i1t, tile_aligned=True)
        ttnn.deallocate(r1t)
        ttnn.deallocate(i1t)
        if not keep_padded and w_pad != w_half:
            yr_s = ttnn.slice(yr, [0, 0], [h, w_half])
            yi_s = ttnn.slice(yi, [0, 0], [h, w_half])
            ttnn.deallocate(yr)
            ttnn.deallocate(yi)
            return yr_s, yi_s
        return yr, yi

    def rfft2_device_4d(self, xr3: Any, h: int, w: int) -> tuple[Any, Any]:
        """4D-native ``rfft2`` on pre-shaped ``(H, W1, W2)`` TILE tensor.

        Requires ``self._is_4d_tile_aligned(h, w)``. Returns ``(sr, si)`` in
        transposed 4D spectrum layout ``(w2_keep, w1, h2, h1)``, avoiding both
        non-tile-aligned input/output reshapes and the final 4D permute so
        elementwise spectral operations (phase shift, dose weighting, frame
        accumulation) can run directly before a single final permute/IRFFT.
        """
        ttnn = self._ttnn
        h1, h2 = factor_length(h)
        w1, w2 = factor_length(w)
        w_half = w // 2 + 1
        w2_keep = min(w2, (w_half + w1 - 1) // w1)
        w_keep = w2_keep * w1

        r0_sl, i0_sl = self._fft1d_3d_tt(xr3, None, h, w, inverse=False, n2_keep=w2_keep)

        r0_s = self._permute_4d(ttnn.reshape(r0_sl, (h1, h2, w2_keep, w1)), (2, 3, 0, 1))
        i0_s = self._permute_4d(ttnn.reshape(i0_sl, (h1, h2, w2_keep, w1)), (2, 3, 0, 1))
        ttnn.deallocate(r0_sl)
        ttnn.deallocate(i0_sl)

        r1_3, i1_3 = self._fft1d_3d_tt(
            ttnn.reshape(r0_s, (w_keep, h1, h2)),
            ttnn.reshape(i0_s, (w_keep, h1, h2)),
            w_keep,
            h,
            inverse=False,
        )
        ttnn.deallocate(r0_s)
        ttnn.deallocate(i0_s)
        return (
            ttnn.reshape(r1_3, (w2_keep, w1, h2, h1)),
            ttnn.reshape(i1_3, (w2_keep, w1, h2, h1)),
        )

    def irfft2_device_4d(self, sr4_t: Any, si4_t: Any, h: int, w: int) -> Any:
        """Inverse 2D RFFT from transposed 4D spectrum ``(w2_keep, w1, h2, h1)``."""
        ttnn = self._ttnn
        h1, h2 = factor_length(h)
        w1, w2 = factor_length(w)
        w_half = w // 2 + 1
        w2_keep = min(w2, (w_half + w1 - 1) // w1)
        w_keep = w2_keep * w1
        sr4 = self._permute_4d(sr4_t, (2, 3, 0, 1))
        si4 = self._permute_4d(si4_t, (2, 3, 0, 1))
        sr = ttnn.reshape(sr4, (h, w_keep))
        si = ttnn.reshape(si4, (h, w_keep))
        ttnn.deallocate(sr4)
        ttnn.deallocate(si4)
        out = self.irfft2_device(sr, si, h, w)
        ttnn.deallocate(sr)
        ttnn.deallocate(si)
        return out

    def rfft2_device_batched(self, xr: Any, b: int, h: int, w: int, *, keep_padded: bool = False) -> tuple[Any, Any]:
        """Batched real-to-complex 2D FFT on device-resident ``(B, H, W)`` tensor."""
        ttnn = self._ttnn
        w_half = w // 2 + 1
        w_pad = min(w, ((w_half + 31) // 32) * 32)
        xr_2d = ttnn.reshape(xr, (b * h, w))
        r0_2d, i0_2d = self._fft1d_tt(xr_2d, None, b * h, w, inverse=False)
        r0_h = ttnn.slice(r0_2d, [0, 0], [b * h, w_pad]) if w_pad < w else r0_2d
        i0_h = ttnn.slice(i0_2d, [0, 0], [b * h, w_pad]) if w_pad < w else i0_2d
        if w_pad < w:
            ttnn.deallocate(r0_2d)
            ttnn.deallocate(i0_2d)
        r0_3d = ttnn.reshape(r0_h, (b, h, w_pad))
        i0_3d = ttnn.reshape(i0_h, (b, h, w_pad))
        r0t = ttnn.reshape(self._transpose_last2(r0_3d, tile_aligned=True), (b * w_pad, h))
        i0t = ttnn.reshape(self._transpose_last2(i0_3d, tile_aligned=True), (b * w_pad, h))
        ttnn.deallocate(r0_3d)
        ttnn.deallocate(i0_3d)
        r1t, i1t = self._fft1d_tt(r0t, i0t, b * w_pad, h, inverse=False)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)
        yr = self._transpose_last2(ttnn.reshape(r1t, (b, w_pad, h)), tile_aligned=True)
        yi = self._transpose_last2(ttnn.reshape(i1t, (b, w_pad, h)), tile_aligned=True)
        ttnn.deallocate(r1t)
        ttnn.deallocate(i1t)
        if not keep_padded and w_pad != w_half:
            yr_s = ttnn.slice(yr, [0, 0, 0], [b, h, w_half])
            yi_s = ttnn.slice(yi, [0, 0, 0], [b, h, w_half])
            ttnn.deallocate(yr)
            ttnn.deallocate(yi)
            return yr_s, yi_s
        return yr, yi

    def fft2_device_batched(
        self,
        xr: Any,
        xi: Any | None,
        b: int,
        h: int,
        w: int,
        *,
        inverse: bool = False,
    ) -> tuple[Any, Any]:
        """Batched 2D complex FFT on device-resident ``(B, H, W)`` tensors."""
        ttnn = self._ttnn
        xr_2d = ttnn.reshape(xr, (b * h, w))
        xi_2d = ttnn.reshape(xi, (b * h, w)) if xi is not None else None
        r0_2d, i0_2d = self._fft1d_tt(xr_2d, xi_2d, b * h, w, inverse=inverse)
        r0t = ttnn.reshape(self._transpose_last2(ttnn.reshape(r0_2d, (b, h, w)), tile_aligned=True), (b * w, h))
        i0t = ttnn.reshape(self._transpose_last2(ttnn.reshape(i0_2d, (b, h, w)), tile_aligned=True), (b * w, h))
        ttnn.deallocate(r0_2d)
        ttnn.deallocate(i0_2d)
        r1t, i1t = self._fft1d_tt(r0t, i0t, b * w, h, inverse=inverse)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)
        yr = self._transpose_last2(ttnn.reshape(r1t, (b, w, h)), tile_aligned=True)
        yi = self._transpose_last2(ttnn.reshape(i1t, (b, w, h)), tile_aligned=True)
        ttnn.deallocate(r1t)
        ttnn.deallocate(i1t)
        return yr, yi

    def irfft2_device(self, sr: Any, si: Any, h: int, w: int) -> Any:
        """Hermitian-to-real 2D IFFT on device-resident half-spectrum ``(H, W_pad)``."""
        ttnn = self._ttnn
        w_pad = int(sr.shape[-1])
        hw_tt = self._get_hermitian_weights(w, w_pad)
        wr = ttnn.mul(sr, hw_tt)
        wi = ttnn.mul(si, hw_tt)

        # 1D IFFT along H on half-width W_pad
        wrt = self._transpose_last2(wr, tile_aligned=True)
        wit = self._transpose_last2(wi, tile_aligned=True)
        ttnn.deallocate(wr)
        ttnn.deallocate(wi)
        r0t, i0t = self._fft1d_tt(wrt, wit, w_pad, h, inverse=True)
        ttnn.deallocate(wrt)
        ttnn.deallocate(wit)
        r0 = self._transpose_last2(r0t, tile_aligned=True)
        i0 = self._transpose_last2(i0t, tile_aligned=True)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)

        # Zero-pad W_pad -> W and run 1D IFFT along W; real part is exact irfft2
        if w_pad < w:
            r0p = ttnn.pad(r0, [(0, 0), (0, w - w_pad)], 0.0)
            i0p = ttnn.pad(i0, [(0, 0), (0, w - w_pad)], 0.0)
            ttnn.deallocate(r0)
            ttnn.deallocate(i0)
        else:
            r0p, i0p = r0, i0
        yr, yi = self._fft1d_tt(r0p, i0p, h, w, inverse=True)
        ttnn.deallocate(r0p)
        ttnn.deallocate(i0p)
        ttnn.deallocate(yi)
        return yr

    def irfft2_device_batched(
        self,
        sr: Any,
        si: Any,
        b: int,
        h: int,
        w: int,
        *,
        corner_rows: int | None = None,
    ) -> Any:
        """Batched Hermitian-to-real 2D IFFT on device-resident ``(B, H, W_pad)``.

        When ``corner_rows`` is set (with ``2 * corner_rows < h``), slices the
        top and bottom ``corner_rows`` rows *before* the independent W-axis
        1D IFFT, reducing Pass-2 compute/memory by ``h / (2 * corner_rows)``
        with bit-exact results for cross-correlation peak search.
        """
        ttnn = self._ttnn
        w_pad = int(sr.shape[-1])
        hw_tt = self._get_hermitian_weights(w, w_pad)
        wr = ttnn.mul(sr, hw_tt)
        wi = ttnn.mul(si, hw_tt)

        # 1D IFFT along H on half-width W_pad
        wrt = ttnn.reshape(self._transpose_last2(wr, tile_aligned=True), (b * w_pad, h))
        wit = ttnn.reshape(self._transpose_last2(wi, tile_aligned=True), (b * w_pad, h))
        ttnn.deallocate(wr)
        ttnn.deallocate(wi)
        r0t, i0t = self._fft1d_tt(wrt, wit, b * w_pad, h, inverse=True)
        ttnn.deallocate(wrt)
        ttnn.deallocate(wit)
        r0 = self._transpose_last2(ttnn.reshape(r0t, (b, w_pad, h)), tile_aligned=True)
        i0 = self._transpose_last2(ttnn.reshape(i0t, (b, w_pad, h)), tile_aligned=True)
        ttnn.deallocate(r0t)
        ttnn.deallocate(i0t)

        h_out = h
        if corner_rows is not None and 0 < 2 * corner_rows < h:
            rt = ttnn.slice(r0, [0, 0, 0], [b, corner_rows, w_pad])
            rb = ttnn.slice(r0, [0, h - corner_rows, 0], [b, h, w_pad])
            ttnn.deallocate(r0)
            r0 = ttnn.concat([rt, rb], dim=1)
            ttnn.deallocate(rt)
            ttnn.deallocate(rb)
            it = ttnn.slice(i0, [0, 0, 0], [b, corner_rows, w_pad])
            ib = ttnn.slice(i0, [0, h - corner_rows, 0], [b, h, w_pad])
            ttnn.deallocate(i0)
            i0 = ttnn.concat([it, ib], dim=1)
            ttnn.deallocate(it)
            ttnn.deallocate(ib)
            h_out = 2 * corner_rows

        # Zero-pad W_pad -> W and run 1D IFFT along W
        if w_pad < w:
            r0p = ttnn.pad(r0, [(0, 0), (0, 0), (0, w - w_pad)], 0.0)
            i0p = ttnn.pad(i0, [(0, 0), (0, 0), (0, w - w_pad)], 0.0)
            ttnn.deallocate(r0)
            ttnn.deallocate(i0)
        else:
            r0p, i0p = r0, i0
        yr_2d, yi_2d = self._fft1d_tt(
            ttnn.reshape(r0p, (b * h_out, w)),
            ttnn.reshape(i0p, (b * h_out, w)),
            b * h_out,
            w,
            inverse=True,
        )
        ttnn.deallocate(r0p)
        ttnn.deallocate(i0p)
        ttnn.deallocate(yi_2d)
        return ttnn.reshape(yr_2d, (b, h_out, w))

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
            self._ttnn.deallocate(xr)
            out = (self._from_tt(yr) + 1j * self._from_tt(yi)).astype(np.complex64, copy=False)
            self._ttnn.deallocate(yr)
            self._ttnn.deallocate(yi)
            return out
        if arr.ndim == 3:
            b, h, w = arr.shape
            if b > 1 and h % 32 == 0 and w % 32 == 0 and h * w <= 1024 * 1024:
                max_chunk = max(1, (16 * 1024 * 1024) // (h * w))
                chunks = []
                for i0 in range(0, b, max_chunk):
                    sub = arr[i0 : i0 + max_chunk]
                    cb = sub.shape[0]
                    xr = self._to_tt(sub, tile=True)
                    yr, yi = self.rfft2_device_batched(xr, cb, h, w)
                    self._ttnn.deallocate(xr)
                    chunks.append((self._from_tt(yr) + 1j * self._from_tt(yi)).astype(np.complex64, copy=False))
                    self._ttnn.deallocate(yr)
                    self._ttnn.deallocate(yi)
                return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            return np.stack([self.rfft2(arr[i]) for i in range(b)], axis=0)
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    def irfft2(self, spec: np.ndarray, s: tuple[int, int] | None = None) -> np.ndarray:
        """Inverse 2D Hermitian-to-real FFT of shape ``(H, W//2+1)`` or ``(B, H, W//2+1)`` -> ``float32``."""
        arr = np.asarray(spec, dtype=np.complex64)
        if self.device is None:
            return np.fft.irfft2(arr, s=s).astype(np.float32, copy=False)
        if arr.ndim == 2:
            h = s[0] if s is not None else arr.shape[0]
            w = s[1] if s is not None else (arr.shape[1] - 1) * 2
            if h % 32 == 0 and w % 32 == 0:
                w_half = arr.shape[1]
                w_pad = min(w, ((w_half + 31) // 32) * 32)
                sr_np = np.zeros((h, w_pad), dtype=np.float32)
                si_np = np.zeros((h, w_pad), dtype=np.float32)
                sr_np[:, :w_half] = arr.real
                si_np[:, :w_half] = arr.imag
                sr = self._to_tt(sr_np, tile=True)
                si = self._to_tt(si_np, tile=True)
                yr = self.irfft2_device(sr, si, h, w)
                self._ttnn.deallocate(sr)
                self._ttnn.deallocate(si)
                out = self._from_tt(yr).astype(np.float32, copy=False)
                self._ttnn.deallocate(yr)
                return out
            full = _expand_hermitian_2d(arr, h, w)
            xr = self._to_tt(full.real, tile=True)
            xi = self._to_tt(full.imag, tile=True)
            yr, yi = self.fft2_device(xr, xi, h, w, inverse=True)
            self._ttnn.deallocate(xr)
            self._ttnn.deallocate(xi)
            self._ttnn.deallocate(yi)
            out = self._from_tt(yr).astype(np.float32, copy=False)
            self._ttnn.deallocate(yr)
            return out
        if arr.ndim == 3:
            b = arr.shape[0]
            h = s[0] if s is not None else arr.shape[1]
            w = s[1] if s is not None else (arr.shape[2] - 1) * 2
            if b > 1 and h % 32 == 0 and w % 32 == 0 and h * w <= 1024 * 1024:
                max_chunk = max(1, (16 * 1024 * 1024) // (h * w))
                w_half = arr.shape[2]
                w_pad = min(w, ((w_half + 31) // 32) * 32)
                chunks = []
                for i0 in range(0, b, max_chunk):
                    sub = arr[i0 : i0 + max_chunk]
                    cb = sub.shape[0]
                    sr_np = np.zeros((cb, h, w_pad), dtype=np.float32)
                    si_np = np.zeros((cb, h, w_pad), dtype=np.float32)
                    sr_np[:, :, :w_half] = sub.real
                    si_np[:, :, :w_half] = sub.imag
                    sr = self._to_tt(sr_np, tile=True)
                    si = self._to_tt(si_np, tile=True)
                    yr = self.irfft2_device_batched(sr, si, cb, h, w)
                    self._ttnn.deallocate(sr)
                    self._ttnn.deallocate(si)
                    chunks.append(self._from_tt(yr).astype(np.float32, copy=False))
                    self._ttnn.deallocate(yr)
                return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
            return np.stack([self.irfft2(arr[i], s=s) for i in range(b)], axis=0)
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
        self._ttnn.deallocate(xr)
        if xi is not None:
            self._ttnn.deallocate(xi)
        out = (self._from_tt(yr) + 1j * self._from_tt(yi)).astype(np.complex64, copy=False)
        self._ttnn.deallocate(yr)
        self._ttnn.deallocate(yi)
        return out


def _expand_hermitian_2d(half: np.ndarray, h: int, w: int) -> np.ndarray:
    """Expand a half-spectrum ``(..., H, W//2+1)`` into a full ``(..., H, W)`` Hermitian spectrum."""
    w_half = w // 2 + 1
    if half.ndim == 2:
        if half.shape != (h, w_half):
            raise ValueError(f"Expected half-spectrum shape {(h, w_half)}, got {half.shape}")
        full = np.empty((h, w), dtype=np.complex64)
        full[:, :w_half] = half
        neg_cols = w - w_half
        if neg_cols > 0:
            y_neg = (-np.arange(h)) % h
            src = half[y_neg, 1 : 1 + neg_cols]
            full[:, w_half:] = np.conj(src[:, ::-1])
        return full
    if half.ndim == 3:
        b = half.shape[0]
        if half.shape[1:] != (h, w_half):
            raise ValueError(f"Expected half-spectrum shape {(b, h, w_half)}, got {half.shape}")
        full = np.empty((b, h, w), dtype=np.complex64)
        full[:, :, :w_half] = half
        neg_cols = w - w_half
        if neg_cols > 0:
            y_neg = (-np.arange(h)) % h
            src = half[:, y_neg, 1 : 1 + neg_cols]
            full[:, :, w_half:] = np.conj(src[:, :, ::-1])
        return full
    raise ValueError(f"Expected 2D or 3D half-spectrum, got shape {half.shape}")


def phase_correlation_shift(
    ref: np.ndarray,
    mov: np.ndarray,
    *,
    fft: FFT2DFP32 | None = None,
    bfactor: float = 0.0,
    search_window: int = 128,
) -> tuple[float, float]:
    """Estimate sub-pixel shift ``(dx, dy)`` moving ``mov`` onto ``ref``."""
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
    """Find sub-pixel peak offset ``(dx, dy)`` in an unshifted correlation surface."""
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
