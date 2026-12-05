"""Host and Blackhole device tests for the FP32 four-step 2D FFT primitive."""

from __future__ import annotations

import numpy as np
import pytest

from tt_microscopy.primitives.fft2d_fp32 import (
    FFT2DFP32,
    _expand_hermitian_2d,
    factor_length,
    four_step_fft1d_numpy,
    next_fast_fft_size,
    phase_correlation_shift,
)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (512, (32, 16)),
        (1024, (32, 32)),
        (2048, (64, 32)),
        (4096, (64, 64)),
        (5760, (90, 64)),
    ],
)
def test_factor_length_known_detectors(n: int, expected: tuple[int, int]) -> None:
    n1, n2 = factor_length(n)
    assert n1 * n2 == n
    assert (n1, n2) == expected


@pytest.mark.parametrize("n", [64, 512, 1024, 2048, 4092, 3838, 3710])
def test_four_step_fft1d_matches_numpy(n: int) -> None:
    rng = np.random.default_rng(n)
    x = rng.standard_normal((4, n)).astype(np.float32)

    # Real-input forward
    yr, yi = four_step_fft1d_numpy(x, None, inverse=False)
    got = yr + 1j * yi
    ref = np.fft.fft(x, axis=-1)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel < 1e-5, f"n={n} forward rel L2={rel:.3e}"

    # Complex-input inverse roundtrip
    rr, ri = four_step_fft1d_numpy(yr, yi, inverse=True)
    rec = rr + 1j * ri
    rel_inv = np.linalg.norm(rec - x) / np.linalg.norm(x)
    assert rel_inv < 1e-5, f"n={n} inverse rel L2={rel_inv:.3e}"


def test_expand_hermitian_2d_exact() -> None:
    rng = np.random.default_rng(7)
    for shape in [(64, 64), (96, 128), (65, 90)]:
        img = rng.standard_normal(shape).astype(np.float32)
        half = np.fft.rfft2(img).astype(np.complex64)
        full = _expand_hermitian_2d(half, shape[0], shape[1])
        ref = np.fft.fft2(img).astype(np.complex64)
        rel = np.linalg.norm(full - ref) / np.linalg.norm(ref)
        assert rel < 1e-6


def test_cpu_fft2d_fp32_roundtrip_and_shift() -> None:
    rng = np.random.default_rng(42)
    h, w = 256, 256
    base = rng.standard_normal((h, w)).astype(np.float32)
    # Band-limit slightly like a real micrograph so sub-pixel interpolation is crisp
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    spec = np.fft.rfft2(base) * np.exp(-20.0 * (fx * fx + fy * fy))
    ref_img = np.fft.irfft2(spec, s=(h, w)).astype(np.float32)

    true_dx, true_dy = 3.35, -2.72
    phase = np.exp(-2j * np.pi * (true_dx * fx + true_dy * fy))
    mov_img = np.fft.irfft2(spec * phase, s=(h, w)).astype(np.float32)

    fft = FFT2DFP32(device=None)
    rec = fft.irfft2(fft.rfft2(ref_img), s=(h, w))
    assert np.linalg.norm(rec - ref_img) / np.linalg.norm(ref_img) < 1e-6

    # Shift needed to move mov_img back onto ref_img is (-true_dx, -true_dy)
    dx, dy = phase_correlation_shift(ref_img, mov_img, fft=fft, bfactor=50.0)
    assert abs(dx - (-true_dx)) < 0.03, f"dx={dx}, expected {-true_dx}"
    assert abs(dy - (-true_dy)) < 0.03, f"dy={dy}, expected {-true_dy}"


def test_next_fast_fft_size() -> None:
    assert next_fast_fft_size(3838, align=64) == 3840
    assert next_fast_fft_size(3710, align=64) == 3712
    assert next_fast_fft_size(4096, align=64) == 4096


@pytest.mark.parametrize("size", [512, 1024])
def test_device_fft2d_fp32_parity(chip, size: int) -> None:
    ttnn = pytest.importorskip("ttnn")
    from tt_microscopy.primitives.device import open_device

    try:
        dev = open_device(chip)
    except Exception as exc:
        pytest.skip(f"no Tenstorrent device: {exc}")

    try:
        rng = np.random.default_rng(size)
        img = rng.standard_normal((size, size)).astype(np.float32)
        fft = FFT2DFP32(device=dev)

        spec = fft.rfft2(img)
        ref_spec = np.fft.rfft2(img)
        rel_fwd = np.linalg.norm(spec - ref_spec) / np.linalg.norm(ref_spec)
        assert rel_fwd < 1e-4, f"size={size} rfft2 rel L2={rel_fwd:.3e}"

        rec = fft.irfft2(spec, s=(size, size))
        rel_inv = np.linalg.norm(rec - img) / np.linalg.norm(img)
        assert rel_inv < 1e-4, f"size={size} irfft2 rel L2={rel_inv:.3e}"

        # Sub-pixel phase correlation check
        fy = np.fft.fftfreq(size)[:, None]
        fx = np.fft.rfftfreq(size)[None, :]
        clean_spec = np.fft.rfft2(img) * np.exp(-30.0 * (fx * fx + fy * fy))
        a = np.fft.irfft2(clean_spec, s=(size, size)).astype(np.float32)
        b = np.fft.irfft2(clean_spec * np.exp(-2j * np.pi * (2.4 * fx - 1.6 * fy)), s=(size, size)).astype(np.float32)
        dx, dy = phase_correlation_shift(a, b, fft=fft, bfactor=50.0)
        assert abs(dx + 2.4) < 0.05
        assert abs(dy - 1.6) < 0.05
    finally:
        ttnn.close_device(dev)
