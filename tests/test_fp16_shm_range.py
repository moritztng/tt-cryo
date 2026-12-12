"""The float16 image transport must never hand the device an inf: a batch past float16's range is scaled."""
import numpy as np
import pytest

from tt_cryo.refine import fast_ops
from tt_cryo.refine.relion import _FP16_SAFE, _fp16_scale

if fast_ops._load_lib() is None:
    pytest.skip("fast_ops C library unavailable", allow_module_level=True)


def _gather(xr, xi, w, keep, corr_scale=1.0, xscale=1.0):
    n, p = xr.shape[0], (xr.shape[1] if keep is None else keep.shape[0])
    o_r, o_i = np.empty(n * p, np.float16), np.empty(n * p, np.float16)
    o_w = np.empty(n * p, np.float32)
    amax = fast_ops.gather_img3_fp16_fast(xr, xi, w, keep, o_r, o_i, o_w, corr_scale, xscale)
    return amax, o_r.reshape(n, p), o_i.reshape(n, p), o_w.reshape(n, p)


@pytest.mark.parametrize("use_keep", [False, True])
def test_in_range_is_unchanged_and_reports_max(use_keep):
    rng = np.random.default_rng(0)
    xr = rng.normal(0, 100, (5, 77)).astype(np.float32)
    xi = rng.normal(0, 100, (5, 77)).astype(np.float32)
    w = rng.random((5, 77)).astype(np.float32)
    keep = np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 40, 76], np.int32) if use_keep else None
    amax, o_r, o_i, o_w = _gather(xr, xi, w, keep, 0.5)
    sr, si, sw = (a if keep is None else a[:, keep] for a in (xr, xi, w))
    assert amax == max(np.abs(sr).max(), np.abs(si).max())
    np.testing.assert_array_equal(o_r, sr.astype(np.float16))
    np.testing.assert_array_equal(o_i, si.astype(np.float16))
    np.testing.assert_array_equal(o_w, sw * np.float32(0.5))


@pytest.mark.parametrize("use_keep", [False, True])
def test_overflow_is_detected_and_scaled_copy_is_finite_and_exact_to_undo(use_keep):
    rng = np.random.default_rng(1)
    xr = rng.normal(0, 3e4, (4, 50)).astype(np.float32)
    xi = rng.normal(0, 3e4, (4, 50)).astype(np.float32)
    xr[2, 7] = 2.5e6                       # one Fourier component far past float16's 65504
    w = rng.random((4, 50)).astype(np.float32)
    keep = np.arange(0, 50, 2, dtype=np.int32) if use_keep else None
    amax, o_r, _, _ = _gather(xr, xi, w, keep)
    assert amax > _FP16_SAFE and not np.isfinite(o_r).all()
    s = _fp16_scale(amax)
    assert s == 2.0 ** int(np.log2(s)) and amax / s <= 32768.0
    amax2, o_r, o_i, _ = _gather(xr, xi, w, keep, 1.0, 1.0 / s)
    assert amax2 <= 32768.0 and np.isfinite(o_r).all() and np.isfinite(o_i).all()
    sr, si = (a if keep is None else a[:, keep] for a in (xr, xi))
    # Undoing the power-of-two scale gives the same values a wide-range float16 would hold (relative error <= 2^-11).
    back = o_r.astype(np.float32) * np.float32(s)
    big = np.abs(sr) > 1.0
    assert np.all(np.abs(back[big] - sr[big]) <= np.abs(sr[big]) * 2.0 ** -11)
    assert np.allclose(o_i.astype(np.float32) * np.float32(s), si, rtol=2.0 ** -10, atol=s * 2.0 ** -14)


def test_scale_is_one_in_range():
    assert _fp16_scale(1000.0) == 1.0 and _fp16_scale(32768.0) == 1.0 and _fp16_scale(32769.0) == 2.0
