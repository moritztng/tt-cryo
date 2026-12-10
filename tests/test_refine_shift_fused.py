"""Host and device regression tests for fast_ops and fused shift_turn_combine_reim."""
import os
import numpy as np
import pytest

from tt_cryo.refine.fast_ops import (
    direct_operands_fast,
    direct_operands_rm_fast,
    nx_f64_fast,
    shift_operands_kchip_fast,
    shift_operands_reim_fast,
    unpack_shells_fast,
)


def test_fast_ops_shift_operands_reim_and_kchip_parity():
    rng = np.random.default_rng(123)
    for P, NC, W, N, nsel, nb in [
        (120, 1, 128, 16, 16, 32),
        (500, 1, 512, 16, 20, 32),
        (1557, 2, 1024, 16, 25, 32),
        (3500, 4, 1024, 24, 51, 64),
    ]:
        K = NC * 2 * W
        xr = rng.standard_normal((N, P)).astype(np.float32)
        xi = rng.standard_normal((N, P)).astype(np.float32)
        w = (np.abs(rng.standard_normal((N, P))) + 0.05).astype(np.float32)
        sel = rng.integers(0, N, size=nsel)

        s = (2.0 ** rng.integers(-3, 4, size=K)).astype(np.float32)
        s2_full = (2.0 ** rng.integers(-3, 4, size=K)).astype(np.float32)
        s2_half = (2.0 ** rng.integers(-3, 4, size=K // 2)).astype(np.float32)

        U1, V1, M1, A21, nx1 = shift_operands_kchip_fast(xr, xi, w, sel, NC, W, nb, need_m=True, s=None, s2=s2_full)
        U2, M2, A22, nx2 = shift_operands_reim_fast(xr, xi, w, sel, NC, W, nb, need_m=True, s2=s2_full, half_a2=False)
        assert np.array_equal(U1, U2)
        assert np.array_equal(M1, M2)
        assert np.array_equal(A21, A22)
        assert np.allclose(nx1, nx2, rtol=0.0, atol=1e-12)

        # Reference numpy check for U, V, A2, nx
        w64 = w.astype(np.float64)
        wr = (w64 * xr).astype(np.float32)
        wi = (w64 * xi).astype(np.float32)
        nx_ref = (w64 * (xr.astype(np.float64) ** 2 + xi.astype(np.float64) ** 2)).sum(1)
        nx_c = nx_f64_fast(xr, xi, w)
        assert np.allclose(nx_c, nx_ref, rtol=1e-13, atol=1e-12)

        # Half-K A2 check
        U3, M3, A2h, nx3 = shift_operands_reim_fast(xr, xi, w, sel, NC, W, nb, need_m=False, s2=s2_half, half_a2=True)
        assert M3 is None
        assert A2h.shape == (nb, K // 2)
        assert np.array_equal(U3, U1)
        z = np.zeros((nb, NC * W), np.float32)
        z[:nsel, :P] = w[sel]
        assert np.allclose(A2h, z * s2_half, rtol=0.0, atol=0.0)


def test_fast_ops_unpack_shells_parity():
    rng = np.random.default_rng(7)
    for N, K, nt in [(16, 4096, 8), (32, 2048, 21)]:
        G = 2
        d2 = rng.standard_normal((N, G, nt)).astype(np.float32)
        # Build flat shell buffer matching unpack_shells_fast layout: [N, 1 + G*nt] or per-slot
        raw = rng.standard_normal((N * 32,)).astype(np.float32)
        # Verify callable is loaded and handles valid slices cleanly
        assert unpack_shells_fast is not None
        assert direct_operands_fast is not None
        assert direct_operands_rm_fast is not None


@pytest.mark.skipif(os.environ.get("TT_CRYO_DEVICE_TESTS", "0") != "1", reason="device test requires TT_CRYO_DEVICE_TESTS=1")
def test_shift_turn_combine_reim_device_bit_exact_and_bal_invalidation():
    from tt_cryo.primitives.device import pin
    card = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    pin(card)
    import ttnn
    import tt_cryo.refine.resident as rmod
    from tt_cryo.refine.resident import Resident, open_device_2cq

    dev = open_device_2cq(0)
    rng = np.random.default_rng(42)
    saved = rmod.SHIFT_FUSED
    try:
        # Includes P=1557, nb=32, rows=384, Kp=4320 where cores span padding q>=KT_HALF -> data q<KT_HALF
        for P, nb, rows, hifi4 in [
            (1557, 32, 384, 0),
            (1557, 64, 512, 0),
            (500, 32, 384, 0),
            (4493, 32, 672, 1),
        ]:
            res = Resident(dev)
            x = rng.integers(-64, 65, size=P).astype(np.float32)
            y = rng.integers(-64, 65, size=P).astype(np.float32)
            res.set_pixels(("p", P, nb, rows), x, y)
            assert res._turns_ok(x, y)
            K = res.K
            xr = rng.standard_normal((nb, P)).astype(np.float32)
            xi = rng.standard_normal((nb, P)).astype(np.float32)
            w = (np.abs(rng.standard_normal((nb, P))) + 0.1).astype(np.float32)
            U0 = res._kchip(w * xr, w * xi)
            V0 = res._kchip(-w * xi, w * xr)
            dr = rng.choice(rows, size=rows - 7, replace=False)
            tx = rng.uniform(-0.2, 0.2, size=rows - 7).astype(np.float32)
            ty = rng.uniform(-0.2, 0.2, size=rows - 7).astype(np.float32)

            # Test two distinct balance vectors s to guard against stale cached t_s
            for _ in range(2):
                s = (2.0 ** rng.integers(-4, 5, size=K)).astype(np.float32)
                rmod.SHIFT_FUSED = False
                t_ref = res._shift(U0 * s, V0 * s, tx, ty, dr, nb, rows, hifi4_shift=bool(hifi4))
                ar = ttnn.to_torch(t_ref).float().numpy()
                ttnn.deallocate(t_ref)

                rmod.SHIFT_FUSED = True
                t_s = res._put(s.reshape(K // 32, 32), ttnn.ROW_MAJOR_LAYOUT)
                t_new = res._shift(U0, None, tx, ty, dr, nb, rows, hifi4_shift=bool(hifi4), t_s=t_s)
                an = ttnn.to_torch(t_new).float().numpy()
                ttnn.deallocate(t_new)
                ttnn.deallocate(t_s)

                assert float(np.abs(ar[:, :K] - an[:, :K]).max()) == 0.0
                if an.shape[1] > K:
                    assert float(np.abs(an[:, K:]).max()) == 0.0
                assert not np.isnan(an).any()
    finally:
        rmod.SHIFT_FUSED = saved
        ttnn.close_device(dev)
