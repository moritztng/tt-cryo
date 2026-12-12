"""Bit-exactness tests for tt_relion.fast_ops C kernels against the numpy references."""
import numpy as np
import pytest

from tt_relion.fast_ops import (
    direct_operands_fast,
    direct_operands_rm_fast,
    slot_to_dst_flat,
    slot_to_dst_rm,
    unpack_fold_fast,
    unpack_shells_fast,
)


_r, _c = np.divmod(np.arange(1024).reshape(32, 32), 32)
_FACE = ((_r // 16) * 2 + _c // 16) * 256 + (_r % 16) * 16 + _c % 16


def _wide_ref(a):
    n, NC, k, _ = a.shape
    return a[..., _FACE].transpose(0, 1, 3, 2, 4).reshape(n, NC, 32, 32 * k)


def _direct_operands_ref(xr, xi, w, NC):
    g = np.sqrt(w.astype(np.float64))
    z = np.zeros((3, len(xr), NC * 1024), np.float32)
    z[:, :, :xr.shape[1]] = g, g * xr, g * xi
    return _wide_ref(z.reshape(3, len(xr), NC, 1024).transpose(1, 2, 0, 3))


def test_direct_operands_plain_bit_exact():
    rng = np.random.default_rng(1)
    for N, P in [(1, 17), (7, 1024), (16, 25933)]:
        NC = (P + 1023) // 1024
        xr = rng.standard_normal((N, P)).astype(np.float32)
        xi = rng.standard_normal((N, P)).astype(np.float32)
        w = np.abs(rng.standard_normal((N, P))).astype(np.float32)
        w[:, ::11] = 0.0
        ref = _direct_operands_ref(xr, xi, w, NC)
        dst = slot_to_dst_flat(np.arange(P, dtype=np.int32))
        got = direct_operands_fast(xr, xi, w, NC, dst)
        assert got is not None
        assert got.shape == ref.shape and got.dtype == np.float32
        assert np.array_equal(got, ref)


def test_direct_operands_lanes_bit_exact():
    rng = np.random.default_rng(2)
    N, P, NC = 12, 25933, 28
    M = 25000
    pix = rng.permutation(P)[:M].astype(np.int32)
    slot = rng.permutation(NC * 1024)[:M].astype(np.int32)
    xr = rng.standard_normal((N, P)).astype(np.float32)
    xi = rng.standard_normal((N, P)).astype(np.float32)
    w = np.abs(rng.standard_normal((N, P))).astype(np.float32)
    w[:, ::7] = 0.0

    def lay(a):
        b = np.zeros((N, NC * 1024), a.dtype)
        b[:, slot] = a[:, pix]
        return b

    ref = _direct_operands_ref(lay(xr), lay(xi), lay(w), NC)
    dst = slot_to_dst_flat(slot)
    got = direct_operands_fast(xr, xi, w, NC, dst, pix=pix)
    assert got is not None
    assert np.array_equal(got, ref)


def test_unpack_shells_bit_exact_and_overflow():
    rng = np.random.default_rng(3)
    N = 10
    on = rng.integers(5, 40, size=N, dtype=np.int64)
    ni = rng.integers(2, 17, size=N, dtype=np.int64)
    nt_max = 16
    shells = 131
    sp = -(-(shells + 1) // 8) * 8  # 136
    O_tot = int(on.sum())
    # uint64 values well below 2^52 so float64 conversion and sum are exact
    u64 = rng.integers(0, 1 << 45, size=(O_tot, nt_max, sp), dtype=np.uint64)
    u64[:, :, -1] = 0  # overflow flag word must be 0
    u32 = u64.view(np.uint32).reshape(O_tot, nt_max, 2 * sp)

    v_ref = u64.sum(-1) * (2.0 ** -40)
    sh_ref = u64[:, :, :shells] * (2.0 ** -40)
    rows_ref = np.concatenate([
        si[:, :int(ni[i])].ravel()
        for i, si in enumerate(np.split(sh_ref, np.cumsum(on)[:-1]))
    ])

    rows_out = np.empty(rows_ref.size, dtype=np.float64)
    v_got = unpack_shells_fast(u32, on, ni, nt_max, sp, shells, rows_out=rows_out)
    assert v_got is not None
    assert np.array_equal(v_got, v_ref)
    assert np.array_equal(rows_out, rows_ref)

    # Overflow flag triggers AssertionError
    u32_bad = u32.copy()
    u32_bad[O_tot // 2, 1, -1] = 1
    with pytest.raises(AssertionError):
        unpack_shells_fast(u32_bad, on, ni, nt_max, sp, shells, rows_out=rows_out)

    # Direct d2_out + rows_out mode matches numpy reference bit-for-bit
    nt = ni - 1
    d2_ref = np.concatenate([
        vi[:, :int(nt[i])].T.astype(np.float32).ravel()
        for i, vi in enumerate(np.split(v_ref, np.cumsum(on)[:-1]))
    ])
    d2_out = np.empty(d2_ref.size, dtype=np.float32)
    rows_out2 = np.empty(rows_ref.size, dtype=np.float64)
    res = unpack_shells_fast(u32, on, ni, nt_max, sp, shells, rows_out=rows_out2, nt=nt, d2_out=d2_out)
    assert res is True
    assert np.array_equal(d2_out, d2_ref)
    assert np.array_equal(rows_out2, rows_ref)


def test_direct_operands_rm_bit_exact():
    rng = np.random.default_rng(4)
    N, P = 11, 25933
    NC = (P + 1023) // 1024
    N_pad = 16
    xr = rng.standard_normal((N, P)).astype(np.float32)
    xi = rng.standard_normal((N, P)).astype(np.float32)
    w = np.abs(rng.standard_normal((N, P))).astype(np.float32)
    g = np.sqrt(w.astype(np.float64))
    z = np.zeros((3, N_pad, NC * 1024), np.float32)
    z[:, :N, :P] = g, g * xr, g * xi
    ref = z.reshape(3, N_pad, NC, 1024).transpose(1, 2, 0, 3)
    got = direct_operands_rm_fast(xr, xi, w, NC, n_pad=N_pad)
    assert got is not None and got.shape == ref.shape
    assert np.array_equal(got, ref)

    # Lanes mode
    M = 20000
    pix = rng.permutation(P)[:M].astype(np.int32)
    slot = rng.permutation(NC * 1024)[:M].astype(np.int32)
    z2 = np.zeros((3, N_pad, NC * 1024), np.float32)
    rows_n = np.arange(N)[:, None]
    z2[0, rows_n, slot] = g[:, pix]
    z2[1, rows_n, slot] = (g * xr)[:, pix]
    z2[2, rows_n, slot] = (g * xi)[:, pix]
    ref2 = z2.reshape(3, N_pad, NC, 1024).transpose(1, 2, 0, 3)
    got2 = direct_operands_rm_fast(xr, xi, w, NC, dst_rm=slot_to_dst_rm(slot), pix=pix, n_pad=N_pad)
    assert got2 is not None and np.array_equal(got2, ref2)


def test_unpack_fold_bit_exact_and_overflow():
    rng = np.random.default_rng(5)
    for NG, T in [(1, 9), (1, 16), (2, 16)]:
        on = np.array([150, 200, 120], dtype=np.int64)
        nt = np.array([9, 8 if NG == 1 and T == 9 else (14 if NG == 1 else 25), 7], dtype=np.int64)
        tot_o = int(on.sum())
        u32 = rng.integers(0, 1 << 32, size=(tot_o, NG, 64), dtype=np.uint32)
        u32[:, :, 63] = 0
        u32[:, :, 1:2 * T:2] &= 0xFFFFF
        u64 = u32.astype(np.int64)
        v = ((u64[:, :, 1:2 * T:2] * 4294967296.0 + u64[:, :, 0:2 * T:2]) * 2.0 ** -40).reshape(tot_o, NG * T)
        ref = np.concatenate([
            vi[:, :int(nt[i])].T.astype(np.float32).ravel()
            for i, vi in enumerate(np.split(v, np.cumsum(on)[:-1]))
        ])
        got = np.empty_like(ref)
        assert unpack_fold_fast(u32, on, nt, NG, T, got)
        assert np.array_equal(got, ref)
        u32_bad = u32.copy()
        u32_bad[10, NG - 1, 63] = 1
        with pytest.raises(AssertionError):
            unpack_fold_fast(u32_bad, on, nt, NG, T, got)


def test_cand_unpack_raw_bit_exact():
    from tt_relion.fast_ops import cand_unpack_raw_fast
    rng = np.random.default_rng(7)
    nslots, stride = 240, 512
    cnt = rng.integers(0, 80, size=nslots, dtype=np.int64)
    cnt[::4] = 0
    o = np.zeros((nslots, stride), dtype=np.uint32)
    of = o.view(np.float32)
    for j in range(nslots):
        c = int(cnt[j])
        if c:
            o[j, 0:2 * c:2] = rng.integers(0, 2000000, size=c, dtype=np.uint32)
            of[j, 1:2 * c:2] = rng.normal(size=c).astype(np.float32)
    got = cand_unpack_raw_fast(o, cnt)
    assert got is not None
    idx_c, val_c = got
    nz = np.flatnonzero(cnt)
    idx_np = np.concatenate([o[j, 0:2 * cnt[j]:2] for j in nz]).astype(np.int64)
    val_np = np.concatenate([of[j, 1:2 * cnt[j]:2] for j in nz])
    assert np.array_equal(idx_c, idx_np)
    assert np.array_equal(val_c.view(np.uint32), val_np.view(np.uint32))
    idx0, val0 = cand_unpack_raw_fast(o, np.zeros(nslots, dtype=np.int64))
    assert len(idx0) == 0 and len(val0) == 0


def test_window_cut_fast_bit_exact():
    from tt_relion.fast_ops import window_cut_fast
    rng = np.random.default_rng(42)
    N = 16
    nt = rng.integers(5, 30, size=N)
    pn = np.repeat(np.arange(N, dtype=np.int64), nt)
    R = len(pn)
    total_O = 4608
    plt = rng.uniform(0.0, 5.0, size=R).astype(np.float64)
    window = 40.0
    # 3 chunks: mixed sorted + unsorted rows, plus a guaranteed minimum per particle
    rr_list, oo_list, vv_list = [], [], []
    for c in range(3):
        m = 4000
        rr_c = rng.integers(0, R, size=m, dtype=np.int64)
        oo_c = rng.integers(0, total_O, size=m, dtype=np.int64)
        vv_c = rng.uniform(100.0, 140.0, size=m).astype(np.float32)
        if c == 0:
            # ensure every particle has at least one sample
            first_r = np.searchsorted(pn, np.arange(N))
            rr_c[:N] = first_r
            vv_c[:N] = np.float32(95.0)
        rr_list.append(rr_c)
        oo_list.append(oo_c)
        vv_list.append(vv_c)

    got = window_cut_fast(rr_list, oo_list, vv_list, plt, pn, N, window)
    assert got is not None
    r_c, o_c, dl_c, best_c = got

    # Numpy reference (exact copy of Resident._window_cut)
    rr = np.concatenate(rr_list)
    oo = np.concatenate(oo_list)
    vv = 2.0 * np.concatenate(vv_list).astype(np.float64) + plt[rr]
    best_ref = np.full(N, np.inf)
    np.minimum.at(best_ref, pn[rr], vv)
    dl = vv - best_ref[pn[rr]]
    k = np.flatnonzero(dl < window)
    k = k[np.argsort(oo[k].astype(np.uint16), kind="stable")]
    k = k[np.argsort(rr[k].astype(np.uint16), kind="stable")]
    r_ref = rr[k].astype(np.int32)
    o_ref = oo[k].astype(np.int32)
    dl_ref = dl[k].astype(np.float32)

    assert np.array_equal(best_c, best_ref)
    assert np.array_equal(r_c, r_ref)
    assert np.array_equal(o_c, o_ref)
    assert np.array_equal(dl_c.view(np.uint32), dl_ref.view(np.uint32))

    # Error checks: missing particle best -> AssertionError
    with pytest.raises(AssertionError):
        window_cut_fast([np.array([0], dtype=np.int64)], [np.array([0], dtype=np.int64)],
                        [np.array([1.0], dtype=np.float32)], plt, pn, N, window)
    # Negative row index -> AssertionError
    with pytest.raises(AssertionError):
        window_cut_fast([np.array([-1], dtype=np.int64)], [np.array([0], dtype=np.int64)],
                        [np.array([1.0], dtype=np.float32)], plt, pn, N, window)


def test_own_window_cut_fast_parity():
    from tt_cryo.refine.fast_ops import own_window_cut_fast
    from tt_cryo.refine.relion import _window

    rng = np.random.default_rng(123)
    N = 16
    nt = rng.integers(5, 25, size=N)
    on = rng.integers(32, 160, size=N)
    blocks = [rng.uniform(0.0, 300.0, size=(int(t), int(o))).astype(np.float32) for t, o in zip(nt, on)]
    lo = rng.uniform(0.0, 15.0, size=int(on.sum())).astype(np.float32)
    lt = rng.uniform(0.0, 15.0, size=int(nt.sum())).astype(np.float32)
    window = 138.0

    got = own_window_cut_fast(blocks, lo.astype(np.float64), lt.astype(np.float64), on, nt, window)
    assert got is not None

    cuts_t = np.concatenate([[0], np.cumsum(nt)])
    cuts_o = np.concatenate([[0], np.cumsum(on)])
    ws = [_window(r, lo[c:d], lt[a:b], np.zeros(b - a, np.int64), 1, window)
          for r, a, b, c, d in zip(blocks, cuts_t, cuts_t[1:], cuts_o, cuts_o[1:])]
    ref = (np.concatenate([w_[0] + np.int32(a) for w_, a in zip(ws, cuts_t)]),
           np.concatenate([w_[1] for w_ in ws]),
           np.concatenate([w_[2] for w_ in ws]),
           np.concatenate([w_[3] for w_ in ws]))

    assert np.array_equal(got[0], ref[0])
    assert np.array_equal(got[1], ref[1])
    assert np.array_equal(got[2], ref[2])
    assert np.array_equal(got[3], ref[3])


def test_splat_add_cubes_fast_matches_volume():
    from tt_cryo.refine import fast_ops, splat

    rng = np.random.default_rng(42)
    r, pf, C = 12, 2, splat.CUBE
    org = splat.cubes(r, pf, C)
    S = C + 1
    sums = rng.standard_normal((len(org), S**3 * 3)).astype(np.float64)
    shape = (2 * pf * r + 3, 2 * pf * r + 3, pf * r + 2)
    init = (-(pf * r + 1), -(pf * r + 1))

    ref = splat.volume(sums, org, shape, init, C)
    out = np.zeros((*shape, 3), dtype=np.float64)
    fast_ops.splat_add_cubes_fast(out, sums, org, shape, init, S)
    np.testing.assert_allclose(out, ref, rtol=0.0, atol=1e-14)


def test_gather_img3_fast_matches_numpy():
    from tt_cryo.refine import fast_ops

    rng = np.random.default_rng(7)
    N, src_P, dst_P = 12, 1024, 387
    xr = rng.standard_normal((N, src_P)).astype(np.float32)
    xi = rng.standard_normal((N, src_P)).astype(np.float32)
    w = rng.random((N, src_P)).astype(np.float32)
    keep = np.sort(rng.choice(src_P, dst_P, replace=False)).astype(np.int32)
    out_xr = np.empty(N * dst_P, dtype=np.float32)
    out_xi = np.empty(N * dst_P, dtype=np.float32)
    out_w = np.empty(N * dst_P, dtype=np.float32)
    assert fast_ops.gather_img3_fast(xr, xi, w, keep, out_xr, out_xi, out_w, 0.5)
    np.testing.assert_array_equal(out_xr.reshape(N, dst_P), xr[:, keep])
    np.testing.assert_array_equal(out_xi.reshape(N, dst_P), xi[:, keep])
    np.testing.assert_allclose(out_w.reshape(N, dst_P), w[:, keep] * np.float32(0.5), rtol=0.0, atol=0.0)


def test_unpack_fused_d2_fast_bit_exact():
    from tt_cryo.refine.fast_ops import unpack_fused_d2_fast
    rng = np.random.default_rng(123)
    on = np.array([17, 0, 35, 9, 41], dtype=np.int64)
    nt = np.array([25, 10, 8, 25, 19], dtype=np.int64)
    d2_off = np.concatenate([[0], np.cumsum(on * nt)])[:-1]
    total = int((on * nt).sum())

    for s0, max_k, pad_cols in [(0, 16, 32), (16, 16, 20), (0, 25, 25)]:
        n_oi = int(on.sum())
        arr = rng.normal(size=(n_oi, pad_cols)).astype(np.float32)
        out_c = np.full(total, -7.0, dtype=np.float32)
        out_ref = out_c.copy()

        assert unpack_fused_d2_fast(arr, on, nt, d2_off, s0, max_k, out_c)
        off_p = 0
        for on_i, nt_i, doff in zip(on, nt, d2_off):
            k = min(int(nt_i) - s0, max_k)
            if k > 0 and on_i > 0:
                out_ref[doff:doff + nt_i * on_i].reshape(nt_i, on_i)[s0:s0 + k] = arr[off_p:off_p + on_i, :k].T
            off_p += int(on_i)
        assert np.array_equal(out_c.view(np.uint32), out_ref.view(np.uint32))


def test_splat_add_cubes_fast_omp_and_f32():
    from tt_cryo.refine import splat
    from tt_cryo.refine.fast_ops import splat_add_cubes_fast
    rng = np.random.default_rng(77)
    r, pf, C = 48, 2, 12
    S = C + 1
    org = splat.cubes(r, pf, C)
    assert len(org) >= 256  # exercises 2-pass z-band OpenMP path
    shape = (2 * pf * r + 1, 2 * pf * r + 1, pf * r + 1)
    init = (-pf * r, -pf * r)
    sums_f64 = rng.normal(size=(len(org), S**3 * 3)).astype(np.float64)
    sums_f32 = sums_f64.astype(np.float32)

    ref_f64 = splat.volume(sums_f64, org, shape, init, C=C)
    out_f64 = np.zeros((*shape, 3), dtype=np.float64)
    splat_add_cubes_fast(out_f64, sums_f64, org, shape, init, S)
    assert np.allclose(out_f64, ref_f64, rtol=0.0, atol=1e-13)

    out_f32_from_f64 = np.zeros((*shape, 3), dtype=np.float32)
    out_f32_from_f32 = np.zeros((*shape, 3), dtype=np.float32)
    splat_add_cubes_fast(out_f32_from_f64, sums_f64, org, shape, init, S)
    splat_add_cubes_fast(out_f32_from_f32, sums_f32, org, shape, init, S)
    assert np.array_equal(out_f32_from_f32.view(np.uint32), out_f32_from_f64.view(np.uint32))
    assert np.allclose(out_f32_from_f32, ref_f64.astype(np.float32), rtol=1e-5, atol=1e-5)


def test_splat_planes_fast_bit_exact():
    from tt_cryo.refine import splat
    from tt_cryo.refine.fast_ops import splat_planes_fast
    rng = np.random.default_rng(91)
    O = 128
    eul = rng.standard_normal((O, 9)).astype(np.float32)
    wimg = np.arange(O, dtype=np.int32)
    cnt = rng.integers(0, 22, size=O, dtype=np.int32)
    cnt[0] = 0
    cnt[1] = 1
    cnt[2] = splat.TM
    cnt[3] = splat.TM + 1
    K = int(cnt.sum())
    timg = rng.integers(0, 64, size=K, dtype=np.int32)
    tw = rng.uniform(0.0, 1.0, size=K).astype(np.float32)
    tw[0] = 0.0
    R = 193
    h_ref, m_ref = splat.planes(eul, 2, wimg.astype(np.int64) * R, cnt, timg.astype(np.int64) * R, tw)
    P_ref = len(m_ref)
    hdr = np.full((2 * (P_ref + 4), splat.HW), 0xdeadbeef, np.uint32)
    nrm = np.full((1, (P_ref + 4) * 3), 0xdeadbeef, np.uint32)
    P_got = splat_planes_fast(eul, 2, wimg, cnt, R, timg, tw, hdr, nrm)
    assert P_got == P_ref
    assert np.array_equal(hdr[:2 * P_got], h_ref)
    assert np.array_equal(nrm[0, :3 * P_got].reshape(-1, 3), m_ref)

    tw_bad = tw.copy()
    tw_bad[0] = 1.01
    with pytest.raises(AssertionError):
        splat_planes_fast(eul, 2, wimg, cnt, R, timg, tw_bad, hdr, nrm)


def test_unpack_shells_f32_f32_bit_exact():
    rng = np.random.default_rng(55)
    on = np.array([12, 7, 19, 5, 11], dtype=np.int64)
    nt = np.array([8, 4, 15, 3, 10], dtype=np.int64)
    ni = nt + 1
    n_img = 16
    S = 65
    sp = -(-(S + 3) // 4) * 4
    tot_o = int(on.sum())
    u32 = np.zeros((tot_o, n_img, sp), dtype=np.uint32)
    u32[:, :, :S] = rng.standard_normal((tot_o, n_img, S)).astype(np.float32).view(np.uint32)
    u32[:, :, -3] = rng.integers(0, 1 << 31, size=(tot_o, n_img), dtype=np.uint32)
    u32[:, :, -2] = rng.integers(0, 64, size=(tot_o, n_img), dtype=np.uint32)

    d2_off = np.concatenate([[0], np.cumsum(on * nt)])[:-1]
    row_off = np.concatenate([[0], np.cumsum(on * ni * S)])[:-1]
    rows_f64 = np.empty(int((on * ni * S).sum()), dtype=np.float64)
    rows_f32 = np.empty(int((on * ni * S).sum()), dtype=np.float32)
    d2_f64 = np.empty(int((on * nt).sum()), dtype=np.float32)
    d2_f32 = np.empty(int((on * nt).sum()), dtype=np.float32)

    assert unpack_shells_fast(u32, on, ni, n_img, sp, S, rows_out=rows_f64, nt=nt, d2_out=d2_f64,
                              s0=0, d2_off=d2_off, row_off=row_off, f32=True) is True
    assert unpack_shells_fast(u32, on, ni, n_img, sp, S, rows_out=rows_f32, nt=nt, d2_out=d2_f32,
                              s0=0, d2_off=d2_off, row_off=row_off, f32=True) is True
    assert np.array_equal(d2_f32.view(np.uint32), d2_f64.view(np.uint32))
    assert np.array_equal(rows_f32.astype(np.float64).view(np.uint64), rows_f64.view(np.uint64))


def test_shift_operands_reim_fast_parity():
    from tt_cryo.refine.fast_ops import shift_operands_reim_fast

    rng = np.random.default_rng(42)
    N, P, NC, W, nb = 9, 1307, 2, 1024, 16
    xr = rng.standard_normal((N, P)).astype(np.float32)
    xi = rng.standard_normal((N, P)).astype(np.float32)
    w = rng.uniform(0.05, 3.0, (N, P)).astype(np.float32)
    sel = np.array([0, 2, 2, 5, 8, 1], dtype=np.int64)
    s2_half = rng.uniform(0.2, 2.5, (NC * W,)).astype(np.float32)
    s2_full = rng.uniform(0.2, 2.5, (2 * NC * W,)).astype(np.float32)

    for need_m in (False, True):
        for half_a2 in (True, False):
            for use_s2 in (False, True):
                s2 = (s2_half if half_a2 else s2_full) if use_s2 else None
                U, M, A2, nx = shift_operands_reim_fast(
                    xr, xi, w, sel, NC, W, nb, need_m=need_m, s2=s2, half_a2=half_a2
                )
                assert U.shape == (nb, 2 * NC * W)
                assert A2.shape == (nb, NC * W if half_a2 else 2 * NC * W)
                assert (M is None) == (not need_m)
                assert np.all(U[len(sel):] == 0.0)
                assert np.all(A2[len(sel):] == 0.0)

                xr_s = xr[sel].astype(np.float64)
                xi_s = xi[sel].astype(np.float64)
                w_s = w[sel].astype(np.float64)
                nx_ref = (w_s * (xr_s * xr_s + xi_s * xi_s)).sum(axis=1)
                np.testing.assert_allclose(nx, nx_ref, rtol=1e-13, atol=1e-13)

                wr_ref = (w_s * xr_s).astype(np.float32)
                wi_ref = (w_s * xi_s).astype(np.float32)
                for c in range(NC):
                    p0 = c * W
                    cnt = max(0, min(W, P - p0))
                    cre, cim = c * 2 * W, c * 2 * W + W
                    np.testing.assert_array_equal(U[:len(sel), cre:cre + cnt], wr_ref[:, p0:p0 + cnt])
                    np.testing.assert_array_equal(U[:len(sel), cim:cim + cnt], wi_ref[:, p0:p0 + cnt])
                    if cnt < W:
                        assert np.all(U[:len(sel), cre + cnt:cre + W] == 0.0)
                        assert np.all(U[:len(sel), cim + cnt:cim + W] == 0.0)
                    if half_a2:
                        ch = c * W
                        a2_ref = w[sel, p0:p0 + cnt] * (s2[ch:ch + cnt] if use_s2 else np.float32(1.0))
                        np.testing.assert_array_equal(A2[:len(sel), ch:ch + cnt], a2_ref)
                    else:
                        a2r_ref = w[sel, p0:p0 + cnt] * (s2[cre:cre + cnt] if use_s2 else np.float32(1.0))
                        a2i_ref = w[sel, p0:p0 + cnt] * (s2[cim:cim + cnt] if use_s2 else np.float32(1.0))
                        np.testing.assert_array_equal(A2[:len(sel), cre:cre + cnt], a2r_ref)
                        np.testing.assert_array_equal(A2[:len(sel), cim:cim + cnt], a2i_ref)
                    if need_m:
                        mv_ref = np.hypot(wr_ref[:, p0:p0 + cnt], wi_ref[:, p0:p0 + cnt])
                        np.testing.assert_allclose(M[:, cre:cre + cnt], mv_ref, rtol=1e-6, atol=0.0)
                        np.testing.assert_allclose(M[:, cim:cim + cnt], mv_ref, rtol=1e-6, atol=0.0)


def test_shift_operands_kchip_fast_parity():
    from tt_cryo.refine.fast_ops import shift_operands_kchip_fast

    rng = np.random.default_rng(20261212)
    N, P, W = 7, 173, 64
    NC = (P + W - 1) // W
    nb = 10
    K = 2 * NC * W
    xr = rng.normal(size=(N, P)).astype(np.float32)
    xi = rng.normal(size=(N, P)).astype(np.float32)
    w = rng.uniform(0.1, 3.0, size=(N, P)).astype(np.float32)
    sel = np.array([5, 0, 3, 6, 1], dtype=np.int64)
    s_full = rng.uniform(0.5, 1.5, size=K).astype(np.float32)
    s2_full = rng.uniform(0.5, 1.5, size=K).astype(np.float32)

    xr_s = xr[sel].astype(np.float64)
    xi_s = xi[sel].astype(np.float64)
    w_s = w[sel].astype(np.float64)
    nx_ref = (w_s * (xr_s * xr_s + xi_s * xi_s)).sum(axis=1)
    wr_ref = (w_s * xr_s).astype(np.float32)
    wi_ref = (w_s * xi_s).astype(np.float32)

    for use_s in (True, False):
        for use_s2 in (True, False):
            for need_m in (False, True):
                U, V, M, A2, nx = shift_operands_kchip_fast(
                    xr, xi, w, sel, NC, W, nb, need_m=need_m,
                    s=s_full if use_s else None, s2=s2_full if use_s2 else None,
                )
                assert U.shape == (nb, K) and V.shape == (nb, K) and A2.shape == (nb, K)
                assert (M is None) == (not need_m)
                assert np.all(U[len(sel):] == 0.0)
                assert np.all(V[len(sel):] == 0.0)
                assert np.all(A2[len(sel):] == 0.0)
                np.testing.assert_allclose(nx, nx_ref, rtol=1e-13, atol=1e-13)
                for c in range(NC):
                    p0 = c * W
                    cnt = max(0, min(W, P - p0))
                    cre, cim = c * 2 * W, c * 2 * W + W
                    sr = s_full[cre:cre + cnt] if use_s else np.float32(1.0)
                    si = s_full[cim:cim + cnt] if use_s else np.float32(1.0)
                    s2r = s2_full[cre:cre + cnt] if use_s2 else np.float32(1.0)
                    s2i = s2_full[cim:cim + cnt] if use_s2 else np.float32(1.0)
                    np.testing.assert_allclose(U[:len(sel), cre:cre + cnt], wr_ref[:, p0:p0 + cnt] * sr, rtol=1e-6, atol=0.0)
                    np.testing.assert_allclose(U[:len(sel), cim:cim + cnt], wi_ref[:, p0:p0 + cnt] * si, rtol=1e-6, atol=0.0)
                    np.testing.assert_allclose(V[:len(sel), cre:cre + cnt], (-wi_ref[:, p0:p0 + cnt]) * sr, rtol=1e-6, atol=0.0)
                    np.testing.assert_allclose(V[:len(sel), cim:cim + cnt], wr_ref[:, p0:p0 + cnt] * si, rtol=1e-6, atol=0.0)
                    np.testing.assert_allclose(A2[:len(sel), cre:cre + cnt], w[sel, p0:p0 + cnt] * s2r, rtol=1e-6, atol=0.0)
                    np.testing.assert_allclose(A2[:len(sel), cim:cim + cnt], w[sel, p0:p0 + cnt] * s2i, rtol=1e-6, atol=0.0)
                    if cnt < W:
                        assert np.all(U[:len(sel), cre + cnt:cre + W] == 0.0)
                        assert np.all(V[:len(sel), cre + cnt:cre + W] == 0.0)
                        assert np.all(A2[:len(sel), cre + cnt:cre + W] == 0.0)
                    if need_m:
                        mv_ref = np.hypot(wr_ref[:, p0:p0 + cnt], wi_ref[:, p0:p0 + cnt])
                        np.testing.assert_allclose(M[:, cre:cre + cnt], mv_ref, rtol=1e-6, atol=0.0)
                        np.testing.assert_allclose(M[:, cim:cim + cnt], mv_ref, rtol=1e-6, atol=0.0)


