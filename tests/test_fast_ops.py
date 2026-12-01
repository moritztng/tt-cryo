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

    # Lanes mode with pad_rm + dirty reused output buffer (bit-exact)
    used = np.zeros(NC * 1024, dtype=bool)
    used[slot] = True
    pad_rm = np.ascontiguousarray(slot_to_dst_rm(np.flatnonzero(~used)), dtype=np.int32)
    dirty = np.full(N_pad * NC * 3072 + 128, 7.25, dtype=np.float32)
    got3 = direct_operands_rm_fast(xr, xi, w, NC, dst_rm=slot_to_dst_rm(slot), pix=pix, n_pad=N_pad, pad_rm=pad_rm, out=dirty)
    assert got3 is not None and np.array_equal(got3, ref2)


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


def test_cand_unpack_chunk_and_window_cut_bit_exact():
    from tt_relion.fast_ops import cand_unpack_chunk_fast, cand_window_cut_fast
    rng = np.random.default_rng(11)
    N, R, O, o0 = 24, 504, 4608, 128
    rows = 672
    row_of = np.full(rows, -1, dtype=np.int64)
    dr = np.sort(rng.choice(rows, size=R, replace=False))
    row_of[dr] = np.arange(R)
    nslots, stride = 128, 512
    cnt = rng.integers(0, 60, size=nslots, dtype=np.int64)
    o = np.zeros((nslots, stride), dtype=np.uint32)
    of = o.view(np.float32)
    for j in range(nslots):
        c = int(cnt[j])
        if c:
            rs = rng.choice(dr, size=c)
            cs = rng.integers(0, O, size=c)
            o[j, 0:2 * c:2] = (rs * O + cs).astype(np.uint32)
            of[j, 1:2 * c:2] = rng.normal(100.0, 20.0, size=c).astype(np.float32)
    got_u = cand_unpack_chunk_fast(o, cnt, O, o0, row_of)
    assert got_u is not None
    rr_c, oo_c, vv_c = got_u
    nz = np.flatnonzero(cnt)
    idx_np = np.concatenate([o[j, 0:2 * cnt[j]:2] for j in nz]).astype(np.int64)
    val_np = np.concatenate([of[j, 1:2 * cnt[j]:2] for j in nz])
    r_, c_ = np.divmod(idx_np, O)
    assert np.array_equal(rr_c, row_of[r_].astype(np.int32))
    assert np.array_equal(oo_c, (c_ + o0).astype(np.int32))
    assert np.array_equal(vv_c.view(np.uint32), val_np.view(np.uint32))

    # Window cut: test both pre-sorted (cand_compact order) and unsorted (mixed chunks, >32 hits/row for heap sort)
    pn = np.repeat(np.arange(N, dtype=np.int64), R // N)
    plt = rng.uniform(0.0, 5.0, size=R).astype(np.float64)
    window = 40.0
    for unsorted in (False, True):
        if unsorted:
            rr_l = [rng.integers(0, R, size=50000, dtype=np.int32), rng.integers(0, R, size=20000, dtype=np.int32)]
            oo_l = [rng.integers(0, O, size=50000, dtype=np.int32), rng.integers(0, O, size=20000, dtype=np.int32)]
            vv_l = [rng.uniform(50.0, 120.0, size=50000).astype(np.float32), rng.uniform(50.0, 120.0, size=20000).astype(np.float32)]
        else:
            r_all = np.repeat(np.arange(R, dtype=np.int32), 200)
            o_all = np.tile(np.arange(200, dtype=np.int32) * 17, R)
            v_all = rng.uniform(50.0, 120.0, size=len(r_all)).astype(np.float32)
            rr_l, oo_l, vv_l = [r_all[:40000], r_all[40000:]], [o_all[:40000], o_all[40000:]], [v_all[:40000], v_all[40000:]]
        got_w = cand_window_cut_fast(rr_l, oo_l, vv_l, plt, window, pn, N)
        assert got_w is not None
        rr_g, oo_g, dl_g, best_g = got_w
        # Reference numpy implementation (exact copy of resident._window_cut)
        rr_n = np.concatenate(rr_l)
        oo_n = np.concatenate(oo_l)
        vv_n = 2.0 * np.concatenate(vv_l).astype(np.float64) + plt[rr_n]
        best_n = np.full(N, np.inf)
        np.minimum.at(best_n, pn[rr_n], vv_n)
        dl_n = vv_n - best_n[pn[rr_n]]
        k = np.flatnonzero(dl_n < window)
        k = k[np.argsort(oo_n[k].astype(np.uint16), kind="stable")]
        k = k[np.argsort(rr_n[k].astype(np.uint16), kind="stable")]
        assert np.array_equal(best_g, best_n)
        assert np.array_equal(rr_g, rr_n[k].astype(np.int32))
        assert np.array_equal(oo_g, oo_n[k].astype(np.int32))
        if not unsorted:
            assert np.array_equal(dl_g.view(np.uint32), dl_n[k].astype(np.float32).view(np.uint32))
        else:
            # For duplicate (r, o) in random unsorted test, sort tie-order may differ; verify multiset & exact dl
            assert np.allclose(np.sort(dl_g), np.sort(dl_n[k].astype(np.float32)), rtol=0, atol=0)


