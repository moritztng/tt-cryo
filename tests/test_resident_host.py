"""Host side of tt_relion.resident without a chip: the operands it would upload, multiplied in float64, give
RELION's direct sum w |P - S X|^2. The chip side (projection, digit products, combine) is graded on a device."""
import sys
import types

import numpy as np
import pytest

sys.modules.setdefault("ttnn", types.SimpleNamespace(TILE_LAYOUT=0, ROW_MAJOR_LAYOUT=1, Tensor=object))
for m in ("tt_cryo.refine.oz_fused", "tt_cryo.refine.proj_lerp"):
    sys.modules.setdefault(m, types.SimpleNamespace(cand_compact=None, cand_compact_many=None, row_min_enqueue=None, row_min_finish=None, oz_all=None, oz_combine=None, oz_cut=None, oz_fused=None, proj_rot=None, proj_rot_blk16=None,
                                                    corner_table=None, corner_table_blk16=None, direct_pages=None, T_MAX=16, G_MAX=3, VP=512))
from tt_cryo.refine.resident import Resident  # noqa: E402


def test_operands_match_direct_form():
    rng = np.random.default_rng(0)
    N, T, P, O = 3, 5, 1500, 7
    xr, xi = rng.normal(size=(2, N, P)).astype(np.float32)
    w = rng.uniform(0, 1, (N, P)).astype(np.float32)
    tx, ty = (rng.normal(size=(2, N, T)) * 0.05).astype(np.float32)
    x, y = rng.integers(0, 30, P).astype(np.float32), rng.integers(-30, 30, P).astype(np.float32)
    pr, pi = rng.normal(size=(2, O, P)).astype(np.float32)
    r = Resident(None)
    r.P, r.NC = P, -(-P // 1024)
    r.K = r.NC * 2048
    A, A2, nx = r._operands(xr, xi, w, tx.ravel(), ty.ravel(), np.repeat(np.arange(N), T), x, y)
    B = r._kchip(pr, pi).astype(np.float64)
    d2 = (nx[:, None] + A2 @ (B * B).T - 2 * A @ B.T).reshape(N, T, O).transpose(0, 2, 1)
    ph = tx[:, :, None].astype(np.float64) * x + ty[:, :, None].astype(np.float64) * y
    sx = (xr[:, None] + 1j * xi[:, None]) * np.exp(1j * ph)                       # [N, T, P]
    ref = (pr + 1j * pi)[None, :, None]                                             # [1, O, 1, P]
    direct = (w[:, None, None].astype(np.float64) * np.abs(ref - sx[:, None]) ** 2).sum(-1)
    err = np.abs(d2 - direct).max() / np.abs(direct).max()
    assert err < 1e-6, err          # the operands are rounded to fp32 for upload


def test_layout_spreads_the_particle_norm_over_its_rows():
    """The chip runs sum w |P|^2 on the norm rows and copies it over rows // nb slots. Done here in float64, every
    layout gives the direct sum: many particles (one norm row each), ragged translation lists, a few particles with
    many translations and a fine batch (several norm rows per particle). No layout has more rows than the
    translations fill."""
    rng = np.random.default_rng(1)
    P, O = 300, 5
    x, y = rng.integers(0, 30, P).astype(np.float32), rng.integers(-30, 30, P).astype(np.float32)
    pr, pi = rng.normal(size=(2, O, P)).astype(np.float32)
    r = Resident(None)
    r.P, r.NC = P, 1
    r.K = 2048
    B = r._kchip(pr, pi).astype(np.float64)
    fine = [60, 12, 36, 44, 28, 8, 52, 40, 36, 24, 48, 32, 36, 56, 20, 40, 36, 44, 28, 36, 64]
    for counts, nb_want in (([37] * 24, 128), ([4, 16, 8, 1, 9] * 4, 32), ([37] * 3, 32), ([2] * 40, 64), (fine, 64)):
        N = len(counts)
        pn = np.repeat(np.arange(N), counts)
        xr, xi = rng.normal(size=(2, N, P)).astype(np.float32)
        w = rng.uniform(0, 1, (N, P)).astype(np.float32)
        tx, ty = (rng.normal(size=(2, len(pn))) * 0.05).astype(np.float32)
        dr, sel, nb, rows = r._layout(pn, N)
        assert rows == -(-len(pn) // 512) * 512 and rows % nb == 0 and len(set(dr)) == len(pn) and nb == nb_want
        assert np.array_equal(sel[dr % nb], pn) and len(sel) <= nb
        A, A2, nx = r._operands(xr, xi, w, tx, ty, pn, x, y, dr, sel)
        norm = np.zeros((nb, O))
        norm[:len(A2)] = nx[:, None] + A2 @ (B * B).T
        d2 = (np.tile(norm, (rows // nb, 1))[:len(A)] - 2 * A @ B.T)[dr]
        ph = tx[:, None].astype(np.float64) * x + ty[:, None].astype(np.float64) * y
        sx = (xr[pn] + 1j * xi[pn]) * np.exp(1j * ph)                               # [R, P]
        direct = (w[pn][:, None].astype(np.float64) * np.abs((pr + 1j * pi)[None] - sx[:, None]) ** 2).sum(-1)
        err = np.abs(d2 - direct).max() / np.abs(direct).max()
        assert err < 1e-6, (counts[:3], err)


def test_corner_table_matches_the_direct_form():
    from tt_relion.resident import TBLK, _corner_table
    X, Y, Z = 20, 37, 37
    nvox = X * Y * Z
    assert nvox > TBLK and nvox % TBLK
    mdl = np.random.default_rng(3).standard_normal((nvox, 2)).astype(np.float32)
    mp = np.concatenate([mdl, np.zeros((X * Y + X + 2, 2), np.float32)])
    ref = np.empty((nvox, 16), np.float32)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                o, c = dx + dy * X + dz * X * Y, 4 * dz + 2 * dy + dx
                ref[:, 2 * c:2 * c + 2] = mp[o:o + nvox]
    assert np.array_equal(_corner_table(mdl, X, Y), ref)


def test_model_pages_give_the_chip_every_corner():
    """What kernels/table/reader.cpp copies from _model_pages is _corner_table: four words from each of four streams."""
    from tt_relion.resident import VP, _corner_table, _model_pages
    X, Y, Z = 20, 37, 37
    nvox = X * Y * Z
    mdl = np.random.default_rng(4).standard_normal((nvox, 2)).astype(np.float32)
    pages = _model_pages(mdl, X, Y)
    assert pages.shape[1] == 1024 and nvox % VP
    tab = np.zeros((nvox, 16), np.float32)
    for v0 in range(0, nvox, VP):
        n = min(VP, nvox - v0)
        for s, o in enumerate((0, X, X * Y, X * Y + X)):
            a = v0 + o
            two = pages[a // VP:a // VP + 2].reshape(-1)                # the two pages a core reads for this stream
            assert len(two) == 2048
            i = 2 * (a % VP) + 2 * np.arange(n)[:, None] + np.arange(4)
            tab[v0:v0 + n, 4 * s:4 * s + 4] = two[i]
    assert np.array_equal(tab, _corner_table(mdl, X, Y))


def test_table_turns_are_host_wide_and_counted(monkeypatch, tmp_path):
    import threading

    from tt_relion import resident
    monkeypatch.setattr(resident, "TURNS", 2)
    monkeypatch.setattr(resident.tempfile, "gettempdir", lambda: str(tmp_path))
    got = threading.Event()

    def third():
        with resident._turn():
            got.set()
    with resident._turn():
        with resident._turn():
            t = threading.Thread(target=third)
            t.start()
            assert not got.wait(0.5)        # both places taken
        assert got.wait(5)                  # one given back
    t.join()


def test_candidates_are_the_window_of_each_particle():
    """The candidate form on stand-in chip pieces: an inexact row minimum, a compaction that emits exactly the
    elements under each row's threshold, device rows permuted. Every sample within the window of its particle's best
    comes back with its distance, and nothing else."""
    import tt_relion.resident as rs
    rng = np.random.default_rng(3)
    rs.ttnn.from_torch = lambda t, **k: t.numpy()
    rs.ttnn.deallocate = lambda t: None
    rs.ttnn.float32 = None

    def compact(D, thr, rows, cols, sub=None):
        r, c = np.nonzero(D[:rows, :cols] < thr.reshape(-1)[:rows, None])
        return r * cols + c, D[r, c]
    rs.cand_compact = compact
    r = Resident(None)
    r.c = {}
    for counts in ([37] * 24, [4, 16, 8, 1, 9] * 4, [37] * 3):
        N = len(counts)
        pn = np.repeat(np.arange(N), counts)
        dr, sel, nb, rows = r._layout(pn, N)
        plt = rng.uniform(0, 6, len(pn))
        chunks, kept, rmin, o0 = [], [], [], 0
        for O, Op in ((512, 512), (300, 512)):
            half = (rng.gamma(2.0, 30.0, (len(pn), O)) + 500).astype(np.float32)     # d2 / 2 + orientation prior / 2
            D = np.zeros((rows, Op), np.float32)
            D[dr, :O] = half
            D[:, O:] = 1e30
            kept.append((D, o0, O))
            chunks.append(half)
            rmin.append(half.min(1).astype(np.float64) * (1 + rng.uniform(-1, 1, len(pn)) * 2.0 ** -8))
            o0 += O
        rr, oo, dl, best = r._candidates(kept, np.min(rmin, 0), plt, 40.0, dr, pn, N, rows)
        E = 2.0 * np.concatenate(chunks, 1).astype(np.float64) + plt[:, None]
        b = np.full(N, np.inf)
        np.minimum.at(b, pn, E.min(1))
        want_r, want_o = np.nonzero(E - b[pn][:, None] < 40.0)
        assert np.array_equal(rr, want_r) and np.array_equal(oo, want_o) and np.array_equal(best, b)
        assert np.abs(dl - (E - b[pn][:, None])[want_r, want_o]).max() < 1e-4

    # Dense fallback (all-dense single/multi-chunk and mixed compact-then-dense) matches exact sorted float64 window.
    import torch
    rs.ttnn.to_torch = lambda x: torch.from_numpy(x)
    calls = [0]

    def mixed_compact(D, thr, rows, cols, sub=None):
        calls[0] += 1
        return compact(D, thr, rows, cols) if calls[0] == 1 else None

    for mode, shape_list in (("dense", ((512, 512),)), ("dense", ((512, 512), (300, 512))),
                             ("mixed", ((200, 256), (300, 512), (100, 256)))):
        calls[0] = 0
        rs.cand_compact = mixed_compact if mode == "mixed" else (lambda D, thr, rows, cols, sub=None: None)
        N = 12
        pn = np.repeat(np.arange(N), 21)
        dr, sel, nb, rows = r._layout(pn, N)
        plt = rng.uniform(0, 6, len(pn))
        chunks, kept, rmin, o0 = [], [], [], 0
        for O, Op in shape_list:
            half = (rng.gamma(2.0, 30.0, (len(pn), O)) + 500).astype(np.float32)
            D = np.zeros((rows, Op), np.float32)
            D[dr, :O] = half
            D[:, O:] = 1e30
            kept.append((D, o0, O))
            chunks.append(half)
            rmin.append(half.min(1).astype(np.float64))
            o0 += O
        rr, oo, dl, best = r._candidates(kept, np.min(rmin, 0), plt, 40.0, dr, pn, N, rows)
        E = 2.0 * np.concatenate(chunks, 1).astype(np.float64) + plt[:, None]
        b = np.full(N, np.inf)
        np.minimum.at(b, pn, E.min(1))
        want_r, want_o = np.nonzero(E - b[pn][:, None] < 40.0)
        assert np.array_equal(rr, want_r) and np.array_equal(oo, want_o) and np.array_equal(best, b)
        assert np.abs(dl - (E - b[pn][:, None])[want_r, want_o]).max() < 1e-4

    # Small-chunk direct read: when rows * O <= 2 * ncores * 4096, _candidates skips cand_compact and filters D directly.
    dev = types.SimpleNamespace(compute_with_storage_grid_size=lambda: types.SimpleNamespace(x=12, y=10))
    r_small = Resident(dev)
    r_small.c = {}
    calls[0] = 0

    def track_compact(D, thr, rows, cols, sub=None):
        calls[0] += 1
        return compact(D, thr, rows, cols)
    rs.cand_compact = track_compact
    N = 12
    pn = np.repeat(np.arange(N), 21)
    dr, sel, nb, rows = r_small._layout(pn, N)
    plt = rng.uniform(0, 6, len(pn))
    chunks, kept, rmin, o0 = [], [], [], 0
    for O, Op in ((4096, 4096), (512, 512)):
        half = (rng.gamma(2.0, 30.0, (len(pn), O)) + 500).astype(np.float32)
        D = np.zeros((rows, Op), np.float32)
        D[dr, :O] = half
        D[:, O:] = 1e30
        kept.append((D, o0, O))
        chunks.append(half)
        rmin.append(half.min(1).astype(np.float64))
        o0 += O
    rr, oo, dl, best = r_small._candidates(kept, np.min(rmin, 0), plt, 40.0, dr, pn, N, rows)
    assert calls[0] == 1  # only the 4096-wide chunk ran cand_compact; 512-wide chunk read directly
    E = 2.0 * np.concatenate(chunks, 1).astype(np.float64) + plt[:, None]
    b = np.full(N, np.inf)
    np.minimum.at(b, pn, E.min(1))
    want_r, want_o = np.nonzero(E - b[pn][:, None] < 40.0)
    assert np.array_equal(rr, want_r) and np.array_equal(oo, want_o) and np.array_equal(best, b)
    assert np.abs(dl - (E - b[pn][:, None])[want_r, want_o]).max() < 1e-4


def test_own_form_scores_each_particle_on_its_own_set():
    """d2_own on stand-in chip pieces (float64 products, one 'digit'): every particle's block is the direct sum
    w |P - S X|^2 over its own orientations and translations, whatever the set sizes and list lengths, and a call
    that needs several programs or a padded one returns the same."""
    import torch

    import tt_relion.resident as rs

    class T:
        def __init__(self, a):
            self.a, self.shape = a, a.shape

        def is_allocated(self):
            return True
    tt = rs.ttnn
    tt.float32, tt.int32 = "f", "i"
    tt.from_torch = lambda t, **k: T(t.numpy().astype(np.float64 if k.get("dtype") == "f" else np.int64))
    tt.to_torch = lambda x: torch.from_numpy(np.ascontiguousarray(x.a))
    tt.to_layout = lambda x, layout: x
    tt.reshape = lambda x, shape: T(x.a.reshape(tuple(shape)))
    tt.multiply = lambda a, b: T(a.a * (b.a if isinstance(b, T) else b))
    tt.abs = lambda x: T(np.abs(x.a))
    tt.max = lambda x, dim: T(x.a.max(dim))
    tt.pad = lambda x, p, v: T(np.pad(x.a, p))
    tt.slice = lambda x, b, e: T(x.a[tuple(slice(i, j) for i, j in zip(b, e))])
    tt.deallocate = lambda x: None
    tt.synchronize_device = lambda d: None

    def proj(e, pix):                           # a stand-in projection: smooth in the matrix, zero on pad pixels
        ph = e[:, 0:1] * (pix + 1) * 0.37 + e[:, 4:5] * 1.3
        amp = 1.0 / (1.0 + 0.05 * pix)
        return np.cos(ph) * amp, np.sin(ph + e[:, 7:8]) * amp

    def proj_rot(tab, pix, rot, geom):          # rot [O, 8] = pf * (e0, e1, e3, e4, e6, e7, 0, 0) -> [2 O NC, 1024]
        e = np.zeros((len(rot.a), 9))
        e[:, [0, 1, 3, 4, 6, 7]] = rot.a[:, :6] / r.pf
        NC = pix.a.shape[0] // 2
        out = np.zeros((2, len(e), NC * 1024))
        out[0, :, :P], out[1, :, :P] = proj(e, np.arange(P))
        return T(out.reshape(2, len(e), NC, 1024).transpose(1, 2, 0, 3).reshape(-1, 1024))
    rs.proj_rot = proj_rot
    rs.oz_cut = lambda X, e, n: T(np.concatenate([(X.a * np.ldexp(1.0, -e.a.reshape(-1)[:len(X.a)])[:, None])[None],
                                                  np.zeros((n - 1,) + X.a.shape)]))
    seen = []

    def oz_fused(Ad, Bd, n, rb, nb, bt, q=1, adm=False, bdm=False):
        assert bt and adm == bdm and Ad.shape[1] == 32 * rb and Bd.shape[1] % (32 * nb) == 0
        assert Ad.shape[0] == Bd.shape[0] == q * n
        seen.append(q)
        S = np.zeros((q * n, Ad.shape[1], Bd.shape[1]))
        for j in range(q):                      # digit-major operands: plane i of batch j is i * q + j
            S[j * n] = Ad.a[j] @ Bd.a[j].T
        return T(S)
    rs.oz_fused = oz_fused

    def oz_combine(S, ea, eb, n, q=1):
        R, O = S.shape[1], S.shape[2]
        hi = S.a.reshape(q, n, R, O)[:, 0] * np.ldexp(1.0, ea.a.reshape(q, R, 1) + eb.a.reshape(q, 1, O))
        return T(hi.reshape(q * R, O)), T(np.zeros((q * R, O)))
    rs.oz_combine = oz_combine

    rng = np.random.default_rng(5)
    # 1,500 pixels are two chunks; 285 are part of one, and K then holds only the tiles they fill
    for P, Kp, N, tight in ((1500, 4320, 5, 0), (1500, 4320, 5, 1), (1500, 4320, 1, 0), (285, (576 if rs.K_FIT else 960) if rs.K_PACK else rs.k_pad(2048), 5, 1)):
        x, y = (np.arange(P) % 40).astype(np.float32), (np.arange(P) // 40 - 18).astype(np.float32)
        free = 3 * 4 * 13 * Kp * 96 * 2 if tight else 1 << 40
        r = Resident(None)
        r.free, r.pf, r.geom, r.tab = free, 2, None, None
        r.set_pixels("k", x, y)
        assert r.Kp == Kp
        on = rng.integers(20, 90, N)
        nt = rng.integers(1, 12, N)
        eul = rng.uniform(-1, 1, (int(on.sum()), 9)).astype(np.float32)
        xr, xi = rng.standard_normal((2, N, P)).astype(np.float32)
        w = rng.uniform(0.5, 2, (N, P)).astype(np.float32)
        pn = np.repeat(np.arange(N), nt)
        tx, ty = (rng.uniform(-0.2, 0.2, (2, len(pn)))).astype(np.float32)
        seen.clear()
        got = r.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y)
        assert len(got) == N and (len(seen) > 2) == (free < 1 << 40 and N > 1) and 1 in seen
        e0, r0 = np.concatenate([[0], np.cumsum(on)]), np.concatenate([[0], np.cumsum(nt)])
        for i in range(N):
            pr, pi = proj(eul[e0[i]:e0[i + 1]].astype(np.float64), np.arange(P))
            ph = tx[r0[i]:r0[i + 1], None].astype(np.float64) * x + ty[r0[i]:r0[i + 1], None].astype(np.float64) * y
            sx = (xr[i] + 1j * xi[i]) * np.exp(1j * ph)                                 # [T, P]
            d = (w[i] * np.abs(sx[:, None] - (pr + 1j * pi)[None]) ** 2).sum(-1)        # [T, on]
            assert got[i].shape == d.shape
            assert np.abs(got[i] - d).max() < 2e-6 * np.abs(d).max(), (N, i, np.abs(got[i] - d).max())


@pytest.mark.parametrize("shift", [False, True, "half", "half_fma", "kern"])
def test_direct_own_form_is_one_list_of_orientations_that_name_their_particle(monkeypatch, shift):
    """The direct d2_own on a stand-in kernel (float64, the fold's output words): every particle's block is the sum
    w |P - S X|^2 over its own orientations and translations, with set sizes that differ by 30x, more translations
    than a program takes, and a memory budget that cuts the batch into several programs. shift: the image pages
    are made by stand-in chip ops from the unshifted particle (tiles in the kernel's page order), not uploaded;
    "half": a translation's phase is made once and the chunk holds re pages, im pages, g (TT_RELION_PAGE_HALF);
    "kern": fused direct_pages kernel (TT_RELION_PAGE_KERN)."""
    import torch

    import tt_relion.resident as rs

    class T:
        def __init__(self, a):
            self.a, self.shape = a, a.shape
    tt = rs.ttnn
    monkeypatch.setattr(tt, "float32", "f", raising=False)
    monkeypatch.setattr(tt, "uint32", "u", raising=False)
    monkeypatch.setattr(tt, "DRAM_MEMORY_CONFIG", "d", raising=False)
    monkeypatch.setattr(tt, "from_torch", lambda t, **k: T(t.numpy().copy()), raising=False)
    monkeypatch.setattr(tt, "to_torch", lambda x: torch.from_numpy(np.ascontiguousarray(x.a)), raising=False)
    monkeypatch.setattr(tt, "deallocate", lambda x: None, raising=False)
    monkeypatch.setattr(tt, "synchronize_device", lambda d: None, raising=False)
    monkeypatch.setattr(rs, "OWN_DIRECT", 1)
    monkeypatch.setattr(rs, "OWN_FOLD", 1)
    monkeypatch.setattr(rs, "SHIFT", shift)
    monkeypatch.setattr(rs, "HALF", shift in ("half", "half_fma", "kern"))
    monkeypatch.setattr(rs, "PAGE_FMA", shift == "half_fma")
    monkeypatch.setattr(rs, "PAGE_KERN", shift == "kern")
    val = lambda v: v.a if isinstance(v, T) else v  # noqa: E731
    for name, f in (("multiply", np.multiply), ("add", np.add), ("subtract", np.subtract), ("round", np.rint),
                    ("cos", np.cos), ("sin", np.sin)):
        monkeypatch.setattr(tt, name, lambda *v, f=f: T(f(*map(val, v))), raising=False)
    monkeypatch.setattr(tt, "addcmul", lambda a, b, c, value=1.0: T(val(a) + value * val(b) * val(c)), raising=False)
    monkeypatch.setattr(tt, "concat", lambda ts, dim: T(np.concatenate([t.a for t in ts], dim)), raising=False)
    monkeypatch.setattr(tt, "to_layout", lambda t, layout: t, raising=False)

    def direct_pages(xy, G, params, n, NC, W):
        # Stand-in for kernels/direct_pages: xy [2, NC, 32, 32], G [3*n*NC, 1024] linear-face, params [n, 4*W+16] int32
        x_, y_ = xy.a[0].astype(np.float64), xy.a[1].astype(np.float64)        # [NC, 32, 32]
        G_ = G.a.reshape(n, NC, 3, 1024)[..., rs._FACE].astype(np.float64)
        g, gr, gi = G_[:, :, 0], G_[:, :, 1], G_[:, :, 2]
        par_u = params.a.view(np.uint32)
        par_f = par_u.view(np.float32).astype(np.float64)
        a, b = par_f[:, 0:4 * W:4], par_f[:, 1:4 * W:4]
        rx, ry = par_f[:, 2:4 * W:4], par_f[:, 3:4 * W:4]
        out = np.empty((n, NC, 32, 32 * (2 * W + 1)), np.float64)
        for p in range(n):
            z = int(par_u[p, 4 * W])
            for w in range(W):
                if w == z:
                    out[p, :, :, 32 * w:32 * (w + 1)] = 0.0
                    out[p, :, :, 32 * (W + w):32 * (W + w + 1)] = 0.0
                else:
                    s = a[p, w] * x_ + b[p, w] * y_
                    th = (s - np.rint(s)) * (2 * np.pi) + (rx[p, w] * x_ + ry[p, w] * y_)
                    c, sn = np.cos(th), np.sin(th)
                    out[p, :, :, 32 * w:32 * (w + 1)] = c * gr[p] - sn * gi[p]
                    out[p, :, :, 32 * (W + w):32 * (W + w + 1)] = c * gi[p] + sn * gr[p]
            out[p, :, :, 32 * 2 * W:32 * (2 * W + 1)] = g[p]
        return T(out)
    monkeypatch.setattr(rs, "direct_pages", direct_pages)
    P, programs = 1500, []

    def proj(e, px, py):
        p = np.where(px < 1000, px + 40 * (py + 18), 0.0)
        ph = e[:, 0:1] * (p + 1) * 0.37 + e[:, 4:5] * 1.3
        amp = np.where(px < 1000, 1.0 / (1.0 + 0.05 * p), 0.0)
        return np.cos(ph) * amp, np.sin(ph + e[:, 7:8]) * amp

    def proj_rot(tab, pix, rot, geom, img, T, fold, groups=0, half=False, shells=None, part_counts=None, part_ni=None,
                 shell_f32=False, shell_bf16=False):
        assert not shell_bf16
        assert half == (shift in ("half", "half_fma", "kern"))
        NC = pix.a.shape[0] // 2
        e = np.zeros((len(rot.a), 9))
        e[:, [0, 1, 3, 4, 6, 7]] = rot.a[:, :6] / r.pf
        ref = np.stack(proj(e, pix.a[0::2].ravel(), pix.a[1::2].ravel()), 0)
        part = rot.a[:, 6].astype(int)
        NG = groups or len(img)
        u = np.zeros((len(e), NG, 64), np.int64)
        for g in range(NG):     # a tensor of pages per group of T translations, or one tensor with the groups side by side
            im = img[g if len(img) == NG else 0].a
            assert (im.ndim == 4) == bool(shift)
            if shift:           # tiles [n, NC, 32, 32 S]: tile (n, chunk, a) is page a of the chunk, four 16 x 16 faces
                S = im.shape[3] // 32   # pages per chunk in the tensor: group g reads 2 T + 1 from page g GS on
                GS = S // NG if len(img) < NG else 0
                im = im.reshape(-1, NC, 2, 16, S, 2, 16).transpose(0, 1, 4, 2, 5, 3, 6).reshape(-1, NC, S, 1024)
                if half:        # re pages of every group (TL each), im pages, then g: the reader's order back
                    TL = (S - 1) // (2 * NG)
                    pair = np.stack([im[:, :, g * TL:g * TL + T], im[:, :, (NG + g) * TL:(NG + g) * TL + T]], 3)
                    im = np.concatenate([im[:, :, -1:], pair.reshape(-1, NC, 2 * T, 1024)], 2)
                else:
                    im = im[:, :, g * GS:g * GS + 2 * T + 1]
            im = im.reshape(-1, NC, 2 * T + 1, 1024)
            assert fold and (part.max() == len(im) - 1 or shift and part.max() < len(im)) and (np.diff(part) >= 0).all()
            gr = ref.reshape(2, len(e), NC, 1024) * im[part, :, 0][None]            # g ref [2, O, NC, 1024]
            a = im[part, :, 1:].reshape(len(e), NC, T, 2, 1024)
            if shells is not None:
                lm, SP = shells
                lane = ((gr.transpose(1, 2, 0, 3)[:, :, None] - a) ** 2).sum((1, 3))    # [O, T, 1024]
                if shell_f32:
                    if g == 0:
                        us = np.zeros((len(e), NG, T, SP), np.uint32)
                    tot = np.zeros((len(e), T), np.uint64)
                    for s in range(SP - 3):
                        v = np.round(lane[:, :, lm.a[0] == s].sum(-1) * 2.0 ** 40).astype(np.uint64)
                        tot += v
                        us[:, g, :, s] = (v.astype(np.float64) * 2.0 ** -40).astype(np.float32).view(np.uint32)
                    us[:, g, :, SP - 3] = (tot & 0xffffffff).astype(np.uint32)
                    us[:, g, :, SP - 2] = (tot >> 32).astype(np.uint32)
                else:
                    if g == 0:
                        us = np.zeros((len(e), NG, T, 2 * SP), np.uint32)
                    for s in range(SP - 1):
                        v = np.round(lane[:, :, lm.a[0] == s].sum(-1) * 2.0 ** 40).astype(np.uint64)
                        us[:, g, :, 2 * s] = (v & 0xffffffff).astype(np.uint32)
                        us[:, g, :, 2 * s + 1] = (v >> 32).astype(np.uint32)
                continue
            d2 = ((gr.transpose(1, 2, 0, 3)[:, :, None] - a) ** 2).sum((1, 3, 4))   # [O, T]
            units = np.round(d2 * 2.0 ** 40).astype(np.int64)
            u[:, g, 0:2 * T:2], u[:, g, 1:2 * T:2] = units & 0xffffffff, units >> 32
        programs.append((part.max() + 1, NG))
        return T_(us.reshape(len(e) * NG * T, SP if shell_f32 else 2 * SP)) if shells is not None else T_(u.reshape(len(e), -1))
    T_ = T
    monkeypatch.setattr(rs, "proj_rot", proj_rot)
    rng = np.random.default_rng(9)
    x, y = (np.arange(P) % 40).astype(np.float32), (np.arange(P) // 40 - 18).astype(np.float32)
    for N, free in ((6, 1 << 40), (6, 2 * 2 * 33 * 4096 * 2), (1, 1 << 40)):
        r = Resident(None)
        r.free, r.pf, r.geom, r.tab = free * (8 if shift else 1), 2, None, None     # the chip pages take 8x the budget
        r.set_pixels("k", x, y)
        on = np.array([8, 240, 31, 64, 9, 100])[:N]
        nt = np.array([4, 21, 16, 1, 40, 8])[:N]
        eul = rng.uniform(-1, 1, (int(on.sum()), 9)).astype(np.float32)
        xr, xi = rng.standard_normal((2, N, P)).astype(np.float32)
        w = rng.uniform(0.5, 2, (N, P)).astype(np.float32)
        pn = np.repeat(np.arange(N), nt)
        tx, ty = (rng.uniform(-0.2, 0.2, (2, len(pn)))).astype(np.float32)
        programs.clear()
        got = r.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y)
        # (particles, page groups) per program. On the chip most orientations need 2 groups (nt 21 and 40 carry 249
        # of 452), so one program projects all six particles for 32 translations and the last 8 go alone.
        big = free == 1 << 40
        assert programs == ([(1, 1)] if N == 1 else ([(6, 2), (1, 1)] if big else [(1, 2)] * 6 + [(1, 1)]) if shift
                            else [(k, 1) for k in ([6, 2, 1] if big else [2, 2, 2, 2, 1])])
        if shift:   # TT_RELION_OVERLAP: the host operands made ahead give the same bits
            pre = r.prep_own("k", xr, xi, w, x, y)
            assert pre is not None and r.prep_own("other", xr, xi, w, x, y) is None
            again = r.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y, pre=pre)
            assert all((u == v).all() for u, v in zip(got, again))
        e0, r0 = np.concatenate([[0], np.cumsum(on)]), np.concatenate([[0], np.cumsum(nt)])
        for i in range(N):
            pr, pi = proj(eul[e0[i]:e0[i + 1]].astype(np.float64), x.astype(np.float64), y.astype(np.float64))
            ph = tx[r0[i]:r0[i + 1], None].astype(np.float64) * x + ty[r0[i]:r0[i + 1], None].astype(np.float64) * y
            sx = (xr[i] + 1j * xi[i]) * np.exp(1j * ph)
            d = (w[i] * np.abs(sx[:, None] - (pr + 1j * pi)[None]) ** 2).sum(-1)        # [T, on]
            assert got[i].shape == d.shape
            assert np.abs(got[i] - d).max() < 2e-6 * np.abs(d).max(), (N, i, np.abs(got[i] - d).max())
        if shift and big and N == 6:    # shells + zero mask on both standard and PAGE_HALF layouts
            S = 6
            ires = (np.arange(P) % S).astype(np.int64)
            out_s, rows_s = r.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y, ires=ires, shells=S)
            for i in range(N):
                # last slot (nt[i]) is the zero image: sum_p w |ref|^2 per shell
                pr, pi = proj(eul[e0[i]:e0[i + 1]].astype(np.float64), x.astype(np.float64), y.astype(np.float64))
                ref2 = w[i] * (pr * pr + pi * pi)
                want0 = np.stack([ref2[:, ires == s].sum(-1) for s in range(S)], -1)
                assert np.abs(rows_s[i][:, nt[i]] - want0).max() < 2e-6 * np.abs(want0).max(), (shift, i)
                assert np.abs(rows_s[i][:, :nt[i]].sum(-1).T - out_s[i]).max() < 1e-5 * np.abs(out_s[i]).max(), (shift, i)


def test_own_block_from_the_rows_in_use_has_the_bits_of_the_whole_block():
    """The own form balances a program's image block on the rows in use. The block, its balance and its row
    exponents are those of the block built whole (zero rows included), also when a padded program repeats a
    particle and when a column or a row is all zero."""
    from tt_relion.resident import _amax, _exp
    rng = np.random.default_rng(7)
    K, rr, nt = 4096, 32, np.array([9, 1, 32, 5])
    idx = np.array([0, 1, 2, 3, 0, 0, 0, 0])            # a program of 8 padded with its first particle
    r0 = np.concatenate([[0], np.cumsum(nt)])
    src = (rng.standard_normal((int(nt.sum()), K)) * np.exp2(rng.integers(-20, 20, K))).astype(np.float32)
    src[:, 100:140] = 0
    src[r0[1]] = 0
    mbx = np.exp2(rng.integers(-30, 30, K).astype(np.float64)) * (rng.uniform(size=K) > 0.1)
    A = np.zeros((len(idx), rr, K), np.float32)
    for j, i in enumerate(idx):
        A[j, :nt[i]] = src[r0[i]:r0[i + 1]]
    A = A.reshape(-1, K)
    ma = _amax(A, 0)
    ok = (ma > 0) & (mbx > 0)
    e = np.where(ok, np.round(0.5 * (np.log2(np.where(ok, mbx, 1)) - np.log2(np.where(ok, ma, 1)))), 0).astype(int)
    A *= (np.ldexp(1.0, e) * (mbx > 0)).astype(np.float32)
    ea = _exp(_amax(A, 1))
    take = np.concatenate([np.arange(r0[i], r0[i + 1]) for i in idx])
    at = np.concatenate([j * rr + np.arange(nt[i]) for j, i in enumerate(idx)])
    keep = src.copy()
    A_, e_, ea_ = Resident._own_block(src, take, at, len(idx) * rr, mbx)
    assert np.array_equal(src, keep)
    assert np.array_equal(A_.view(np.uint32), A.view(np.uint32)) and np.array_equal(e_, e) and np.array_equal(ea_, ea)
    assert ea_.dtype == ea.dtype and A_.dtype == A.dtype and A_.flags.c_contiguous


def test_operand_runs_and_threads_give_the_same_bits(monkeypatch):
    import tt_relion.resident as rs
    rng = np.random.default_rng(11)
    P, N, T = 1300, 9, 37                       # 333 rows: three runs of 128
    x, y = (np.arange(P) % 26).astype(np.float32), (np.arange(P) // 26 - 25).astype(np.float32)
    r = Resident(None)
    r.P, r.NC = P, 2
    r.K = 4096
    xr, xi = rng.standard_normal((2, N, P)).astype(np.float32)
    w = rng.uniform(0.5, 2, (N, P)).astype(np.float32)
    pn = np.repeat(np.arange(N), T)
    tx, ty = rng.uniform(-0.2, 0.2, (2, N * T)).astype(np.float32)
    got = {}
    for k in (1, 4):
        monkeypatch.setattr(rs, "OPT", k)
        got[k] = r._operands(xr, xi, w, tx, ty, pn, x, y)
    assert all(np.array_equal(a, b) for a, b in zip(got[1], got[4]))
    ph = tx[:, None].astype(np.float64) * x + ty[:, None].astype(np.float64) * y
    z = ((xr + 1j * xi) * w.astype(np.float64))[pn] * np.exp(1j * ph)
    A = got[4][0].reshape(N * T, 2, 2, 1024)
    assert np.allclose(A[:, 0, 0], z.real[:, :1024], rtol=1e-6, atol=1e-6)      # the direct form, phase not separated
    assert np.allclose(A[:, 1, 1, :P - 1024], z.imag[:, 1024:], rtol=1e-6, atol=1e-6)


def test_chip_shift_makes_the_rows_of_the_host_form(monkeypatch):
    """Resident._shift with fp32 numpy standing in for the chip's eltwise ops: the rows it makes are _operands'
    rows at the device rows of _layout, every row stays under its particle's bound, and the turn count is exact."""
    import tt_relion.resident as rs
    f32 = lambda f: (lambda *a: f(*(np.float32(v) if np.isscalar(v) else v for v in a)).astype(np.float32))  # noqa: E731
    seen = {}

    def rnd(u):
        seen["u"] = u
        return np.rint(u)
    fake = types.SimpleNamespace(TILE_LAYOUT=0, ROW_MAJOR_LAYOUT=1, Tensor=object, deallocate=lambda t: None,
                                 multiply=f32(np.multiply), add=f32(np.add), subtract=f32(np.subtract), round=rnd,
                                 cos=f32(np.cos), sin=f32(np.sin), concat=lambda ts, dim: np.concatenate(ts, dim))
    monkeypatch.setattr(rs, "ttnn", fake)
    rng = np.random.default_rng(1)
    N, P = 21, 3000
    nt = rng.integers(20, 40, N)
    pn = np.repeat(np.arange(N), nt)
    xr, xi = (rng.normal(size=(2, N, P)) * 50).astype(np.float32)
    w = rng.uniform(0, 1, (N, P)).astype(np.float32)
    tx, ty = rng.uniform(-0.17, 0.17, (2, len(pn))).astype(np.float32)
    x, y = rng.integers(0, 91, P).astype(np.float32), rng.integers(-90, 91, P).astype(np.float32)
    r = Resident(None)
    r._put = lambda v, layout=None: np.ascontiguousarray(v, np.float32)
    r.P, r.NC, r.pkey = P, -(-P // 1024), "k"
    r.K = r.NC * 2048
    dr, sel, nb, rows = r._layout(pn, N)
    assert np.array_equal(sel[dr % nb], pn) and N < len(sel) <= nb and 4 * nb <= rows      # two norm rows a particle
    U, V, M, A2, nx = r._shift_operands(xr, xi, w, x, y, sel)
    A = r._shift(U, V, tx, ty, dr, nb, rows)
    A0, A20, nx0 = r._operands(xr, xi, w, tx, ty, pn, x, y, dr, sel, rows)
    assert A.shape == A0.shape == (rows, r.K)
    assert np.array_equal(A2, A20) and np.allclose(nx, nx0, rtol=1e-14, atol=0)
    assert np.abs(A[dr].astype(np.float64) - A0[dr]).max() < 1e-6 * np.abs(A0).max()
    assert np.sqrt(((A[dr].astype(np.float64) - A0[dr]) ** 2).mean() / (A0[dr].astype(np.float64) ** 2).mean()) < 2e-7
    assert (np.abs(A).reshape(rows // nb, nb, -1)[:, :len(sel)].max(2) <= M.max(1) * (1 + 1e-5)).all()
    # the turn count of every row and pixel is exact in fp32: its float64 recomputation has the same bits
    tp = 2 * np.pi
    q = 2.0 ** (23 - int(np.ceil(np.log2((np.abs(tx).max() * 90.0 + np.abs(ty).max() * 90.0) / tp + 1))))
    a, b = np.rint(tx.astype(np.float64) / tp * q) / q, np.rint(ty.astype(np.float64) / tp * q) / q
    u64 = a[:, None] * r._kchip(x[None], x[None]).astype(np.float64) + b[:, None] * r._kchip(y[None], y[None])
    assert np.array_equal(seen["u"][dr].astype(np.float64), u64)
    # a pixel set with a fractional coordinate keeps the host form
    r.pkey = "frac"
    assert r._shift_operands(xr, xi, w, x + 0.5, y, sel) is None


def test_wavg_shells_folds_lanes_into_the_pixel_sums(monkeypatch):
    """wavg_shells against the per-pixel sums in float64, with the kernel's contract done in numpy: row (o, t) of
    the output = per lane, sum over the chunks of |g ref_o - A_t|^2."""
    import torch
    import ttnn
    import tt_relion.resident as res
    rng = np.random.default_rng(2)
    P, shells, N = 2600, 12, 4
    x, y = rng.integers(0, 30, P).astype(np.float32), rng.integers(-30, 30, P).astype(np.float32)
    ires = rng.integers(-1, shells, P)
    ires[rng.random(P) < 0.6] = shells - 1            # one shell wider than a lane has chunks
    on = np.array([4, 1, 6, 5])
    nts = [3, 17, 1, 9]                               # 17: more than one program holds
    eul = rng.normal(size=(on.sum(), 9)).astype(np.float32) * 0.1
    w = [rng.uniform(0, 1, (on[i], nts[i])) * (rng.random((on[i], nts[i])) < 0.6) for i in range(N)]
    tx, ty = [rng.normal(size=t) * 0.05 for t in nts], [rng.normal(size=t) * 0.05 for t in nts]
    xr, xi = rng.normal(size=(2, N, P)).astype(np.float32)
    g = rng.uniform(0.2, 1, (N, P)).astype(np.float32)
    ref = lambda rot, px, py: np.cos(np.outer(rot[:, 0], px) + np.outer(rot[:, 1], py)) + 1j * np.sin(np.outer(rot[:, 2], px) + np.outer(rot[:, 4], py))  # noqa: E731

    rows = []

    def kernel(tab, pix, rot, geom, img=None, T=0, fold=False):
        NC = len(pix) // 2
        img = img.reshape(-1, NC, 2 * T + 1, 1024).astype(np.float64)
        out = np.zeros((len(rot), T, 1024))
        rows.append(len(rot) * T)
        for o in range(len(rot)):
            for c in range(NC):
                pad = pix[2 * c] > 1000
                p = np.where(pad, 0, ref(rot[o:o + 1], pix[2 * c], pix[2 * c + 1])[0])
                tiles = img[int(rot[o, 6]), c]
                for t in range(T):
                    out[o, t] += np.abs(tiles[0] * p - (tiles[1 + 2 * t] + 1j * tiles[2 + 2 * t])) ** 2
        return out.reshape(-1, 1024)

    monkeypatch.setattr(res, "proj_rot", kernel)
    monkeypatch.setattr(ttnn, "to_torch", torch.from_numpy, raising=False)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None, raising=False)
    r = Resident(None)
    r._put = lambda a, layout=None: np.ascontiguousarray(a, np.float32)
    r.tab, r.geom, r.pf, r.free = None, {}, 1.0, 1 << 30
    got = r.wavg_shells("k", x, y, ires, shells, eul, on, w, xr, xi, g, tx, ty)
    assert sum(rows) == sum(o * (t + 1) for o, t in zip(on, nts))        # each particle against its own images only
    e0 = np.r_[0, np.cumsum(on)]
    rot = np.zeros((on.sum(), 8), np.float32)
    rot[:, :6] = eul[:, [0, 1, 3, 4, 6, 7]]
    keep = ires > -1
    for i in range(N):
        R = ref(rot[e0[i]:e0[i + 1]], x, y) * g[i]                                                # [on, P]
        SX = np.exp(1j * (np.outer(tx[i], x) + np.outer(ty[i], y))) * (xr[i] + 1j * xi[i])        # [T, P]
        parts = np.einsum("ot,otp->p", w[i], np.abs(R[:, None] - SX[None]) ** 2)
        XA = np.einsum("ot,otp->p", w[i], (R[:, None] * np.conj(SX[None])).real)
        AA = w[i].sum(1) @ np.abs(R) ** 2
        for name, a, b in zip(("parts", "XA", "AA"), got[i], (parts, XA, AA)):
            b = np.bincount(ires[keep], b[keep], shells)
            assert np.abs(a - b).max() < 1e-5 * np.abs(b).max(), (i, name)


def test_sync_sleep_predicts_from_recent_runs(monkeypatch):
    """The sleep before a device wait is SYNC_SLEEP x the shortest of the phase's last SYNC_RECENT runs (0: the
    shortest ever), per unit, and a shape's first run (its program build) predicts nothing."""
    from tt_relion import resident as R
    now, slept = [0.0], []
    monkeypatch.setattr(R.time, "time", lambda: now[0])
    monkeypatch.setattr(R.time, "sleep", lambda d: (slept.append(d), now.__setitem__(0, now[0] + d)))
    monkeypatch.setattr(R, "SYNC_SLEEP", 0.5)
    for recent, want in ((0, [0.05, 0.05, 0.05]), (2, [0.05, 0.05, 0.10])):
        monkeypatch.setattr(R, "SYNC_RECENT", recent)
        r, dev = Resident.__new__(Resident), [0.0]
        r.dev, r.pred, r.c = None, {}, dict(proj_s=0.0, slept_s=0.0)
        monkeypatch.setattr(R.ttnn, "synchronize_device", lambda d: now.__setitem__(0, max(now[0], dev[0])), raising=False)
        del slept[:]
        for per, unit in ((1, 0.9), (2, 0.1), (1, 0.2), (1, 0.2), (1, 0.2)):      # build, a fast run, three slow ones
            t0 = now[0]
            dev[0] = t0 + unit * per
            assert r._mark("proj_s", t0, ("k",), per) == dev[0]
        assert np.allclose(slept, want) and np.isclose(r.c["slept_s"], sum(want))
    # A late compile outlier (>=1.5 s) does not poison pred, and an overshoot decays pred by 0.98x.
    monkeypatch.setattr(R, "SYNC_RECENT", 0)
    r, dev = Resident.__new__(Resident), [0.0]
    r.dev, r.pred, r.c = None, {}, dict(proj_s=0.0, slept_s=0.0)
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda d: now.__setitem__(0, max(now[0], dev[0])), raising=False)
    del slept[:]
    for per, unit in ((1, 5.0), (1, 8.0), (1, 0.2), (1, 0.01)):
        t0 = now[0]
        dev[0] = t0 + unit * per
        r._mark("proj_s", t0, ("k",), per)
    assert np.allclose(slept, [0.1]) and np.isclose(r.pred[("proj_s", "k")][0], 0.196)


def test_prior_call_left_pending_cuts_its_window_on_readback(monkeypatch):
    """d2_own(prior=, defer_rpc=): the pass may stay pending (PIPE_RPC); its blocks land in a buffer of the call and the
    candidates handed to the server's callback equal the window cut of the same blocks done inline."""
    from tt_relion import resident as R
    monkeypatch.setattr(R, "OWN_DIRECT", 1)
    monkeypatch.setattr(R, "OWN_FOLD", 1)
    rng = np.random.default_rng(3)
    on, nt = np.array([5, 3, 7]), np.array([2, 4, 1])
    pn = np.repeat(np.arange(3), nt)
    blocks = [rng.uniform(0, 50, (t, o)).astype(np.float32) for t, o in zip(nt, on)]
    prior = (rng.uniform(0, 5, on.sum()), rng.uniform(0, 5, nt.sum()), 30.0)
    r = Resident.__new__(Resident)
    r.dev, r.c = None, {}
    want = r._own_window_cut(blocks, *prior[:2], on, nt, prior[2])
    left = []

    def direct(eul, on_, nt_, r0, e0, xr, xi, w, tx, ty, pn_, x, y, t0, pre=None, out_d2=None, defer_rpc=None):
        if out_d2 is None:
            return [b.copy() for b in blocks]
        if defer_rpc is not None and defer_rpc[0]():
            left.append((out_d2, defer_rpc[1]))
            return R.DEFERRED_RPC
        out_d2[:] = np.concatenate([b.ravel() for b in blocks])
        return None
    r._d2_own_direct = direct
    args = (np.zeros((on.sum(), 9)), on, np.zeros((3, 4)), None, None, None, None, pn, None, None)
    eq = lambda a, b: all(np.array_equal(u, v) for u, v in zip(a, b))  # noqa: E731
    assert eq(r.d2_own(*args, prior=prior), want)
    assert eq(r.d2_own(*args, prior=prior, defer_rpc=(lambda: False, None)), want)
    got = []
    assert r.d2_own(*args, prior=prior, defer_rpc=(lambda: True, got.append)) is R.DEFERRED_RPC and not got
    buf, done = left.pop()
    buf[:] = np.concatenate([b.ravel() for b in blocks])     # the readback, at flush_pending
    done()
    assert len(got) == 1 and eq(got[0], want)


def test_overlap_hook_runs_before_a_spin_wait(monkeypatch):
    """With SYNC_SLEEP 0 there is nothing to sleep, but the next request's operands (the hook) are still made while
    the chip runs a keyed phase, never at an unkeyed wait; nothing is slept."""
    from tt_relion import resident as R
    monkeypatch.setattr(R, "SYNC_SLEEP", 0.0)
    calls = []
    monkeypatch.setattr(R.ttnn, "synchronize_device", lambda d: calls.append("sync"), raising=False)
    r = Resident.__new__(Resident)
    r.dev, r.pred, r.c = None, {}, dict(proj_s=0.0, read_s=0.0, slept_s=0.0)
    r.hook = lambda: calls.append("hook")
    r._mark("proj_s", R.time.time(), ("k",))
    r._mark("read_s", R.time.time())
    assert calls == ["hook", "sync", "sync"] and r.c["slept_s"] == 0.0 and "ahead_s" in r.c


@pytest.mark.parametrize("shift", [False, True])
def test_d2_operands_made_ahead_on_another_pixel_set_are_the_call_own(monkeypatch, shift):
    """TT_RELION_OVERLAP: prep_d2 makes a coarse call's host operands while another pixel set is current; they equal
    what the call makes itself with its own set current, and the current set is back afterwards."""
    import tt_relion.resident as rs
    monkeypatch.setattr(rs.ttnn, "from_torch", lambda t, **k: t.numpy(), raising=False)
    monkeypatch.setattr(rs.ttnn, "float32", None, raising=False)
    monkeypatch.setattr(rs, "SHIFT", shift)
    rng = np.random.default_rng(5)
    r = Resident(None)
    sets = {}
    for k, P in (("coarse", 285), ("fine", 1500)):
        x, y = (np.arange(P) % 40).astype(np.float32), (np.arange(P) // 40 - 18).astype(np.float32)
        r.set_pixels(k, x, y)
        r._turns_ok(x, y)
        sets[k] = x, y
    x, y = sets["coarse"]
    N, P = 7, 285
    pn = np.repeat(np.arange(N), [3, 9, 1, 4, 4, 2, 8])
    xr, xi = rng.standard_normal((2, N, P)).astype(np.float32)
    w = rng.uniform(0.5, 2, (N, P)).astype(np.float32)
    tx, ty = rng.uniform(-3, 3, (2, len(pn))).round().astype(np.float32)
    assert r.pkey == "fine"
    pre = r.prep_d2("coarse", xr, xi, w, tx, ty, pn, x, y)
    assert r.pkey == "fine" and r.P == 1500 and r.prep_d2("none", xr, xi, w, tx, ty, pn, x, y) is None
    r.set_pixels("coarse", x, y)
    own = r._d2_operands(xr, xi, w, tx, ty, pn, x, y)
    flat = lambda v: [a for b in v for a in (b if isinstance(b, list) else [b])]  # noqa: E731
    assert (pre[4] is None) == (own[4] is None) == (not shift)
    for a, b in zip(flat(pre), flat(own)):
        assert (a is None and b is None) or np.array_equal(np.asarray(a), np.asarray(b))


def test_prep_own_shells_while_coarse_pixel_set_is_current(monkeypatch):
    """prep_own_shells must not call _turns_ok against a different active pixel set (e.g. coarse P=285)."""
    import tt_relion.resident as rs
    monkeypatch.setattr(rs.ttnn, "from_torch", lambda t, **k: t.numpy(), raising=False)
    monkeypatch.setattr(rs.ttnn, "float32", None, raising=False)
    monkeypatch.setattr(rs, "SHIFT", True)
    monkeypatch.setattr(rs, "OWN_DIRECT", True)
    r = Resident(None)
    P_fine, P_coarse = 1200, 285
    xf, yf = (np.arange(P_fine) % 40).astype(np.float32), (np.arange(P_fine) // 40).astype(np.float32)
    xc, yc = (np.arange(P_coarse) % 20).astype(np.float32), (np.arange(P_coarse) // 20).astype(np.float32)
    r.set_pixels("fine", xf, yf)
    ires = (np.arange(P_fine) % 10).astype(np.int64)
    pix, slot, NC, _ = r._lane_layout("fine", ires, 10)
    lx = np.zeros(NC * 1024, np.float32)
    ly = np.zeros(NC * 1024, np.float32)
    lx[slot], ly[slot] = xf[pix], yf[pix]
    r._lane_xy["fine"] = (lx, ly, lx, ly, pix.astype(np.int32),
                          rs.slot_to_dst_rm(slot) if rs.PAGE_KERN else rs.slot_to_dst_flat(slot), NC)
    r.set_pixels(("lanes", "fine"), lx, ly)
    r.phase[("lanes", "fine")] = (None, None, 40.0, 40.0)
    # Switch active pixel set to coarse (NOT in r.phase) - previously crashed in _turns_ok with broadcast error.
    r.set_pixels("coarse", xc, yc)
    assert "coarse" not in r.phase
    rng = np.random.default_rng(7)
    xr, xi = rng.standard_normal((2, 4, P_fine)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, (4, P_fine)).astype(np.float32)
    pre = r.prep_own_shells("fine", xr, xi, w, xf, yf, ires, 10)
    assert pre is not None
    assert r.pkey == "coarse" and "coarse" not in r.phase
    assert r.prep_own_shells("fine", xr, xi, w, xc, yc, ires, 10) is None


def test_layout_hifi4_keeps_coarse_batches_on_chip_shift():
    """For COARSE_HIFI4=1, N=22..32 x T=21 must pick nb=32, rows=672 (4*nb <= rows) instead of S=1, nb=512."""
    for N in (22, 23, 24, 32):
        pn = np.repeat(np.arange(N, dtype=np.int64), 21)
        dr, sel, nb, rows = Resident._layout(pn, N, hifi4=1)
        assert nb == 32 and rows == 672 and 4 * nb <= rows
        assert len(sel) == N and rows % nb == 0 and rows % 32 == 0
        assert len(set(dr.tolist())) == len(pn) and int(dr.max()) < rows
        assert (sel[dr % nb] == pn).all()
    # Ozaki (hifi4=0) layout is unchanged (rows multiple of 512).
    pn24 = np.repeat(np.arange(24, dtype=np.int64), 21)
    _, _, nb0, rows0 = Resident._layout(pn24, 24, hifi4=0)
    assert rows0 == 512 and nb0 == 512
    # tight_rows=True (d2_multi2d) uses {256, 384, 512} buckets divisible by nb and 64.
    for N, want_rows in ((1, 256), (8, 256), (12, 384), (16, 384), (24, 512)):
        pn = np.repeat(np.arange(N, dtype=np.int64), 21)
        dr, sel, nb, rows = Resident._layout(pn, N, hifi4=0, tight_rows=True)
        assert rows == want_rows and rows % nb == 0 and rows % 64 == 0
        assert len(set(dr.tolist())) == len(pn) and int(dr.max()) < rows
        assert (sel[dr % nb] == pn).all()


def test_shift_operands_need_m_false_hypot_matches_true(monkeypatch):
    """Recomputing M0 = np.hypot(U0, V0) when prep_d2 skipped M0 must match need_m=True bit-for-bit."""
    import tt_relion.resident as rs
    monkeypatch.setattr(rs.ttnn, "from_torch", lambda t, **k: t.numpy(), raising=False)
    monkeypatch.setattr(rs.ttnn, "float32", None, raising=False)
    r = Resident(None)
    rng = np.random.default_rng(7)
    N, P = 4, 285
    xr = rng.standard_normal((N, P)).astype(np.float32)
    xi = rng.standard_normal((N, P)).astype(np.float32)
    w = np.abs(rng.standard_normal((N, P))).astype(np.float32)
    x = np.arange(P, dtype=np.float32)
    y = np.zeros(P, dtype=np.float32)
    r.set_pixels("coarse", x, y)
    r.phase["coarse"] = (None, None, float(P), 0.0)
    sel = np.arange(N, dtype=np.int64)
    u1, v1, m1, a21, nx1 = r._shift_operands(xr, xi, w, x, y, sel, need_m=True)
    u0, v0, m0, a20, nx0 = r._shift_operands(xr, xi, w, x, y, sel, need_m=False)
    assert m0 is None
    assert np.array_equal(np.hypot(u0, v0), m1)
    assert np.array_equal(u0, u1) and np.array_equal(v0, v1)
    assert np.array_equal(a20, a21) and np.array_equal(nx0, nx1)


def test_d2_multi2d_cache_hit_and_isolation(monkeypatch):
    """Resident.d2_multi2d caches multi-class refs separately from self.refs and hits without mdls."""
    import tt_cryo.refine.resident as rs
    monkeypatch.setattr(rs.ttnn, "from_torch", lambda t, **k: t.numpy(), raising=False)
    monkeypatch.setattr(rs.ttnn, "multiply", lambda a, b: a * b, raising=False)
    monkeypatch.setattr(rs.ttnn, "deallocate", lambda t: None, raising=False)
    monkeypatch.setattr(rs.ttnn, "float32", None, raising=False)

    r = Resident(None)
    rng = np.random.default_rng(19)
    box, pf, K, O_psi, N, T = 16, 2, 4, 6, 2, 3
    mdlX, mdlY = box // 2 * pf + 1, box * pf
    mdlInitY = -(mdlY // 2)
    maxR = box // 2 - 2
    maxR2 = maxR * maxR * pf * pf
    imgX, imgY = box // 2 + 1, box
    P = imgX * imgY
    pix = np.arange(P)
    x = (pix % imgX).astype(np.float32)
    yi = pix // imgX
    y = np.where(yi > maxR, yi - imgY, yi).astype(np.float32)
    r.set_pixels("p2d", x, y)
    r.refs, r.bal, r.ref_key = ["sentinel"], ("b",), "single_ref"

    mdls = rng.standard_normal((K, mdlY * mdlX, 2)).astype(np.float32)
    psis = np.linspace(0, 2 * np.pi, O_psi, endpoint=False)
    e0 = np.zeros((O_psi, 9), dtype=np.float32)
    e0[:, 0], e0[:, 1], e0[:, 3], e0[:, 4], e0[:, 8] = np.cos(psis), np.sin(psis), -np.sin(psis), np.cos(psis), 1.0
    eul = np.concatenate([e0] * K, axis=0)
    cls_counts = [O_psi] * K
    xr = rng.standard_normal((N, P)).astype(np.float32)
    xi = rng.standard_normal((N, P)).astype(np.float32)
    w = np.abs(rng.standard_normal((N, P))).astype(np.float32) + 0.1
    tx = rng.uniform(-0.1, 0.1, N * T).astype(np.float32)
    ty = rng.uniform(-0.1, 0.1, N * T).astype(np.float32)
    pn = np.repeat(np.arange(N, dtype=np.int64), T)

    bal_calls = [0]
    d2_calls = []

    def fake_balance(refs, ma, ma2, n, n2, hifi4=0):
        bal_calls[0] += 1
        return (np.ones(r.K, np.float32), np.ones(r.K, np.float32))

    def fake_d2(e, *args, ref_key=None, out=None, pre=None, **kw):
        d2_calls.append((ref_key, r.ref_key, pre is not None, len(r.refs), out.shape))
        out[:] = 42.0
        return out

    monkeypatch.setattr(r, "_balance", fake_balance)
    monkeypatch.setattr(r, "d2", fake_d2)

    assert not r.has_multi2d("k_iter1")
    out1 = r.d2_multi2d("k_iter1", mdls, eul, cls_counts, mdlX, mdlY, mdlInitY, maxR2, float(pf),
                        xr, xi, w, tx, ty, pn, x, y)
    assert out1.shape == (N * T, K * O_psi) and (out1 == 42.0).all()
    assert bal_calls[0] == 1
    assert r.has_multi2d("k_iter1")
    assert r.refs == ["sentinel"] and r.ref_key == "single_ref"

    # Second call with same ref_key and mdls=None hits cache without re-projecting or re-balancing.
    out2 = r.d2_multi2d("k_iter1", None, eul, cls_counts, mdlX, mdlY, mdlInitY, maxR2, float(pf),
                        xr, xi, w, tx, ty, pn, x, y)
    assert out2.shape == (N * T, K * O_psi) and (out2 == 42.0).all()
    assert bal_calls[0] == 1
    assert len(d2_calls) == 2 and d2_calls[0][2] is True and d2_calls[1][2] is False
    assert r.refs == ["sentinel"] and r.ref_key == "single_ref"
    r._drop_multi2d()
    assert not r.has_multi2d("k_iter1")



def test_dense_window_cut_fast_exact_parity():
    """OpenMP branchless float32 dense_window_cut_fast matches exact fp64 reference, including ULP boundaries."""
    from tt_cryo.refine.fast_ops import dense_window_cut_fast

    rng = np.random.default_rng(7)
    N, R = 12, 97
    pn = np.sort(rng.integers(0, N, size=R)).astype(np.int64)
    # Ensure every particle has at least one row.
    pn[:N] = np.arange(N)
    pn.sort()
    dr = rng.permutation(128)[:R].astype(np.int64)
    plt = rng.uniform(0.0, 5.0, size=R).astype(np.float64)
    window = 25.0

    # Two chunks with different padding and an exact boundary ULP value.
    c0 = rng.gamma(2.0, 15.0, size=(128, 320)).astype(np.float32) + 100.0
    c1 = rng.gamma(2.0, 15.0, size=(128, 256)).astype(np.float32) + 100.0
    chunks = [(c0, 0, 300), (c1, 300, 210)]

    # Reference exact fp64 computation.
    full = np.concatenate([c0[dr, :300], c1[dr, :210]], axis=1)
    best_ref = np.full(N, np.inf, dtype=np.float64)
    np.minimum.at(best_ref, pn, 2.0 * full.min(axis=1).astype(np.float64) + plt)
    dl_full = (2.0 * full.astype(np.float64) + plt[:, None]) - best_ref[pn, None]
    mask = dl_full < window
    rr_ref, oo_ref = np.nonzero(mask)
    dl_ref = dl_full[rr_ref, oo_ref].astype(np.float32)

    out = dense_window_cut_fast(chunks, dr, plt, pn, N, window)
    assert out is not None
    rr, oo, dl, best = out
    np.testing.assert_allclose(best, best_ref, rtol=0, atol=0)
    np.testing.assert_array_equal(rr, rr_ref)
    np.testing.assert_array_equal(oo, oo_ref)
    np.testing.assert_array_equal(dl, dl_ref)


def test_on_disk_kernel_paths_exist():
    """On-disk FILE_PATH kernels for proj_rot_fused and d2_assemble exist and are non-empty."""
    from pathlib import Path
    from tt_cryo.refine import d2_assemble
    from tt_cryo.primitives.kdir import kernel_dir; ROT_DIR = kernel_dir("proj_rot")
    from tt_cryo.refine.proj_rot_fused import get_fused_fold_paths, get_fused_fold_sources

    for name in ("reader.cpp", "compute.cpp", "writer.cpp"):
        p = Path(d2_assemble.__file__).resolve().parent / "kernels" / "d2_assemble" / name
        assert p.is_file() and p.stat().st_size > 100

    c_path, w_path = get_fused_fold_paths(ROT_DIR)
    c_src, w_src = get_fused_fold_sources(ROT_DIR)
    assert Path(c_path).read_text() == c_src
    assert Path(w_path).read_text() == w_src


def test_dense_ovf_persists_across_select_model():
    """_dense_ovf persists across select_model() / set_radius() and clears on load_model()."""
    r = Resident(None)
    r._dense_ovf[("m1", 512)] = 2
    r.models["m1"] = dict(tab="tab", geom={"X": 8, "maxR2": 1.0}, pf=1.0, refs=[], bal=None, ref_key=None, nbytes=1024)
    assert r.activate_model("m1", 2.0) is True
    assert r._dense_ovf.get(("m1", 512)) == 2


def test_shift_combine_kernel_paths_exist():
    """On-disk FILE_PATH kernels for shift_combine exist and are non-empty."""
    from pathlib import Path
    from tt_cryo.refine import d2_assemble

    for name in ("reader.cpp", "compute.cpp", "writer.cpp"):
        kp = Path(d2_assemble.__file__).resolve().parent / "kernels" / "shift_combine" / name
        assert kp.is_file() and kp.stat().st_size > 100


def test_2cq_config_and_fallback(monkeypatch):
    """default_num_command_queues, has_multi_cq, and open_device_2cq honor TT_CRYO_NUM_CQS=1 and auto-fallback."""
    from tt_cryo.refine import resident as res_mod

    monkeypatch.delenv("TT_CRYO_NUM_CQS", raising=False)
    assert res_mod.default_num_command_queues() == 2

    monkeypatch.setenv("TT_CRYO_NUM_CQS", "1")
    assert res_mod.default_num_command_queues() == 1
    assert res_mod.has_multi_cq(object()) is False

    monkeypatch.setenv("TT_CRYO_NUM_CQS", "invalid")
    assert res_mod.default_num_command_queues() == 2
    assert res_mod.has_multi_cq(None) is False

    calls = []

    def fake_open_ok(device_id=0, **kw):
        calls.append((device_id, kw))
        return f"dev-{kw.get('num_command_queues', 1)}"

    monkeypatch.setenv("TT_CRYO_NUM_CQS", "2")
    monkeypatch.setattr(res_mod.ttnn, "open_device", fake_open_ok, raising=False)
    d2 = res_mod.open_device_2cq(0)
    assert d2 == "dev-2"
    assert res_mod.has_multi_cq(d2) is True

    calls.clear()

    def fake_open_fallback(device_id=0, **kw):
        calls.append((device_id, kw))
        if kw.get("num_command_queues", 1) >= 2:
            raise RuntimeError("2-CQ unavailable")
        return "dev-1-fallback"

    monkeypatch.setattr(res_mod.ttnn, "open_device", fake_open_fallback, raising=False)
    d1 = res_mod.open_device_2cq(0)
    assert d1 == "dev-1-fallback"
    assert res_mod.has_multi_cq(d1) is False
    assert len(calls) == 2 and calls[0][1] == {"num_command_queues": 2} and calls[1][1] == {}


def test_direct_pages_tG_cache_reuse(monkeypatch):
    """_direct_pages reuses cached tG across translation-group passes and frees immediately when keep_tG=False."""
    from tt_cryo.refine import resident as res_mod

    uploads = []
    freed = []

    def fake_from_torch(t, **kw):
        tok = ("tok", len(uploads), tuple(t.shape))
        uploads.append(tok)
        return tok

    def fake_free(*ts):
        freed.extend(ts)

    def fake_direct_pages(t_xy, tG, t_par, n, NC, W):
        return ("out", tG, n, NC, W)

    monkeypatch.setattr(res_mod, "PAGE_KERN", True)
    monkeypatch.setattr(res_mod, "HALF", True)
    monkeypatch.setattr(res_mod.ttnn, "from_torch", fake_from_torch, raising=False)
    monkeypatch.setattr(res_mod.ttnn, "uint32", "uint32", raising=False)
    monkeypatch.setattr(res_mod, "_free", fake_free)
    monkeypatch.setattr(res_mod, "direct_pages", fake_direct_pages)

    r = Resident(None)
    r.pkey = "k"
    r.P = 8
    r.NC = 1
    r.pages[("k", "xy")] = ["t_xy"]
    r.phase["k"] = (None, None, 10.0, 10.0)

    G = np.zeros((8, 1, 3, 1024), np.float32)
    ids = np.arange(4, dtype=np.int64)
    r0 = np.array([0, 4, 8, 12, 16], dtype=np.int64)
    tx = np.zeros(16, np.float32)
    ty = np.zeros(16, np.float32)
    x = np.arange(8, dtype=np.float32)
    y = np.arange(8, dtype=np.float32)

    cache = {}
    out1 = r._direct_pages(G, 8, ids, r0, 0, tx, ty, x, y, NG=1, zero=True, T_req=2, tG_cache=cache, keep_tG=True)
    assert len(cache) == 1
    assert len(uploads) == 2  # tG + t_par
    assert out1[1] not in freed

    # Second pass with identical (n, ids) reuses cached tG: only t_par is uploaded.
    out2 = r._direct_pages(G, 8, ids, r0, 2, tx, ty, x, y, NG=1, zero=True, T_req=2, tG_cache=cache, keep_tG=False)
    assert out2[1] == out1[1]
    assert len(uploads) == 3  # only t_par uploaded
    assert out1[1] not in freed  # still owned by cache

    # Uncached single-pass call with keep_tG=False frees tG immediately.
    ids2 = np.array([0, 2], dtype=np.int64)
    out3 = r._direct_pages(G, 8, ids2, r0, 0, tx, ty, x, y, NG=1, zero=True, T_req=2, tG_cache=cache, keep_tG=False)
    assert len(cache) == 1
    assert out3[1] in freed


def test_window_cut_idx_fast_bit_exact():
    """window_cut_idx_fast matches np.divmod + row_of + window_cut_fast bit-for-bit across chunks."""
    from tt_cryo.refine.fast_ops import window_cut_fast, window_cut_idx_fast

    rng = np.random.default_rng(42)
    N = 17
    rows = 128
    dr = np.sort(rng.choice(rows, size=73, replace=False)).astype(np.int64)
    row_of = np.full(rows, -1, np.int64)
    row_of[dr] = np.arange(len(dr), dtype=np.int64)
    pn = np.sort(rng.integers(0, N, size=len(dr), dtype=np.int64))
    # Guarantee every particle has at least one row
    for p in range(N):
        pn[p] = p
    pn.sort()
    plt = rng.uniform(-5.0, 5.0, size=len(dr)).astype(np.float64)
    window = 4.5

    O_list = [4096, 4096, 2048]
    o0_list = [0, 4096, 8192]
    idx_list, vv_list = [], []
    rr_ref, oo_ref = [], []
    for O, o0 in zip(O_list, o0_list):
        # Mix unsorted device rows and orientations, guaranteeing every active row appears
        r_dev = np.concatenate([dr, rng.choice(dr, size=3000)])
        c_loc = rng.integers(0, O, size=len(r_dev), dtype=np.int64)
        perm = rng.permutation(len(r_dev))
        r_dev, c_loc = r_dev[perm], c_loc[perm]
        idx = r_dev * O + c_loc
        vv = rng.uniform(0.0, 6.0, size=len(idx)).astype(np.float32)
        idx_list.append(idx)
        vv_list.append(vv)
        r_, c_ = np.divmod(idx, O)
        rr_ref.append(row_of[r_])
        oo_ref.append(c_ + o0)

    got = window_cut_idx_fast(idx_list, vv_list, O_list, o0_list, row_of, rows, plt, pn, N, window)
    ref = window_cut_fast(rr_ref, oo_ref, vv_list, plt, pn, N, window)
    assert got is not None and ref is not None
    for g, r in zip(got, ref):
        assert np.array_equal(g, r)


def test_d2_own_direct_2cq_pipeline_bit_exact(monkeypatch):
    """2-CQ D2H overlap in _d2_own_direct matches 1-CQ bit-for-bit across multi-s0 passes and frees all tensors."""
    from tt_cryo.refine import resident as res_mod

    rng = np.random.default_rng(7)
    N, P = 4, 16
    on = np.array([3, 2, 4, 2], dtype=np.int64)
    nt = np.array([7, 5, 7, 3], dtype=np.int64)  # T_MAX=2, GROUPS=2 -> NG*T_MAX=4 -> 2 s0 passes
    pn = np.repeat(np.arange(N, dtype=np.int64), nt)
    r0 = np.concatenate([[0], np.cumsum(nt)])
    e0 = np.concatenate([[0], np.cumsum(on)])
    eul = rng.normal(size=(int(on.sum()), 9)).astype(np.float32)
    xr = rng.normal(size=(N, P)).astype(np.float32)
    xi = rng.normal(size=(N, P)).astype(np.float32)
    w = rng.uniform(0.1, 1.0, size=(N, P)).astype(np.float32)
    tx = rng.normal(size=int(nt.sum())).astype(np.float32) * 0.05
    ty = rng.normal(size=int(nt.sum())).astype(np.float32) * 0.05
    x = np.arange(P, dtype=np.float32)
    y = np.arange(P, dtype=np.float32)

    class _FakeTensor:
        def __init__(self, arr):
            self.arr = arr
            self.freed = False

        def cpu(self, blocking=False, cq_id=1):
            return _FakeTensor(self.arr.copy())

    def _run(multi_cq):
        events = []
        created = []

        def fake_put(arr, layout=None, cq=0):
            t = _FakeTensor(np.array(arr, copy=True))
            created.append(t)
            return t

        def fake_direct_pages(self_r, G, n, ids, r0_, s0_, tx_, ty_, x_, y_, NG=1, zero=False, T_req=None,
                              tG_cache=None, keep_tG=False):
            t = _FakeTensor(np.array([s0_, NG, T_req or 2], dtype=np.int64))
            created.append(t)
            return t

        def fake_proj_rot(tab, pix, t_rot, geom, img=None, T=2, fold=False, groups=1, **kw):
            events.append(("proj_rot", int(img[0].arr[0]), len(t_rot.arr)))
            # Deterministic uint32 FOLD=1 output [n_oi, NG, 64]
            n_oi = len(t_rot.arr)
            s0_val = int(img[0].arr[0])
            u32 = np.zeros((n_oi, groups, 64), dtype=np.uint32)
            for oi_i in range(n_oi):
                for g_i in range(groups):
                    for t_i in range(T):
                        val_u64 = int((oi_i + 1 + s0_val * 10 + g_i * 3 + t_i) * (1 << 36))
                        u32[oi_i, g_i, 2 * t_i] = val_u64 & 0xFFFFFFFF
                        u32[oi_i, g_i, 2 * t_i + 1] = val_u64 >> 32
            t = _FakeTensor(u32.view(np.float32))
            created.append(t)
            return t

        def fake_to_torch(t):
            return types.SimpleNamespace(numpy=lambda: t.arr)

        def fake_deallocate(t):
            if isinstance(t, _FakeTensor):
                t.freed = True

        def fake_record_event(dev, cq):
            events.append(("record_event", cq))
            return ("ev", cq, len(events))

        def fake_wait_for_event(cq, ev):
            events.append(("wait_for_event", cq))

        def fake_event_sync(ev):
            events.append(("event_sync", ev[1]))

        monkeypatch.setattr(res_mod, "T_MAX", 2)
        monkeypatch.setattr(res_mod, "GROUPS", 2)
        monkeypatch.setattr(res_mod, "WIDE", True)
        monkeypatch.setattr(res_mod, "SHIFT", True)
        monkeypatch.setattr(res_mod, "OWN_FOLD", True)
        monkeypatch.setattr(res_mod, "FAST_FOLD", False)
        monkeypatch.setattr(res_mod, "PIPE_FINE", True)
        monkeypatch.setattr(res_mod, "SUB", False)
        monkeypatch.setattr(res_mod, "proj_rot", fake_proj_rot)
        monkeypatch.setattr(res_mod.ttnn, "to_torch", fake_to_torch, raising=False)
        monkeypatch.setattr(res_mod.ttnn, "deallocate", fake_deallocate, raising=False)
        monkeypatch.setattr(res_mod.ttnn, "synchronize_device", lambda dev: None, raising=False)
        monkeypatch.setattr(res_mod.ttnn, "record_event", fake_record_event, raising=False)
        monkeypatch.setattr(res_mod.ttnn, "wait_for_event", fake_wait_for_event, raising=False)
        monkeypatch.setattr(res_mod.ttnn, "event_synchronize", fake_event_sync, raising=False)

        r = Resident(None)
        r.dev = object()
        r.multi_cq = multi_cq
        r.free = 1 << 34
        r.pkey = "k"
        r.P, r.NC, r.K = P, 1, 2048
        r.tab = "tab"
        r.pix = "pix"
        r.geom = {"maxR2": 100.0}
        r.pf = 1.0
        r._turns_ok = lambda x_, y_: True
        r._put = fake_put
        r._direct_pages = types.MethodType(fake_direct_pages, r)

        out_d2 = np.empty(int((nt * on).sum()), dtype=np.float32)
        res = r._d2_own_direct(eul, on, nt, r0, e0, xr, xi, w, tx, ty, pn, x, y, 0.0, out_d2=out_d2)
        assert res is None
        assert all(t.freed for t in created), "all device tensors must be freed"
        return out_d2, events

    out_1cq, ev_1cq = _run(False)
    out_2cq, ev_2cq = _run(True)
    assert np.array_equal(out_2cq, out_1cq)
    # Verify pass 1 proj_rot is enqueued BEFORE pass 0 event_sync (true 2-CQ overlap).
    proj_idx = [i for i, e in enumerate(ev_2cq) if e[0] == "proj_rot"]
    sync_idx = [i for i, e in enumerate(ev_2cq) if e[0] == "event_sync"]
    assert len(proj_idx) == 2 and len(sync_idx) == 1
    assert proj_idx[1] < sync_idx[0], ev_2cq


def test_client_padded_model_is_the_server_page_layout():
    """relion TT_RELION_MODEL_PAD ships the model plus _model_pad_words zeros; the server then passes that segment
    to the chip as is, so it must equal _model_pages' own layout, and a wrong length falls back to the copy."""
    from tt_cryo.refine import relion, resident
    from tt_cryo.refine.proj_lerp import VP
    assert relion._PAD_VP == VP
    rng = np.random.default_rng(3)
    for X, Y, Z in ((131, 261, 261), (100, 199, 199), (40, 79, 79)):
        nvox = X * Y * Z
        mdl = rng.standard_normal((nvox, 2)).astype(np.float32)
        pad = relion._model_pad_words(["k", X, Y, Z, 0, 0, 0, 1.0, nvox])
        seg = np.concatenate([mdl.reshape(-1), relion._pad_zeros(pad)])
        ref = resident._model_pages(mdl, X, Y).copy()
        got = resident._model_pages(mdl, X, Y, seg)
        assert got.shape == ref.shape and np.array_equal(got, ref)
        assert np.shares_memory(got, seg)
        bad = resident._model_pages(mdl, X, Y, seg[:-2])
        assert np.array_equal(bad, ref) and not np.shares_memory(bad, seg)
    assert relion._model_pad_words(["k", 64, 64, 0, 0, 0, 0, 1.0, 64 * 64]) == 0


def test_set_model_lazy_tab_with_proj_blk16(monkeypatch):
    """When CHIP_TABLE and PROJ_BLK16 are enabled for 3D X>=100, set_model skips eager corner_table
    and keeps pages so _ensure_tab materializes tab only on first non-blk16 use."""
    import tt_cryo.refine.resident as res_mod

    ct_calls = []
    blk_calls = []
    freed = []

    class _FakeDevTensor:
        def __init__(self, tag):
            self.tag = tag

    def fake_alloc(shape, dtype, layout, dev, memcfg):
        return _FakeDevTensor(("tab", tuple(shape)))

    def fake_put(self, arr, layout):
        return _FakeDevTensor(("pages", tuple(arr.shape)))

    def fake_corner_table(pages, tab, X, Y):
        ct_calls.append((pages.tag, tab.tag, X, Y))

    def fake_corner_table_blk16(pages, X, Y, Z):
        blk_calls.append((pages.tag, X, Y, Z))
        return _FakeDevTensor(("tab_blk", X, Y, Z)), (X + 3) // 4, (Y + 3) // 4, (Z + 3) // 4

    monkeypatch.setattr(res_mod, "CHIP_TABLE", True)
    monkeypatch.setattr(res_mod, "PROJ_BLK16", 1)
    monkeypatch.setattr(res_mod, "corner_table", fake_corner_table)
    monkeypatch.setattr(res_mod, "corner_table_blk16", fake_corner_table_blk16)
    monkeypatch.setattr(res_mod.ttnn, "allocate_tensor_on_device", fake_alloc, raising=False)
    monkeypatch.setattr(res_mod.ttnn, "Shape", lambda s: tuple(s), raising=False)
    monkeypatch.setattr(res_mod.ttnn, "float32", "f32", raising=False)
    monkeypatch.setattr(res_mod.ttnn, "ROW_MAJOR_LAYOUT", "RM", raising=False)
    monkeypatch.setattr(res_mod.ttnn, "DRAM_MEMORY_CONFIG", "DRAM", raising=False)
    monkeypatch.setattr(res_mod.ttnn, "synchronize_device", lambda dev: None, raising=False)
    monkeypatch.setattr(res_mod.ttnn, "deallocate", lambda t: freed.append(t.tag), raising=False)

    r = Resident(None)
    r._put = types.MethodType(fake_put, r)
    r._sleep_sync = lambda t0, key: None
    r._dram_free = lambda: 1 << 34

    X, Y, Z = 100, 16, 16
    mdl = np.zeros((X * Y * Z, 2), dtype=np.float32)
    r.set_model("m1", mdl, X, Y, Z, -8, -8, 100.0, 1.0)

    assert len(blk_calls) == 1
    assert len(ct_calls) == 0, "corner_table must not run eagerly when PROJ_BLK16 builds tab_blk"
    assert r.tab is None
    assert r.tab_blk is not None
    assert r.models["m1"]["pages"] is not None
    assert r.models["m1"]["nbytes"] == len(mdl) * 16

    # Materialize lazily on first non-blk16 use.
    tab = r._ensure_tab()
    assert tab is not None and r.tab is tab
    assert len(ct_calls) == 1
    assert r.models["m1"]["pages"] is None
    assert any(tag[0] == "pages" for tag in freed)
    # Second call is an O(1) cache hit.
    assert r._ensure_tab() is tab
    assert len(ct_calls) == 1

    # Evicting a model whose tab was never materialized frees its pages and tab_blk cleanly.
    freed.clear()
    r.set_model("m2", mdl, X, Y, Z, -8, -8, 100.0, 1.0)
    assert r.models["m2"]["pages"] is not None
    r._evict_models(1 << 60)
    assert any(tag[0] == "pages" for tag in freed)
    assert any(tag[0] == "tab_blk" for tag in freed)


def test_proj_rot_blk16_plan_cache(monkeypatch):
    """proj_rot_blk16 caches CBs, TensorAccessorArgs, ComputeConfigDescriptor, and Semaphores across calls."""
    import importlib
    import sys

    counts = {"cb": 0, "acc": 0, "cfg": 0, "sem": 0, "split": 0, "generic_op": 0}

    class _Grid:
        x = 2
        y = 2

    class _Coord:
        def __init__(self, x, y):
            self.x, self.y = x, y

    class _Range:
        def __init__(self, x0, y0, x1, y1):
            self.start = _Coord(x0, y0)
            self.end = _Coord(x1, y1)

    class _RangeSet:
        def __init__(self, ranges):
            self._r = list(ranges)
        def ranges(self):
            return self._r

    class _FakeTensor:
        def __init__(self, shape, dtype="f32", layout="RM", dev=None, addr=1024):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.layout = layout
            self._dev = dev
            self._addr = addr
        def device(self):
            return self._dev
        def buffer_address(self):
            return self._addr

    class _FakeDev:
        def compute_with_storage_grid_size(self):
            return _Grid()

    class _FakeRT:
        def __init__(self):
            self.data = {}
        def __getitem__(self, cx):
            return self.data.setdefault(cx, {})

    def fake_cb(**kw):
        counts["cb"] += 1
        return ("cb", kw)

    class _FakeAcc:
        def __init__(self, t):
            counts["acc"] += 1
        def get_compile_time_args(self):
            return [1]

    class _FakeCfg:
        def __init__(self, **kw):
            counts["cfg"] += 1
            self.unpack_to_dest_mode = None

    def fake_sem(**kw):
        counts["sem"] += 1
        return ("sem", kw)

    def fake_split(g, work, row_major):
        counts["split"] += 1
        ncores = g.x * g.y
        w1 = (work + ncores - 1) // ncores
        w2 = work // ncores
        r_all = _RangeSet([_Range(0, 0, g.x - 1, g.y - 1)])
        return ncores, r_all, r_all, _RangeSet([]), w1, w2

    fake_ttnn = types.SimpleNamespace(
        float32="f32",
        uint32="u32",
        ROW_MAJOR_LAYOUT="RM",
        DRAM_MEMORY_CONFIG="DRAM",
        Shape=lambda s: tuple(s),
        allocate_tensor_on_device=lambda shape, dtype, layout, dev, memcfg: _FakeTensor(shape, dtype, layout, dev, 4096),
        CBFormatDescriptor=lambda **kw: kw,
        CBDescriptor=fake_cb,
        TensorAccessorArgs=_FakeAcc,
        ComputeConfigDescriptor=_FakeCfg,
        MathFidelity=types.SimpleNamespace(HiFi4="HiFi4"),
        UnpackToDestMode=types.SimpleNamespace(Default=0, UnpackToDestFp32=1),
        SemaphoreDescriptor=fake_sem,
        RuntimeArgs=_FakeRT,
        KernelDescriptor=types.SimpleNamespace(
            SourceType=types.SimpleNamespace(FILE_PATH="FILE"),
            __call__=lambda **kw: kw,
        ),
        ProgramDescriptor=lambda **kw: kw,
        generic_op=lambda tensors, prog: counts.__setitem__("generic_op", counts["generic_op"] + 1),
        CoreCoord=_Coord,
        CoreRange=lambda a, b: _Range(a.x, a.y, b.x, b.y),
        CoreRangeSet=lambda s: _RangeSet(s),
    )
    fake_ttnn.KernelDescriptor = type("KD", (), {
        "SourceType": types.SimpleNamespace(FILE_PATH="FILE"),
        "__new__": lambda cls, **kw: kw,
    })

    fake_cs = types.SimpleNamespace(split_work_to_cores=fake_split)
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)
    monkeypatch.setitem(sys.modules, "tt_cryo.primitives.core_split", fake_cs)
    sys.modules.pop("tt_cryo.refine.proj_lerp", None)
    pl = importlib.import_module("tt_cryo.refine.proj_lerp")
    monkeypatch.setattr(pl, "ttnn", fake_ttnn)
    monkeypatch.setattr(pl, "core_split", fake_cs)
    pl._PROJ_ROT_BLK16_PLAN_CACHE.clear()
    pl._SPLIT_WORK_CACHE.clear()
    pl._CORE_SPLIT_CACHE.clear()

    dev = _FakeDev()
    tb = _FakeTensor((64, 128), "u32", "RM", dev, 100)
    pix = _FakeTensor((16, 1024), "f32", "RM", dev, 200)
    rot = _FakeTensor((16, 8), "f32", "RM", dev, 300)
    img = _FakeTensor((4, 8, 32, 32 * 5), "f32", "RM", dev, 400)
    geom = {"X": 100, "Y": 100, "Z": 100, "initY": -50, "initZ": -50, "maxR2": 900.0}

    pl.proj_rot_blk16(tb, 25, 25, pix, rot, geom, img=img, T=2, fold=True, groups=1, part_counts=[8, 8])
    c1 = dict(counts)
    assert c1["generic_op"] == 1 and c1["cb"] > 0 and c1["acc"] == 8 and c1["cfg"] == 1 and c1["sem"] == 3

    # Second call with same shape/variant must hit plan cache + split cache.
    pl.proj_rot_blk16(tb, 25, 25, pix, rot, geom, img=img, T=2, fold=True, groups=1, part_counts=[8, 8])
    assert counts["generic_op"] == 2
    assert counts["cb"] == c1["cb"], "plan cache should avoid rebuilding CBDescriptors"
    assert counts["acc"] == c1["acc"], "plan cache should avoid rebuilding TensorAccessorArgs"
    assert counts["cfg"] == c1["cfg"], "plan cache should avoid rebuilding ComputeConfigDescriptor"
    assert counts["sem"] == c1["sem"], "plan cache should avoid rebuilding SemaphoreDescriptors"
    assert counts["split"] == c1["split"], "split cache should avoid recomputing split_work_to_cores"

    # Changing T invalidates plan cache and rebuilds once.
    img3 = _FakeTensor((4, 8, 32, 32 * 7), "f32", "RM", dev, 500)
    pl.proj_rot_blk16(tb, 25, 25, pix, rot, geom, img=img3, T=3, fold=True, groups=1, part_counts=[8, 8])
    assert counts["generic_op"] == 3
    assert counts["cb"] > c1["cb"] and counts["cfg"] == 2



