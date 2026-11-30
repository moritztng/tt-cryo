"""The chip wavg request: layout round trip, and the gathering of particles from many threads into few requests."""
import threading

import numpy as np

from tt_relion import wavg_wire


def _items(rng, P, n):
    out = []
    for _ in range(n):
        O, T = int(rng.integers(1, 6)), int(rng.integers(1, 5))
        f = lambda *s: rng.standard_normal(s).astype(np.float32)   # noqa: E731
        out.append((f(O, 9), f(P), f(P), f(P), f(T), f(T), rng.standard_normal((O, T))))
    return out


def test_round_trip():
    rng = np.random.default_rng(0)
    P, shells = 37, 5
    x, y, ires = (rng.standard_normal(P).astype(np.float32) for _ in range(3))
    items = _items(rng, P, 7)
    on, nt = [it[0].shape[0] for it in items], [it[4].size for it in items]
    buf = np.zeros(wavg_wire.words(P, shells, on, nt)[2], np.float32)
    assert wavg_wire.pack(buf, x, y, ires, shells, items) == (on, nt)
    gx, gy, gi, eul, w, xr, xi, g, tx, ty, d = wavg_wire.unpack(buf, P, shells, on, nt)
    assert np.array_equal(gx, x) and np.array_equal(gy, y) and np.array_equal(gi, ires)
    assert np.array_equal(eul, np.concatenate([it[0] for it in items]))
    for k, it in enumerate(items):
        assert np.array_equal(xr[k], it[1]) and np.array_equal(xi[k], it[2]) and np.array_equal(g[k], it[3])
        assert np.array_equal(tx[k], it[4]) and np.array_equal(ty[k], it[5]) and np.array_equal(w[k], it[6])
    assert d.size == 7 * 3 * shells
    d[:] = np.arange(d.size)
    nw = sum(o * t for o, t in zip(on, nt))
    assert np.array_equal(buf[2 * nw:2 * (nw + d.size)].view(np.float64), np.arange(d.size))


def test_join_gathers(monkeypatch):
    from tt_relion import relion
    calls = []

    class Fake:
        def wavg(self, mkey, maxR2, x, y, ires, shells, items):
            calls.append(len(items))
            return np.stack([np.full((3, shells), float(it[6].sum())) for it in items])

    monkeypatch.setattr(relion, "_server", lambda own: Fake())
    monkeypatch.setattr(relion, "_done", lambda s: None)
    monkeypatch.setattr(relion, "_WAVG_BATCH", 8)
    monkeypatch.setattr(relion, "_WAVG_WAIT", 0.2)
    rng = np.random.default_rng(1)
    P, shells = 16, 3
    x = y = ires = np.zeros(P, np.float32)
    items = _items(rng, P, 40)
    got = [None] * 40

    def run(k):
        got[k] = relion._wavg_join(("m", 1, P, shells), x, y, ires, shells, items[k])

    th = [threading.Thread(target=run, args=(k,)) for k in range(40)]
    for t in th:
        t.start()
    for t in th:
        t.join(10)
    assert sum(calls) == 40 and len(calls) < 40
    for k in range(40):
        assert np.array_equal(got[k], np.full((3, shells), float(items[k][6].sum())))


def test_join_error_reaches_every_waiter(monkeypatch):
    from tt_relion import relion

    def boom(own):
        raise RuntimeError("no chip")

    monkeypatch.setattr(relion, "_server", boom)
    monkeypatch.setattr(relion, "_WAVG_BATCH", 4)
    monkeypatch.setattr(relion, "_WAVG_WAIT", 0.2)
    P = 4
    z = np.zeros(P, np.float32)
    items = _items(np.random.default_rng(2), P, 4)
    err = []

    def run(k):
        try:
            relion._wavg_join(("e", 1, P, 2), z, z, z, 2, items[k])
        except RuntimeError as e:
            err.append(str(e))

    th = [threading.Thread(target=run, args=(k,)) for k in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join(10)
    assert err == ["no chip"] * 4


def test_shell_sums_come_back_through_the_pixel_arrays(monkeypatch):
    """relion.wavg_shells hands a shell's float64 sum to RELION as float32 on the shell's first two pixels; RELION's
    fold over the pixels of a shell has to read the sum again. Two particles on one grid: the second takes the
    cached grid arrays."""
    from tt_relion import relion
    rng = np.random.default_rng(3)
    imgX, imgY, maxR, shells = 6, 10, 4, 5
    P = imgX * imgY
    ires = rng.integers(-1, shells, P).astype(np.int32)
    seen = []

    def join(group, x, y, iresf, sh, item):
        seen.append((group, x, y, iresf))
        return want

    monkeypatch.setattr(relion, "_WAVG", 1)
    monkeypatch.setattr(relion, "_wavg_join", join)
    monkeypatch.setattr(relion, "_wavg_grid", {})
    f = lambda *s: rng.standard_normal(s).astype(np.float32)   # noqa: E731
    for _ in range(2):
        O, T = 3, 4
        want = rng.standard_normal((3, shells)) * 1e3
        want[:, np.bincount(ires[ires > -1], minlength=shells) == 0] = 0
        outs = [np.ones(P, np.float32) for _ in range(3)]
        w = np.abs(f(O, T)) + 1
        assert relion.wavg_shells(f(8, 8, 8).data, f(O, 9).data, f(T).data, f(T).data, f(P).data, f(P).data, w.data,
                                  f(P).data, ires.data, *[a.data for a in outs], 8, 8, 8, 0, 0, maxR, 16, 1, imgX,
                                  imgY, 0.5, 2.0, 1.0, True, O, T, P, shells)
        for a, v in zip(outs, want):
            back = np.bincount(ires[ires > -1], a[ires > -1].astype(np.float64), minlength=shells)
            assert np.allclose(back, v, rtol=1e-12, atol=0) and not a[ires < 0].any()
    assert seen[0][0][1:] == seen[1][0][1:] and all(seen[0][k] is seen[1][k] for k in (1, 2, 3))
    p = np.arange(P)
    assert np.array_equal(seen[0][1], p % imgX) and np.array_equal(seen[0][3], ires)
    iy = p // imgX
    assert np.array_equal(seen[0][2], np.where((iy > maxR) & (iy >= imgY - maxR), iy - imgY, iy))


def test_the_chip_wavg_starts_at_its_image_size(monkeypatch):
    """TT_RELION_WAVG=<n> keeps the wavg of smaller current image sizes on the host (the call returns False before
    it touches a buffer) and sends size n itself to the chip."""
    from tt_relion import relion
    monkeypatch.setattr(relion, "_WAVG", 252)
    sent = []
    monkeypatch.setattr(relion, "_wavg_join", lambda *a: sent.append(a[4]))        # None back: declined after the send
    monkeypatch.setattr(relion, "_wavg_grid", {})
    for size in (106, 250, 252, 258):
        shells, P = size // 2 + 1, 6
        z = np.ones(max(P, 9), np.float32)
        args = (z.data,) * 6 + (np.ones(1, np.float32).data, z[:P].data, np.zeros(P, np.int32).data) + \
            (z[:P].copy().data,) * 3 + (8, 8, 8, 0, 0, 4, 16, 1, 3, 2, 0.5, 2.0, 1.0, True, 1, 1, P, shells)
        assert relion.wavg_shells(*args) is False
    assert sent == [127, 130]
