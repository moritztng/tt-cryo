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

    monkeypatch.setattr(relion, "_server", lambda: Fake())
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

    def boom():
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
