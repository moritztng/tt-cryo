"""The shared-memory layout of a chip wavg request (relion._Server.wavg -> device_server "wavg"), N particles.

float64: every particle's weights w [O_i, T_i] in turn, then the reply [N, 3, shells] (parts, XA, AA).
float32: x, y, shell of each pixel [P] once (one pixel grid per request), then per particle eul [O_i, 9], image
re, im and g (what multiplies the projection) [P] each, tx, ty [T_i].
An item is (eul, xr, xi, g, tx, ty, w).
"""
import numpy as np


def words(P, shells, on, nt):
    """(float64 count of the weights, float64 count in all, float32 words of the whole segment)."""
    nw = sum(o * t for o, t in zip(on, nt))
    n64 = nw + 3 * len(on) * shells
    return nw, n64, 2 * n64 + 3 * P + sum(9 * o + 3 * P + 2 * t for o, t in zip(on, nt))


def pack(buf, x, y, ires, shells, items):
    """Writes the request into buf (float32 view of the segment). Returns (on, nt)."""
    on, nt = [int(it[0].shape[0]) for it in items], [int(it[4].size) for it in items]
    nw, n64, _ = words(x.size, shells, on, nt)
    d = buf[:2 * n64].view(np.float64)
    k = 0
    for it in items:
        d[k:k + it[6].size] = it[6].reshape(-1)
        k += it[6].size
    assert k == nw
    o = 2 * n64
    for a in (x, y, ires):
        buf[o:o + a.size] = a.reshape(-1)
        o += a.size
    for it in items:
        for a in it[:6]:
            buf[o:o + a.size] = a.reshape(-1)
            o += a.size
    return on, nt


def unpack(buf, P, shells, on, nt):
    """(x, y, ires, eul [sum(on), 9], w list of [O_i, T_i] copies, xr, xi, g [N, P], tx, ty lists, reply view
    float64 [N * 3 * shells]) from buf. All but w are views into the segment or copies made by stacking."""
    nw, n64, _ = words(P, shells, on, nt)
    d = buf[:2 * n64].view(np.float64)
    w, k = [], 0
    for o_, t_ in zip(on, nt):
        w.append(d[k:k + o_ * t_].reshape(o_, t_).copy())
        k += o_ * t_
    o = 2 * n64
    x, y, ires = (buf[o + i * P:o + (i + 1) * P] for i in range(3))
    o += 3 * P
    eul, xr, xi, g, tx, ty = [], [], [], [], [], []
    for o_, t_ in zip(on, nt):
        for dst, n in ((eul, 9 * o_), (xr, P), (xi, P), (g, P), (tx, t_), (ty, t_)):
            dst.append(buf[o:o + n])
            o += n
    return (x, y, ires, np.concatenate(eul).reshape(-1, 9), w, np.stack(xr), np.stack(xi), np.stack(g),
            [t.astype(np.float64) for t in tx], [t.astype(np.float64) for t in ty], d[nw:])
