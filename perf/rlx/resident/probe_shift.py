"""Can the chip make a fine batch's translated rows itself? Accuracy and time of ttnn's own eltwise ops.

Rows r = (particle, translation), K values in the chip's order. A[r] = cos(th) U + sin(th) V with th = tx[r] x + ty[r] y,
U = (w Xr | w Xi) and V = (-w Xi | w Xr) per 1024-pixel chunk. Graded against float64. The host path rounds the
float64 product once (relative error <= 6e-8). Two forms of the phase:
  plain: th = tx x + ty y in fp32. At |th| ~ 20 one fp32 step is 2e-6, and that is the error of the row.
  turns: tx / 2 pi = a + da with a on a grid coarse enough that u = a x + b y is exact in fp32 (x, y are integers);
         u - round(u) is exact too, so th = 2 pi (u - round(u)) + (da x + db y) 2 pi is rounded once at |th| <= pi.
Timed with the device synchronised, as ten batches behind one synchronise, and as ten batches behind a readback.
    TT_VISIBLE_DEVICES=<chip> python perf/rlx/resident/probe_shift.py [rows]"""
import json
import sys
import time

import numpy as np
import torch
import ttnn

rows, nb, K = int(sys.argv[1]) if len(sys.argv) > 1 else 1024, 32, 26880
rng = np.random.default_rng(0)
dev = ttnn.open_device(device_id=0)
put = lambda v: ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(v, np.float32)), dtype=ttnn.float32,  # noqa: E731
                                layout=ttnn.TILE_LAYOUT, device=dev)
get = lambda t: ttnn.to_torch(t).double().numpy()  # noqa: E731
x = rng.integers(0, 91, K).astype(np.float64)[None]
y = rng.integers(-90, 91, K).astype(np.float64)[None]
tx = rng.uniform(-0.17, 0.17, (rows, 1))
ty = rng.uniform(-0.17, 0.17, (rows, 1))
U = np.tile((rng.standard_normal((nb, K)) * 1e3).astype(np.float32), (rows // nb, 1))
V = np.tile((rng.standard_normal((nb, K)) * 1e3).astype(np.float32), (rows // nb, 1))
th64 = tx * x + ty * y
ref = np.cos(th64) * U + np.sin(th64) * V
t_x, t_y, t_U, t_V = put(x), put(y), put(U), put(V)
# turns: |u| < 2^B, so a grid of 2^(B - 24) keeps every u exact
B = int(np.ceil(np.log2((np.abs(tx).max() * np.abs(x).max() + np.abs(ty).max() * np.abs(y).max()) / (2 * np.pi) + 1)))
q = 2.0 ** (23 - B - int(np.ceil(np.log2(max(np.abs(x).max(), np.abs(y).max()) + 1))))
a, b = np.round(tx / (2 * np.pi) * q) / q, np.round(ty / (2 * np.pi) * q) / q
da, db = tx - 2 * np.pi * a, ty - 2 * np.pi * b
t_tx, t_ty, t_a, t_b, t_da, t_db = (put(v) for v in (tx, ty, a, b, da, db))


def plain():
    return ttnn.add(ttnn.multiply(t_tx, t_x), ttnn.multiply(t_ty, t_y))


def turns():
    u = ttnn.add(ttnn.multiply(t_a, t_x), ttnn.multiply(t_b, t_y))
    f = ttnn.subtract(u, ttnn.round(u))
    return ttnn.add(ttnn.multiply(f, 2 * np.pi), ttnn.add(ttnn.multiply(t_da, t_x), ttnn.multiply(t_db, t_y)))


def row(th):
    return ttnn.add(ttnn.multiply(ttnn.cos(th), t_U), ttnn.multiply(ttnn.sin(th), t_V))


out = dict(rows=rows, K=K, grid_bits=int(np.log2(q)))
for name, phase in (("plain", plain), ("turns", turns)):
    ts = []
    for rep in range(4):
        ttnn.synchronize_device(dev)
        t0 = time.time()
        th = phase()
        ttnn.synchronize_device(dev)
        t1 = time.time()
        A = row(th)
        ttnn.synchronize_device(dev)
        ts.append((t1 - t0, time.time() - t1))
        if rep == 0:
            g, gt = get(A), get(th)
            d = (gt - th64) / (2 * np.pi)
            out[name] = dict(theta_abs_err=float(np.abs(d - np.round(d)).max() * 2 * np.pi),
                             cos_abs_err=float(np.abs(get(ttnn.cos(th)) - np.cos(th64)).max()),
                             sin_abs_err=float(np.abs(get(ttnn.sin(th)) - np.sin(th64)).max()),
                             A_rel_err=float(np.abs(g - ref).max() / np.abs(ref).max()),
                             A_rms_rel=float(np.sqrt(((g - ref) ** 2).mean() / (ref ** 2).mean())))
        ttnn.deallocate(th)
        ttnn.deallocate(A)
    t0 = time.time()
    for rep in range(10):
        A = row(phase())
        ttnn.deallocate(A)
    ttnn.synchronize_device(dev)
    out[name]["ms"] = dict(zip(("theta", "row"), (round(1e3 * min(v), 1) for v in zip(*ts[1:]))), ten=round(100 * (time.time() - t0), 1))
    t0 = time.time()                    # the same, ended by reading the last tile back instead of a synchronise
    for rep in range(10):
        A = row(phase())
        last = ttnn.slice(A, [rows - 32, K - 32], [rows, K])
        ttnn.deallocate(A)
    get(last)
    out[name]["ms"]["ten_read"] = round(100 * (time.time() - t0), 1)
out["host_fp32_rms_rel"] = float(np.sqrt(((ref.astype(np.float32) - ref) ** 2).mean() / (ref ** 2).mean()))
out["load1"] = open("/proc/loadavg").read().split()[0]
print(json.dumps(out))
ttnn.close_device(dev)
