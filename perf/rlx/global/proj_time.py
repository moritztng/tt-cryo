"""Where the direct squared-difference program's time goes on one chip (TT_VISIBLE_DEVICES): seconds of proj_rot at
the it004 fine shape (24 particles, 666 orientations, 9 chunks) against the translations T of one program and its page groups. The
intercept is what an orientation costs whatever T is (rotation, gather, lerps); the slope is a translation's
(two image pages read, one squared difference). argv: the chip's sysfs node, for the AICLK beside each line."""
import sys
import time

import numpy as np
import ttnn

from tt_relion import resident as rs
from tt_relion.proj_lerp import proj_rot

node = sys.argv[1]
n, rmax, pf = 24, 76, 2
clk = lambda: open("/sys/class/tenstorrent/tenstorrent!%s/tt_aiclk" % node).read().strip()  # noqa: E731
dev = ttnn.open_device(device_id=0)
r = rs.Resident(dev)
rng = np.random.default_rng(0)
yy, xx = np.mgrid[-rmax:rmax + 1, 0:rmax + 1]
keep = (xx * xx + yy * yy <= rmax * rmax) & ((xx > 0) | (yy >= 0))
x, y = xx[keep].astype(np.float32), yy[keep].astype(np.float32)
P = len(x)
X, Y = pf * rmax + 4, 2 * pf * rmax + 7
r.set_model("m", rng.standard_normal((Y * Y * X, 2)).astype(np.float32), X, Y, Y, -(Y // 2), -(Y // 2), (pf * rmax) ** 2, pf)
r.set_pixels("k", x, y)
assert r._turns_ok(x, y)
G = rs._wide(rng.standard_normal((n, r.NC, 3, 1024)).astype(np.float32))
nt = np.full(n, 40)
r0 = np.concatenate([[0], np.cumsum(nt)])
tx, ty = rng.uniform(-0.2, 0.2, (2, r0[-1])).astype(np.float32)
t_img = r._direct_pages(G, n, np.arange(n), r0, 0, tx, ty, x, y)
ttnn.synchronize_device(dev)
print("P %d NC %d model %d x %d x %d particles %d" % (P, r.NC, X, Y, Y, n), flush=True)


def rots(O):
    q = np.linalg.qr(rng.standard_normal((O, 3, 3)))[0].astype(np.float32)
    rot = np.zeros((O, 8), np.float32)
    rot[:, :6] = q.reshape(O, 9)[:, [0, 1, 3, 4, 6, 7]] * pf
    rot[:, 6] = np.arange(O) * n // O
    return r._put(rot, ttnn.ROW_MAJOR_LAYOUT)


def run(O, T, NG=1, fold=True):
    t_rot = rots(O)
    ttnn.synchronize_device(dev)
    best, tot, rd = 1e9, 0.0, 0.0
    for i in range(R + 1):
        t0 = time.time()
        D = proj_rot(r.tab, r.pix, t_rot, r.geom, img=[t_img] * NG if T else None, T=T, fold=fold and T > 0)
        ttnn.synchronize_device(dev)
        t1 = time.time()
        if T:
            ttnn.to_torch(D)
        t2 = time.time()
        ttnn.deallocate(D)
        if i:                   # the first run of a shape holds its program
            best, tot, rd = min(best, t1 - t0), tot + t1 - t0, rd + t2 - t1
    ttnn.deallocate(t_rot)
    print("O %4d T %2d x %d: program ms mean %.1f min %.1f, readback %.1f, us per (orientation, chunk) %.0f, aiclk %s"
          % (O, T, NG, 1e3 * tot / R, 1e3 * best, 1e3 * rd / R, 1e6 * best / (O * r.NC), clk()), flush=True)
    return best


R = 1
for _ in range(40):             # load the chip until the clock is up
    run(666, 16)
    if int(clk()) >= 1200:
        break
R = 6
res = {T: run(666, T) for T in (16, 8, 4, 2, 1)}
run(666, 16)                    # again: the drift over the probe
run(1332, 16)
for NG in (2, 3):               # the same pages as every group: one projection for NG x 16 translations
    run(666, 16, NG)
run(333, 16)
a, b = np.polyfit([1, 2, 4, 8, 16], [res[T] for T in (1, 2, 4, 8, 16)], 1)
print("fit at O 666: ms per program = %.1f + %.2f T; 40 translations as 16 + 16 + 8: %.1f, as one program: %.1f"
      % (1e3 * b, 1e3 * a, 1e3 * (3 * b + 40 * a), 1e3 * (b + 40 * a)))
ttnn.close_device(dev)
