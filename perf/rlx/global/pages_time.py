"""Where Resident._direct_pages' wall goes on one chip (TT_VISIBLE_DEVICES): seconds per ttnn call name over R
builds at the it004 shape, the device synchronised at the end of each build; the rest is numpy on the host."""
import collections
import sys
import time

import numpy as np
import ttnn

from tt_relion import resident as rs

n, P, R = int(sys.argv[1]) if len(sys.argv) > 1 else 24, 9188, 12
NG = int(sys.argv[2]) if len(sys.argv) > 2 else 1        # groups of 16 translations in one build
dev = ttnn.open_device(device_id=0)
r = rs.Resident(dev)
rng = np.random.default_rng(0)
x, y = (np.arange(P) % 96).astype(np.float32), (np.arange(P) // 96 - 48).astype(np.float32)
r.set_pixels("k", x, y)
assert r._turns_ok(x, y)
G = rs._wide(rng.standard_normal((n, r.NC, 3, 1024)).astype(np.float32))
nt = np.full(n, 40)
r0 = np.concatenate([[0], np.cumsum(nt)])
tx, ty = rng.uniform(-0.2, 0.2, (2, r0[-1])).astype(np.float32)
acc, cnt = collections.Counter(), collections.Counter()


def wrap(name):
    f = getattr(ttnn, name)

    def g(*a, **k):
        t0 = time.time()
        try:
            return f(*a, **k)
        finally:
            acc[name] += time.time() - t0
            cnt[name] += 1
    setattr(ttnn, name, g)


for name in ("from_torch", "to_layout", "multiply", "add", "subtract", "round", "cos", "sin", "concat", "deallocate"):
    wrap(name)
tot = sync = 0.0
for i in range(R + 2):
    if i == 2:          # two builds first: programs
        acc.clear(), cnt.clear()
        tot = sync = 0.0
    t0 = time.time()
    t = r._direct_pages(G, n, np.arange(n), r0, 0 if NG > 1 else 16 * (i % 2), tx, ty, x, y, NG)
    t1 = time.time()
    ttnn.synchronize_device(dev)
    float(ttnn.to_torch(ttnn.max(t)).max())
    t2 = time.time()
    tot, sync = tot + t1 - t0, sync + t2 - t1
    ttnn.deallocate(t)
print("shape", tuple(t.shape), "builds", R, "ms per build: call %.2f, then wait for the chip + max %.2f" % (1e3 * tot / R, 1e3 * sync / R))
for k, v in acc.most_common():
    print("  %-12s %6.2f ms per build in %4.1f calls" % (k, 1e3 * v / R, cnt[k] / R))
print("  numpy + rest %6.2f ms per build" % (1e3 * (tot - sum(acc.values())) / R))
ttnn.close_device(dev)
