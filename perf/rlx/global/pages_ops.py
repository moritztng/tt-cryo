"""Wall per ttnn op of Resident._direct_pages at the it004 shape [n, NC, 32, 32 (2 T_MAX + 1)], device synchronised
after each: which of the page build's ops the 2.4 chip-ms per particle sits in. One chip (TT_VISIBLE_DEVICES)."""
import sys
import time

import numpy as np
import torch
import ttnn

n, NC, NA = int(sys.argv[1]) if len(sys.argv) > 1 else 24, int(sys.argv[2]) if len(sys.argv) > 2 else 9, 33
dev = ttnn.open_device(device_id=0)
rng = np.random.default_rng(0)


def put(shape, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(torch.from_numpy(rng.standard_normal(shape, dtype=np.float32)), dtype=ttnn.float32,
                           layout=layout, device=dev)


def timed(name, f, reps=6):
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.time()
        r = f()
        ttnn.synchronize_device(dev)
        ts.append(time.time() - t0)
        if isinstance(r, ttnn.Tensor):
            ttnn.deallocate(r)
    print("%-28s first %7.1f ms  then min %6.2f med %6.2f ms" % (name, 1e3 * ts[0], 1e3 * min(ts[1:]), 1e3 * np.median(ts[1:])), flush=True)


full, xy = put((n, NC, 32, 32 * NA)), put((1, NC, 32, 32 * NA))
full2, pair, head = put((n, NC, 32, 32 * NA)), put((n, NC, 32, 64)), put((n, NC, 32, 32))
row = put((n, 1, 1, 32 * NA), ttnn.ROW_MAJOR_LAYOUT)
rowt = ttnn.to_layout(row, ttnn.TILE_LAYOUT)
rep16 = ttnn.concat([pair] * 16, dim=3)
print("shape", (n, NC, 32, 32 * NA), "MB", n * NC * NA * 4096 >> 20)
timed("upload full (host pages)", lambda: put((n, NC, 32, 32 * NA)))
timed("upload head", lambda: put((n, NC, 32, 32)))
timed("upload pair", lambda: put((n, NC, 32, 64)))
timed("upload row + to_layout", lambda: ttnn.to_layout(put((n, 1, 1, 32 * NA), ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT))
timed("multiply row x xy (4-D)", lambda: ttnn.multiply(rowt, xy))
timed("multiply full x full", lambda: ttnn.multiply(full, full2))
timed("multiply full x scalar", lambda: ttnn.multiply(full, 6.25))
timed("add", lambda: ttnn.add(full, full2))
timed("subtract", lambda: ttnn.subtract(full, full2))
timed("round", lambda: ttnn.round(full))
timed("cos", lambda: ttnn.cos(full))
timed("sin", lambda: ttnn.sin(full))
timed("concat pair x16", lambda: ttnn.concat([pair] * 16, dim=3))
timed("concat head + rep", lambda: ttnn.concat([head, rep16], dim=3))
timed("upload pair row-major", lambda: put((n, NC, 32, 64), ttnn.ROW_MAJOR_LAYOUT))
timed("pair row-major + to_layout", lambda: ttnn.to_layout(put((n, NC, 32, 64), ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT))
timed("3 tiles row-major + layout", lambda: ttnn.to_layout(put((n, NC, 32, 96), ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT))
timed("upload full row-major pages", lambda: put((n * NC * NA, 1024), ttnn.ROW_MAJOR_LAYOUT))
a = rng.standard_normal((n, NC, 32, 64), dtype=np.float32)
t = ttnn.to_layout(ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev), ttnn.TILE_LAYOUT)
print("to_layout on the chip exact:", bool((ttnn.to_torch(t).numpy() == a).all()))
timed("neg", lambda: ttnn.neg(full))
timed("max (blocking read)", lambda: ttnn.to_torch(ttnn.max(full)))


def chain():        # the page build's device ops in order, then a blocking read: its true device time
    u = ttnn.add(ttnn.multiply(rowt, xy), ttnn.multiply(rowt, xy))
    f = ttnn.subtract(u, ttnn.round(u))
    th = ttnn.add(ttnn.multiply(f, 6.25), ttnn.add(ttnn.multiply(rowt, xy), ttnn.multiply(rowt, xy)))
    A = ttnn.add(ttnn.multiply(ttnn.cos(th), ttnn.concat([head, rep16], dim=3)), ttnn.multiply(ttnn.sin(th), full2))
    return ttnn.to_torch(ttnn.max(A))


timed("whole chain + max", chain)
ttnn.close_device(dev)
