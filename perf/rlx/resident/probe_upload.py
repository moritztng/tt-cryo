"""Where the image-digit phase of a fine batch goes: the upload of the translated rows against their digit cut.

One chip, the shape of a fine batch in a 7.5 degree iteration of the full job (832 rows of 26,624 fp32 = 84 MB).
Times, device synchronised at each mark: the upload as Resident._put does it (tiled on the host), the same rows
uploaded row-major and tiled on the chip, and pad + oz_cut. Checks that both uploads read back the same bits.
    TT_VISIBLE_DEVICES=<chip> python perf/rlx/resident/probe_upload.py [rows K digits]"""
import json
import sys
import time

import numpy as np
import torch
import ttnn

from tt_relion.oz_fused import oz_cut
from tt_relion.resident import KC, RBLK, _amax, _exp

rows, K, n = (int(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (832, 26624, 13)
Kp, rp = -(-K // KC) * KC, -(-rows // RBLK) * RBLK
dev = ttnn.open_device(device_id=0)
A = np.random.default_rng(0).standard_normal((rows, K), dtype=np.float32) * np.float32(1e3)
ta = torch.from_numpy(A)
t = {k: [] for k in ("put_tile", "put_rm", "tilize_chip", "pad_cut")}


def mark(name, t0):
    ttnn.synchronize_device(dev)
    t[name].append(time.time() - t0)
    return time.time()


for rep in range(6):
    t0 = time.time()
    a = ttnn.from_torch(ta, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    t0 = mark("put_tile", t0)
    b0 = ttnn.from_torch(ta, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    t0 = mark("put_rm", t0)
    b = ttnn.to_layout(b0, ttnn.TILE_LAYOUT)
    t0 = mark("tilize_chip", t0)
    if rep == 0:
        same = bool(np.array_equal(ttnn.to_torch(a).numpy(), A) and np.array_equal(ttnn.to_torch(b).numpy(), A))
    e = _exp(_amax(A, 1))
    ei = np.pad(np.asarray(e, np.int32), (0, rp - len(e))).reshape(-1, 32)
    te = ttnn.from_torch(torch.from_numpy(ei), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    ttnn.synchronize_device(dev)
    t0 = time.time()
    Xp = ttnn.pad(b, [(0, rp - rows), (0, Kp - K)], 0.0)
    d = oz_cut(Xp, te, n)
    mark("pad_cut", t0)
    for x in (a, b0, b, te, Xp, d):
        ttnn.deallocate(x)
ms = {k: round(1e3 * min(v[1:]), 1) for k, v in t.items()}
med = {k: round(1e3 * float(np.median(v[1:])), 1) for k, v in t.items()}
print(json.dumps(dict(rows=rows, K=K, n=n, MB=A.nbytes >> 20, same_bits=same, min_ms=ms, median_ms=med,
                      load1=open("/proc/loadavg").read().split()[0])))
ttnn.close_device(dev)
