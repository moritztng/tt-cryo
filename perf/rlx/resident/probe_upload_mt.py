"""Does a chip take an upload faster from several host threads? One chip, 832 x 26,624 fp32 (84 MB) cut into T equal
row pieces, each uploaded by its own thread, device synchronised before the clock stops.
    TT_VISIBLE_DEVICES=<chip> python perf/rlx/resident/probe_upload_mt.py"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import ttnn

dev = ttnn.open_device(device_id=0)
A = torch.from_numpy(np.random.default_rng(0).standard_normal((832, 26624), dtype=np.float32))
put = lambda x: ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
out = {}
for T in (1, 2, 4, 8, 1):
    pieces = [A[i * 832 // T:(i + 1) * 832 // T].contiguous() for i in range(T)]
    ts = []
    with ThreadPoolExecutor(T) as ex:
        for _ in range(5):
            t0 = time.time()
            ts_ = list(ex.map(put, pieces))
            ttnn.synchronize_device(dev)
            ts.append(time.time() - t0)
            for x in ts_:
                ttnn.deallocate(x)
    out.setdefault(T, []).append(round(1e3 * min(ts[1:]), 1))
print(json.dumps(dict(ms_by_threads=out, load1=open("/proc/loadavg").read().split()[0])))
ttnn.close_device(dev)
