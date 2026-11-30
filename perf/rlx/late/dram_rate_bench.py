"""Host <-> chip DRAM rates for the chip splat: what an upload of image rows and a readback of the volume cost.

The splat needs every orientation's weighted image on the chip (17 orientations x 26k pixels x 3 fp32 = 5.4 MB a
particle at size 258) and returns the volume once an iteration (2.5 GB a chip at 36 B a voxel). Prints MB/s of wall
and of process CPU for ttnn.from_torch / ttnn.to_torch of int32 row-major tensors, rows of ROW words.
  TT_VISIBLE_DEVICES=20 timeout 600 python dram_rate_bench.py [ROW=390]
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _tt import Clock, open_dev  # noqa: E402

import ttnn  # noqa: E402

ROW = int(sys.argv[1]) if len(sys.argv) > 1 else 390      # words a page: one image row of 130 pixels x 3 values
dev, nodes = open_dev()
rng = np.random.default_rng(0)
for mb in (5, 64, 512):
    rows = mb * (1 << 20) // (ROW * 4)
    a = torch.from_numpy(rng.integers(-(1 << 31), 1 << 31, (rows, ROW), dtype=np.int64).astype(np.int32))
    size = rows * ROW * 4 / 1e6
    clk = Clock(nodes)
    up, down, ok = [], [], True
    for _ in range(3):
        w, c = time.perf_counter(), time.process_time()
        t = ttnn.from_torch(a, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        ttnn.synchronize_device(dev)
        up.append((time.perf_counter() - w, time.process_time() - c))
        w, c = time.perf_counter(), time.process_time()
        b = ttnn.to_torch(t)
        down.append((time.perf_counter() - w, time.process_time() - c))
        ok = ok and bool((b == a).all())
        ttnn.deallocate(t)
    lo, med = clk.stop()
    bu, bd = min(up), min(down)
    print(json.dumps(dict(mb=round(size, 1), row_words=ROW, equal=ok, up_mb_s_wall=round(size / bu[0]), up_mb_s_cpu=round(size / max(bu[1], 1e-9)),
                          down_mb_s_wall=round(size / bd[0]), down_mb_s_cpu=round(size / max(bd[1], 1e-9)),
                          aiclk_min=lo, aiclk_med=med, load1=open("/proc/loadavg").read().split()[0])), flush=True)
