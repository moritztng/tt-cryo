"""Can the chip build the model's corner table itself? Time and bits against the host form.

Resident.set_model builds [nvox, 16] on the host (the 8 trilinear corners of every voxel, _corner_table) and uploads
it: 8 times the model's bytes through host memory, once per chip, at the start of every iteration (read_req, 3-5
chip-ms per particle in the 32-chip job at it010-it016, and 12 GB per chip at full size). Corner c of voxel a is
voxel a + o_c, so on the chip the table is 8 shifted copies of the uploaded model side by side.
    TT_VISIBLE_DEVICES=<chip> python perf/rlx/resident/probe_table_chip.py [X Y Z ...]"""
import json
import sys
import time

import numpy as np
import torch
import ttnn

sys.path.insert(0, __file__.rsplit("/", 4)[0])
from tt_relion.resident import _corner_table  # noqa: E402

dims = [int(v) for v in sys.argv[1:]] or [64, 127, 127, 128, 255, 255]
dev = ttnn.open_device(device_id=0)
put = lambda v: ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(v, np.float32)), dtype=ttnn.float32,  # noqa: E731
                                layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
for X, Y, Z in zip(dims[0::3], dims[1::3], dims[2::3]):
    nvox = X * Y * Z
    mdl = np.random.default_rng(0).standard_normal((nvox, 2)).astype(np.float32)
    out = dict(X=X, Y=Y, Z=Z, nvox=nvox, table_mb=round(nvox * 64 / 2 ** 20))
    try:
        for rep in range(2):
            t0 = time.time()
            tb = _corner_table(mdl, X, Y)
            t1 = time.time()
            th = put(tb)
            ttnn.synchronize_device(dev)
            t2 = time.time()
            m = put(mdl)
            parts = [m]
            for o in [dx + dy * X + dz * X * Y for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)][1:]:
                s = ttnn.slice(m, [o, 0], [nvox, 2])
                parts.append(ttnn.pad(s, [(0, o), (0, 0)], 0.0))
                ttnn.deallocate(s)
            tc = ttnn.concat(parts, dim=1)
            for p in parts:
                ttnn.deallocate(p)
            ttnn.synchronize_device(dev)
            t3 = time.time()
            out.update(host_build_ms=round(1e3 * (t1 - t0)), host_upload_ms=round(1e3 * (t2 - t1)), chip_ms=round(1e3 * (t3 - t2)))
            if rep == 0:
                out["first"] = dict(host_ms=round(1e3 * (t2 - t0)), chip_ms=round(1e3 * (t3 - t2)))
                out["same_bits"] = bool(np.array_equal(ttnn.to_torch(tc).numpy().reshape(nvox, 16), tb))
            ttnn.deallocate(th)
            ttnn.deallocate(tc)
    except Exception as e:      # an op that does not take this shape is the answer too
        out["error"] = repr(e)[:400]
    out["load1"] = open("/proc/loadavg").read().split()[0]
    print(json.dumps(out), flush=True)
ttnn.close_device(dev)
