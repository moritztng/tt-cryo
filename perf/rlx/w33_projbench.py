"""Time proj_rot_blk16 at the box-360 coarse shape on one chip, optionally from another kernel directory.

python perf/rlx/w33_projbench.py [--kdir DIR] [--reps 10]

Box-360 coarse shape: model X=141, Y=Z=280, pixels inside radius 92 (26 chunks of 512), 12 particles x 343 local
orientations (4116 total, each particle's set within ~4 deg of a random base rotation, as in a local search), T=9.
Prints one JSON line: ms per call (synchronized, after 2 warm calls) and the AICLK of every card sampled during timing.
"""
import argparse
import glob
import json
import os
import threading
import time
from pathlib import Path

import numpy as np


def rotations(rng, n_part, per, spread_deg):
    def qmat(q):
        w, x, y, z = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    out = []
    for _ in range(n_part):
        base = qmat(rng.standard_normal(4))
        for _ in range(per):
            ax = rng.standard_normal(3)
            ax /= np.linalg.norm(ax)
            a = np.deg2rad(rng.uniform(0, spread_deg)) / 2
            out.append(qmat(np.r_[np.cos(a), np.sin(a) * ax]) @ base)
    return np.asarray(out).reshape(-1, 9).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kdir", default="")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--save", default="", help="np.save the last call's d2 output here (compare arms)")
    a = ap.parse_args()

    from tt_cryo.primitives.device import pin
    pin(int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]))
    import ttnn
    import tt_cryo.refine.proj_lerp as pl
    import tt_cryo.refine.resident as rmod
    from tt_cryo.refine.resident import Resident, open_device_2cq
    if a.kdir:
        pl.ROT_BLK16_DIR = Path(a.kdir)

    dev = open_device_2cq(0)
    rng = np.random.default_rng(33)
    rmod.OWN_DIRECT = 1
    rmod.PROJ_BLK16 = 1
    X, Y, Z, R = 141, 280, 280, 92
    mdl = rng.standard_normal((X * Y * Z, 2)).astype(np.float32) * 0.05
    res = Resident(dev)
    res.free = res._dram_free()
    res.set_model("m360", mdl, X, Y, Z, -140, -140, 128 * 128, 1)
    xs = np.arange(0, R + 1, dtype=np.int32)
    ys = np.arange(-R, R + 1, dtype=np.int32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    r2 = xx * xx + yy * yy
    m = (r2 > 0) & (r2 <= R * R) & ~((xx == 0) & (yy < 0))
    x, y = xx[m].astype(np.float32), yy[m].astype(np.float32)
    sh_id = np.round(np.sqrt(r2[m])).astype(np.int64)
    P, nsh = len(x), int(sh_id.max()) + 1
    N, PER, T = 12, 343, 9
    O = N * PER
    on = np.full(N, PER, np.int64)
    eul = rotations(rng, N, PER, 4.0)
    xr = rng.standard_normal((N, P)).astype(np.float32) * 0.1
    xi = rng.standard_normal((N, P)).astype(np.float32) * 0.1
    w = (np.abs(rng.standard_normal((N, P))) + 0.1).astype(np.float32)
    tx = rng.uniform(-0.1, 0.1, N * T).astype(np.float32)
    ty = rng.uniform(-0.1, 0.1, N * T).astype(np.float32)
    pn = np.repeat(np.arange(N, dtype=np.int64), T)
    res.set_pixels(("w33", P), x, y)
    out_d2 = np.empty(O * T, np.float32)
    out_rows = np.empty(O * (T + 1) * nsh, np.float64)

    def call():
        res.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y, ires=sh_id, shells=nsh, out_rows=out_rows, out_d2=out_d2)
        ttnn.synchronize_device(dev)

    for _ in range(2):
        call()
    nodes = sorted(glob.glob("/sys/class/tenstorrent/tenstorrent!*/tt_aiclk"))
    clk = {n.split("!")[1].split("/")[0]: [] for n in nodes}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            for n in nodes:
                try:
                    clk[n.split("!")[1].split("/")[0]].append(int(open(n).read()))
                except OSError:
                    pass
            time.sleep(0.05)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    ts = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        call()
        ts.append((time.perf_counter() - t0) * 1e3)
    stop.set()
    th.join()
    if a.save:
        np.save(a.save, out_d2)
    print(json.dumps({"kdir": a.kdir or "stock", "pair8": int(os.environ.get("TT_RELION_PROJ_PAIR8", "0")), "P": P, "O": O, "T": T, "ms": [round(t, 2) for t in ts],
                      "ms_min": round(min(ts), 2), "ms_med": round(float(np.median(ts)), 2),
                      "nan": int(np.isnan(out_d2).sum()),
                      "aiclk_min": {k: min(v) for k, v in clk.items() if v},
                      "aiclk_max": {k: max(v) for k, v in clk.items() if v}}), flush=True)
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
