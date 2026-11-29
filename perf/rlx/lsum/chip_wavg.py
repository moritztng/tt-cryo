#!/usr/bin/env python3
"""chip_wavg.py <record dir> [n] [batch]: wavg's shell sums from one chip (Resident.wavg_shells) against float64.

Opens the chip TT_VISIBLE_DEVICES names, loads the records' model once, and runs the first n sums records
(TT_RELION_RECORD_SUMS) in batches of `batch` particles. Per particle: relative L2 of the three shell sums against
the float64 reference (tt_relion/sums.py), next to RELION's own float32 loops folded the same way. At the end the
worst of each, the wall per particle after the first batch (which holds the program's compile and the pixel upload),
AICLK sampled before, between batches and after, and load1.
"""
import os
import sys
import time

import numpy as np

from tt_relion import sums


def aiclk():
    """AICLK of the node AICLK_NODE (chip C of 16-23 is node C + 8), MHz; -1 when not readable."""
    try:
        return int(open("/sys/class/tenstorrent/tenstorrent!%s/tt_aiclk" % os.environ["AICLK_NODE"]).read().split()[0])
    except (OSError, ValueError, KeyError):
        return -1


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def main():
    paths = sums.records(sys.argv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    import ttnn
    from tt_relion.resident import Resident
    clk = [aiclk()]
    dev = ttnn.open_device(device_id=0)
    res = Resident(dev)
    worst, walls, done = {}, [], 0
    try:
        for b0 in range(0, len(paths), batch):
            rs = [sums.load(p) for p in paths[b0:b0 + batch]]
            r = rs[0]
            nx, ny, maxR, P = r["imgX"], r["imgY"], r["maxR"], r["image_size"]
            p = np.arange(P)
            x, iy = p % nx, p // nx
            y = np.where((iy > maxR) & (iy >= ny - maxR), iy - ny, iy)
            ires = r["Mresol_fine"].astype(np.int64)
            shells = r["image_current_size"] // 2 + 1
            assert all(q["image_size"] == P and np.array_equal(q["Mresol_fine"], r["Mresol_fine"]) for q in rs)
            mdl = np.ascontiguousarray(np.asarray(r["mdl"], np.float32).reshape(-1, 2))
            res.set_model("m", mdl, r["mdlX"], r["mdlY"], r["mdlZ"], r["mdlInitY"], r["mdlInitZ"], r["maxR2_padded"],
                          np.float32(r["padding_factor"]))
            wo = [sums._weights(q) for q in rs]
            cols = [np.flatnonzero(w.any(0)) for w, _ in wo]       # the translations with a significant pair
            eul = np.concatenate([q["eulers"].reshape(-1, 9)[o] for q, (_, o) in zip(rs, wo)])
            on = np.array([len(o) for _, o in wo])
            g = np.stack([(q["ctfs"] if q["refs_are_ctf_corrected"] else np.full(P, q["part_scale"])).astype(np.float32) for q in rs])
            xr, xi = np.stack([q["Fimg_real"] for q in rs]), np.stack([q["Fimg_imag"] for q in rs])
            prof = None
            if b0 and os.environ.get("PROFILE"):        # where a warm batch's wall goes
                import cProfile
                prof = cProfile.Profile()
                prof.enable()
            t0 = time.time()
            got = res.wavg_shells("s", x.astype(np.float32), y.astype(np.float32), ires, shells, eul, on,
                                  [w[:, c] for (w, _), c in zip(wo, cols)], xr, xi, g,
                                  [q["trans_x"].astype(np.float64)[c] for q, c in zip(rs, cols)],
                                  [q["trans_y"].astype(np.float64)[c] for q, c in zip(rs, cols)])
            dt = time.time() - t0
            if prof is not None:
                import pstats
                prof.disable()
                pstats.Stats(prof, stream=sys.stderr).sort_stats("cumulative").print_stats(18)
            if b0:
                walls.append(dt)
                done += len(rs)
            clk.append(aiclk())
            for q, (parts, XA, AA) in zip(rs, got):
                rXA, rAA, rX2 = sums.wavg_shells(q)
                ref = dict(parts=rAA - 2 * rXA + rX2, XA=rXA, AA=rAA)
                chip = dict(parts=parts, XA=XA, AA=AA)
                stock = {k: np.bincount(ires[ires > -1], q["wdiff2s_" + k].astype(np.float64)[ires > -1], shells) for k in ref}
                row = {f"{k}_{n}": rel(v[k], ref[k]) for k in ref for n, v in (("chip", chip), ("relion", stock))}
                print(q["part_id"], "orientations", len(sums._weights(q)[1]), "translations", int(sums._weights(q)[0].any(0).sum()),
                      " ".join(f"{k}={v:.2e}" for k, v in row.items()), flush=True)
                for k, v in row.items():
                    worst[k] = max(worst.get(k, 0), v)
            print(f"batch {b0 // batch} particles {len(rs)} wall {dt:.3f} s aiclk {clk[-1]} load1 {open('/proc/loadavg').read().split()[0]}", flush=True)
    finally:
        ttnn.close_device(dev)
    print(f"worst over {len(paths)}:", " ".join(f"{k}={v:.2e}" for k, v in worst.items()))
    if done:
        print(f"wall per particle after the first batch: {1e3 * sum(walls) / done:.1f} ms over {done} (host fold and image build "
              f"included, every orientation against every translation that has a significant pair); AICLK min {min(clk)} max {max(clk)}")


if __name__ == "__main__":
    main()
