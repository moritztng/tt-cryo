#!/usr/bin/env python3
"""fused_wavg_chip.py <record dir> [n] [batch]: wavg's shell sums from the fine pass's own program, on one chip.

Per batch of sums records (TT_RELION_RECORD_SUMS) the fine pass is run twice as RELION hands it over (the image
divided by the CTF, the weight Minvsigma2 ctf^2 / 2, every orientation against every translation): as it runs today
(Resident.d2_own, one total per pair) and with the shell rows (ires given). Per particle: relative L2 of parts / XA /
AA from the rows (Resident.wavg_rows) against float64 (tt_relion/sums.py), RELION's own float32 kernel beside it, and
the largest relative difference of the two d2 results. At the end the worst of each and the wall per particle of
both forms after the first batch, AICLK sampled between batches, load1.
"""
import os
import sys
import time

import numpy as np

from tt_relion import sums


def aiclk():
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
    worst, wall, done = {}, [0.0, 0.0], 0
    try:
        for b0 in range(0, len(paths), batch):
            rs = [sums.load(p) for p in paths[b0:b0 + batch]]
            r = rs[0]
            nx, ny, maxR, P = r["imgX"], r["imgY"], r["maxR"], r["image_size"]
            p = np.arange(P)
            x, iy = p % nx, p // nx
            y = np.where((iy > maxR) & (iy >= ny - maxR), iy - ny, iy).astype(np.float32)
            x = x.astype(np.float32)
            ires = r["Mresol_fine"].astype(np.int64)
            S = r["image_current_size"] // 2 + 1
            assert all(q["image_size"] == P and np.array_equal(q["Mresol_fine"], r["Mresol_fine"]) for q in rs)
            mdl = np.ascontiguousarray(np.asarray(r["mdl"], np.float32).reshape(-1, 2))
            res.set_model("m", mdl, r["mdlX"], r["mdlY"], r["mdlZ"], r["mdlInitY"], r["mdlInitZ"], r["maxR2_padded"],
                          np.float32(r["padding_factor"]))
            res.set_pixels(("f", P), x, y)
            f32 = np.float32
            g = np.stack([(q["ctfs"] if q["refs_are_ctf_corrected"] else np.full(P, q["part_scale"])).astype(f32) for q in rs])
            live = (np.abs(g) > 1e-8) & (ires > -1)                 # the pixels the fine pass weighs
            gs = np.where(live, g, 1).astype(f32)
            minv = np.stack([q["Minvsigma2s"].astype(f32) for q in rs])
            xr = np.where(live, np.stack([q["Fimg_real"] for q in rs]).astype(f32) / gs, 0).astype(f32)
            xi = np.where(live, np.stack([q["Fimg_imag"] for q in rs]).astype(f32) / gs, 0).astype(f32)
            w = np.where(live, minv * gs * gs * f32(0.5), 0).astype(f32)
            eul = np.concatenate([q["eulers"].reshape(-1, 9) for q in rs]).astype(f32)
            on = np.array([q["orientation_num"] for q in rs])
            nt = np.array([q["translation_num"] for q in rs])
            pn = np.repeat(np.arange(len(rs)), nt)
            tx = np.concatenate([q["trans_x"] for q in rs]).astype(f32)
            ty = np.concatenate([q["trans_y"] for q in rs]).astype(f32)
            t0 = time.time()
            base = res.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y)
            t1 = time.time()
            out, rows = res.d2_own(eul, on, xr, xi, w, tx, ty, pn, x, y, ires=ires, shells=S)
            t2 = time.time()
            if b0:
                wall, done = [wall[0] + t1 - t0, wall[1] + t2 - t1], done + len(rs)
            clk.append(aiclk())
            for j, q in enumerate(rs):
                wq, o = sums._weights(q)
                wf = np.zeros((on[j], nt[j]))
                wf[o] = wq
                X = q["Fimg_real"].astype(np.float64) ** 2 + q["Fimg_imag"].astype(np.float64) ** 2
                ms = np.zeros(S)
                ms[ires[live[j]]] = q["Minvsigma2s"].astype(np.float64)[live[j]]
                ok = ms > 0
                x2 = np.bincount(ires[ires > -1], X[ires > -1], S) * wf.sum()
                dead = (ires > -1) & ~live[j]                       # |ctf| <= 1e-8: the term is |X|^2, the host's
                parts, XA, AA = (np.where(ok, v, 0) for v in Resident.wavg_rows(rows[j], wf, np.where(ok, ms / 2, 1), x2))
                parts = parts + np.bincount(ires[dead], X[dead], S) * wf.sum()
                XA = np.where(ok, (AA + x2 - parts) / 2, 0)
                rXA, rAA, rX2 = sums.wavg_shells(q)
                ref = dict(parts=rAA - 2 * rXA + rX2, XA=rXA, AA=rAA)
                chip = dict(parts=parts, XA=XA, AA=AA)
                stock = {k: np.bincount(ires[ires > -1], q["wdiff2s_" + k].astype(np.float64)[ires > -1], S) for k in ref}
                row = {f"{k}_{n}": rel(v[k], ref[k]) for k in ref for n, v in (("chip", chip), ("relion", stock))}
                row["d2"] = float(np.abs(out[j] / base[j] - 1).max())
                print(q["part_id"], "orientations", on[j], "translations", nt[j], "pairs", int((wf > 0).sum()), "shells off", int((~ok).sum()),
                      "dead pixels", int(dead.sum()), " ".join(f"{k}={v:.2e}" for k, v in row.items()), flush=True)
                for k, v in row.items():
                    worst[k] = max(worst.get(k, 0), v)
            print(f"batch {b0 // batch} particles {len(rs)} fine {t1 - t0:.3f} s with rows {t2 - t1:.3f} s NC {res.pixsets[('f', P)][2]} -> "
                  f"{res.pixsets[('lanes', ('f', P))][2]} aiclk {clk[-1]} load1 {open('/proc/loadavg').read().split()[0]}", flush=True)
    finally:
        ttnn.close_device(dev)
    print(f"worst over {len(paths)}:", " ".join(f"{k}={v:.2e}" for k, v in worst.items()))
    if done:
        print(f"wall per particle after the first batch: fine {1e3 * wall[0] / done:.2f} ms, with shell rows {1e3 * wall[1] / done:.2f} ms over {done} "
              f"(host operand build included); AICLK min {min(clk)} max {max(clk)}")


if __name__ == "__main__":
    main()
