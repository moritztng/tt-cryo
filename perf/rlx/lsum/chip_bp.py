#!/usr/bin/env python3
"""chip_bp.py <record dir> [n]: a screen of RELION's back-projection on one chip, graded against float64.

RELION's backprojectRef3D adds, per significant orientation and image pixel, eight trilinear terms into a volume
(about 475k pixels = 3.8M terms per particle at it026 in the job, 70M voxels x real, imag, weight). The only
primitive the chip has for that is ttnn.scatter_add into a chip-resident tensor. This script measures what that
costs and what it returns, in three steps, each printed as it ends so a leg cut short still leaves numbers:

  1. semantics: a small scatter_add with repeated indices against numpy's add.at;
  2. scale: scatter_add of E terms into V voxels for growing E and V, seconds per call after a warm call, split into
     upload of (index, source), the op, and the wait for the device;
  3. the record: for the first n particles of the sums records the terms are formed on the host exactly as the
     float64 reference forms them (tt_relion/sums.py: backproject), rounded to float32, and scattered into the
     largest resident volume step 2 found working (the whole volume, else the particle's own voxels renumbered).
     Per particle: seconds, and the relative L2 of the three sums against the float64 volume next to RELION's.

The host work of step 3 (forming indices and terms) is NOT what a port would do; it is left out of the chip
seconds so that the number is the lower bound of a chip splat: upload + scatter + wait.
AICLK is sampled around every step (AICLK_NODE), load1 printed with every timing line.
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


def load1():
    return open("/proc/loadavg").read().split()[0]


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def say(*a):
    print(*a, flush=True)


def terms(r):
    """The splat of one particle as (voxel index [E] int64, real, imag, weight [E] float64): sums.backproject's terms."""
    nx, ny = r["imgX"], r["imgY"]
    pix = np.arange(r["image_size"])
    x, iy = pix % nx, pix // nx
    half = ny // 2
    y = np.where(iy > half, iy - ny, iy)
    keep = x < np.sqrt((half * half - y * y).astype(np.float32)).astype(np.int64)
    pix, x, y = pix[keep], x[keep], y[keep]
    w, o = sums._weights(r)
    ctf = r["ctfs"].astype(np.float64)[pix]
    m = r["Minvsigma2s"].astype(np.float64)[pix]
    N = (r["Fimg_nomask_real"].astype(np.float64) + 1j * r["Fimg_nomask_imag"])[pix]
    gain = m if r["ctf_premultiplied"] else m * ctf
    B = (w @ sums._phases(r, x, y)) * (gain * N)
    F = w.sum(1)[:, None] * (gain * ctf)
    f32 = np.float32
    e = r["eulers"].reshape(-1, 9)[o]
    pf = f32(r["bp_padding_factor"])
    xf, yf = x.astype(f32), y.astype(f32)
    xp = (e[:, 0:1] * xf + e[:, 1:2] * yf) * pf
    yp = (e[:, 3:4] * xf + e[:, 4:5] * yf) * pf
    zp = (e[:, 6:7] * xf + e[:, 7:8] * yf) * pf
    F = np.where(xp * xp + yp * yp + zp * zp > int(f32(r["bp_maxR2"]) * pf * pf), 0, F)
    neg = xp < 0
    xp, yp, zp = (np.where(neg, -c, c) for c in (xp, yp, zp))
    B = np.where(neg, np.conj(B), B)
    use = F > 0
    xp, yp, zp, B, F = xp[use], yp[use], zp[use], B[use], F[use]
    x0, y0, z0 = np.floor(xp), np.floor(yp), np.floor(zp)
    fx, fy, fz = ((c - c0).astype(np.float64) for c, c0 in ((xp, x0), (yp, y0), (zp, z0)))
    mx, my = r["bp_mdlX"], r["bp_mdlY"]
    base = ((z0.astype(np.int64) - r["bp_mdlInitZ"]) * my + y0.astype(np.int64) - r["bp_mdlInitY"]) * mx + x0.astype(np.int64)
    idx, re, im, wt = [], [], [], []
    for dz, gz in ((0, 1 - fz), (1, fz)):
        for dy, gy in ((0, 1 - fy), (1, fy)):
            for dx, gx in ((0, 1 - fx), (1, fx)):
                g = gz * gy * gx
                idx.append(base + (dz * my + dy) * mx + dx)
                re.append(g * B.real)
                im.append(g * B.imag)
                wt.append(g * F)
    return np.concatenate(idx), np.concatenate(re), np.concatenate(im), np.concatenate(wt)


class Chip:
    def __init__(self):
        import torch
        import ttnn
        self.torch, self.ttnn = torch, ttnn
        self.dev = ttnn.open_device(device_id=0)

    def zeros(self, v):
        return self.ttnn.zeros([1, 1, 1, v], dtype=self.ttnn.float32, layout=self.ttnn.ROW_MAJOR_LAYOUT, device=self.dev)

    def up(self, a, dtype):
        t = self.torch.from_numpy(np.ascontiguousarray(a).reshape(1, 1, 1, -1))
        return self.ttnn.from_torch(t, dtype=dtype, layout=self.ttnn.ROW_MAJOR_LAYOUT, device=self.dev)

    def scatter(self, vol, idx, src):
        """vol + scatter of src at idx; returns (new volume, seconds upload, seconds op + wait)."""
        t0 = time.time()
        i = self.up(idx.astype(np.int32), self.ttnn.int32)
        s = self.up(src.astype(np.float32), self.ttnn.float32)
        t1 = time.time()
        out = self.ttnn.scatter_add(vol, 3, i, s)
        self.ttnn.synchronize_device(self.dev)
        t2 = time.time()
        self.ttnn.deallocate(i)
        self.ttnn.deallocate(s)
        return out, t1 - t0, t2 - t1

    def down(self, t):
        return self.ttnn.to_torch(t).numpy().reshape(-1).astype(np.float64)


def main():
    paths = sums.records(sys.argv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 4]
    say("AICLK before open", aiclk(), "load1", load1())
    c = Chip()
    rng = np.random.default_rng(0)
    try:
        # 1. semantics
        try:
            v, e = 1000, 5000
            idx, src = rng.integers(0, v, e), rng.standard_normal(e).astype(np.float32)
            want = np.zeros(v)
            np.add.at(want, idx, src.astype(np.float64))
            vol = c.zeros(v)
            out, _, _ = c.scatter(vol, idx, src)
            got = c.down(out)
            say("step 1 semantics: V=%d E=%d (repeated indices) rel L2 against add.at %.3e, nonzero voxels got %d want %d" % (
                v, e, rel(got, want), int((got != 0).sum()), int((want != 0).sum())))
            sem_ok = rel(got, want) < 1e-5
        except Exception as ex:                                  # noqa: BLE001 (a screen: report and go on)
            say("step 1 FAILED: %s: %s" % (type(ex).__name__, str(ex)[:600]))
            sem_ok = False
        # 2. scale
        biggest = 0
        r0 = sums.load(paths[0])
        nvol = r0["bp_mdlX"] * r0["bp_mdlY"] * r0["bp_mdlZ"]
        del r0
        for v, e in ((1 << 20, 1 << 17), (1 << 20, 1 << 20), (1 << 24, 1 << 20), (1 << 24, 1 << 22), (1 << 26, 1 << 22),
                     (nvol, 1 << 22), (nvol, 1 << 23)):
            try:
                idx, src = rng.integers(0, v, e), rng.standard_normal(e).astype(np.float32)
                vol = c.zeros(v)
                out, _, _ = c.scatter(vol, idx, src)             # warm: holds the program's compile
                c.ttnn.deallocate(vol)
                t = []
                for _ in range(2):
                    nxt, tu, to = c.scatter(out, idx, src)
                    c.ttnn.deallocate(out)
                    out = nxt
                    t.append((tu, to))
                c.ttnn.deallocate(out)
                say("step 2 scale: V=%d E=%d upload %.4f s, scatter + wait %.4f s (best of 2) -> %.1f ns per term; AICLK %d load1 %s" % (
                    v, e, min(x[0] for x in t), min(x[1] for x in t), 1e9 * min(x[0] + x[1] for x in t) / e, aiclk(), load1()))
                biggest = v
            except Exception as ex:                              # noqa: BLE001
                say("step 2 FAILED at V=%d E=%d: %s: %s" % (v, e, type(ex).__name__, str(ex)[:600]))
                break
        # 3. the record
        worst, secs = {}, []
        for k, path in enumerate(paths):
            r = sums.load(path)
            idx, re, im, wt = terms(r)
            n = r["bp_mdlX"] * r["bp_mdlY"] * r["bp_mdlZ"]
            ref = sums.backproject(r)
            rec = sums.recorded_backprojection(r)
            whole = biggest >= n
            if whole:
                at, v = idx, n
            else:                                                # the particle's own voxels, renumbered
                uniq, at = np.unique(idx, return_inverse=True)
                v = len(uniq)
            try:
                got, tu, to = [], 0.0, 0.0
                for src in (re, im, wt):
                    vol = c.zeros(v)
                    out, a, b = c.scatter(vol, at, src)
                    tu, to = tu + a, to + b
                    g = c.down(out)
                    c.ttnn.deallocate(vol)
                    c.ttnn.deallocate(out)
                    if not whole:
                        full = np.zeros(n)
                        full[uniq] = g
                        g = full
                    got.append(g)
                row = dict(bp_data=rel(got[0] + 1j * got[1], ref[0] + 1j * ref[1]), bp_weight=rel(got[2], ref[2]))
                own = dict(bp_data=rel(rec[0] + 1j * rec[1], ref[0] + 1j * ref[1]), bp_weight=rel(rec[2], ref[2]))
                for q in row:
                    worst[q] = max(worst.get(q, 0.0), row[q])
                    worst[q + "_relion"] = max(worst.get(q + "_relion", 0.0), own[q])
                if k:
                    secs.append(tu + to)
                say("step 3 particle=%d terms=%d voxels=%d (%s) upload %.4f s scatter + wait %.4f s data chip %.3e relion %.3e weight chip %.3e relion %.3e AICLK %d load1 %s" % (
                    r["part_id"], len(idx), v, "whole volume" if whole else "own voxels renumbered", tu, to,
                    row["bp_data"], own["bp_data"], row["bp_weight"], own["bp_weight"], aiclk(), load1()))
            except Exception as ex:                              # noqa: BLE001
                say("step 3 FAILED particle %d: %s: %s" % (r["part_id"], type(ex).__name__, str(ex)[:600]))
                break
        if secs:
            say("step 3 worst: " + " ".join("%s=%.3e" % kv for kv in sorted(worst.items())))
            say("step 3 chip seconds per particle after the first (three scatters: upload + op + wait; host term building and readback left out): mean %.1f ms over %d" % (
                1e3 * float(np.mean(secs)), len(secs)))
        say("screen done semantics_ok=%s biggest_volume=%d AICLK after %d" % (sem_ok, biggest, aiclk()))
    finally:
        c.ttnn.close_device(c.dev)


if __name__ == "__main__":
    main()
