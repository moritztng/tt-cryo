#!/usr/bin/env python3
"""fused_wavg_path.py <record dir> [n] [origin]: the rank's fused wavg path (relion._wavg_fused) against float64, no chip.

Per sums record (TT_RELION_RECORD_SUMS) the fine pass's side is built as RELION hands it over (float32: the image
over g where |g| > 1e-8, the weight Minvsigma2 g^2) and its shell rows are made here in float64 from the float32
projection, so what is measured is the path alone: the match tests, Minvsigma2 / 2 taken back from the weights, the
pixels with |g| <= 1e-8 and XA from the identity. The chip's own rounding of the rows is fused_wavg_chip.py's.
Prints per record the relative L2 of parts / XA / AA against tt_relion/sums.py with RELION's float32 kernel beside,
then the worst and the particles the path declined.
"""
import sys

import numpy as np
import torch

from tt_relion import relion, sums

f32 = np.float32


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


ORIGIN = "origin" in sys.argv[3:]       # the fine pass as RELION runs it: no weight on the origin pixel


def one(path):
    r = sums.load(path)
    nx, ny, maxR, P = r["imgX"], r["imgY"], r["maxR"], r["image_size"]
    p = np.arange(P)
    x, iy = p % nx, p // nx
    y = np.where((iy > maxR) & (iy >= ny - maxR), iy - ny, iy)
    ires = r["Mresol_fine"].astype(np.int32)
    S = r["image_current_size"] // 2 + 1
    O, T = r["orientation_num"], r["translation_num"]
    wo, o = sums._weights(r)
    w = np.zeros((O, T))
    w[o] = wo
    g = (r["ctfs"] if r["refs_are_ctf_corrected"] else np.full(P, r["part_scale"])).astype(f32)
    live = (np.abs(g) > 1e-8) & (ires > -1)
    gs = np.where(live, g, 1).astype(f32)
    re, im = r["Fimg_real"].astype(f32), r["Fimg_imag"].astype(f32)
    ir, ii = (np.where(live, a / gs, 0).astype(f32) for a in (re, im))
    c = np.where(live, r["Minvsigma2s"].astype(f32) * gs * gs, 0).astype(f32)
    c[0] *= not ORIGIN
    trans = np.flatnonzero(w.any(0)).astype(np.uint64)                  # the fine pass scores a subset of the translations
    tx, ty = r["trans_x"].astype(f32), r["trans_y"].astype(f32)
    ref_r, ref_i = relion._project(torch, torch.from_numpy(r["mdl"]), torch.from_numpy(x.astype(f32)),
                                   torch.from_numpy(y.astype(f32)), torch.from_numpy(r["eulers"].reshape(-1, 9)[o]),
                                   r["mdlX"], r["mdlY"], r["mdlZ"], r["mdlInitY"], r["mdlInitZ"], r["maxR2_padded"],
                                   f32(r["padding_factor"]))
    ref = (ref_r.double() + 1j * ref_i.double()).numpy()[:, live]
    X = (ir.astype(np.float64) + 1j * ii)[live]
    ph = np.exp(1j * (tx[trans.astype(int), None].astype(np.float64) * x[live] + ty[trans.astype(int), None].astype(np.float64) * y[live]))
    rows = np.zeros((O, len(trans) + 1, S))
    half = c[live].astype(np.float64) / 2
    for k, A in enumerate(list(ph * X) + [0 * X]):
        d = np.abs(ref - A) ** 2 * half
        rows[o, k] = np.stack([np.bincount(ires[live], v, S) for v in d])
    item = dict(rows=rows, w=c, trans=trans, tx=tx[trans.astype(int)], ty=ty[trans.astype(int)], ir=ir, ii=ii)
    mdl = np.ascontiguousarray(r["mdl"], f32)
    got = relion._wavg_fused(item, w, g, ires, S, re, im, tx, ty,
                             ref0=relion._origin_voxel(memoryview(mdl).cast("B"), r["mdlX"], r["mdlY"], r["mdlInitY"], r["mdlInitZ"]))
    if got is None:
        return None
    rXA, rAA, rX2 = sums.wavg_shells(r)
    ref64 = (rAA - 2 * rXA + rX2, rXA, rAA)
    sh = ires > -1
    stock = [np.bincount(ires[sh], r["wdiff2s_" + n].astype(np.float64)[sh], S) for n in ("parts", "XA", "AA")]
    s0 = ires[0]                            # the origin's shell, on its own: one shell of 130 hides in the L2
    return ([rel(a, b) for a, b in zip(got, ref64)], [rel(a, b) for a, b in zip(stock, ref64)], int((sh & ~live).sum()),
            [abs(a[s0] - b[s0]) / abs(b[s0]) for a, b in zip(got, ref64)])


if __name__ == "__main__":
    recs = sums.records(sys.argv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    worst, declined, w0 = np.zeros((2, 3)), 0, np.zeros(3)
    for path in recs:
        got = one(path)
        if got is None:
            declined += 1
            print(path.split(".")[-2], "declined", flush=True)
            continue
        worst = np.maximum(worst, got[:2])
        w0 = np.maximum(w0, got[3])
        print(path.split(".")[-2], "path parts %.2e XA %.2e AA %.2e | relion %.2e %.2e %.2e | pixels |g| <= 1e-8: %d | origin shell %.1e %.1e %.1e"
              % (*got[0], *got[1], got[2], *got[3]), flush=True)
    print("worst of %d: path parts %.2e XA %.2e AA %.2e | relion %.2e %.2e %.2e | declined %d"
          % (len(recs), *worst[0], *worst[1], declined))
    print("origin pixel %s; its shell, worst parts %.1e XA %.1e AA %.1e" % ("unweighted in the fine pass" if ORIGIN else "weighted", *w0))
