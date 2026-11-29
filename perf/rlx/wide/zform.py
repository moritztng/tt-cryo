#!/usr/bin/env python3
"""zform.py <record dir> [n]: float32 error of the shared-Z form of wavg_ref3D against the float64 reference.

RELION walks every significant (orientation, translation) pair in both kernels. The Z form makes
Z[o] = sum_t w'[o, t] S[t] X once per orientation and takes XA = Re(R conj Z), AA = sw |R|^2 and
parts = AA - 2 XA + sw |X|^2 from it. The last is a difference of large terms, so this prints, per record, the
relative L2 against float64 (tt_relion.sums.wavg) of RELION's own float32 record and of the Z form in float32,
for the per-pixel sums and for the shells RELION keeps of them.
"""
import sys

import numpy as np
import torch

from tt_relion import sums
from tt_relion.relion import _project

f4 = np.float32


def zform32(r):
    nx, ny, maxR = r["imgX"], r["imgY"], r["maxR"]
    pix = np.arange(r["image_size"])
    x, iy = pix % nx, pix // nx
    wrapped = iy >= ny - maxR
    y = np.where((iy > maxR) & wrapped, iy - ny, iy)
    walked = (iy <= maxR) | wrapped | (x == maxR)
    w = r["weights"].reshape(r["orientation_num"], r["translation_num"])
    w = np.where(w >= f4(r["significant_weight"]), w, f4(0)) * (f4(1) / f4(r["weight_norm"]))
    o = np.flatnonzero(w.any(1)); w = w[o].astype(f4)
    e = torch.from_numpy(r["eulers"].reshape(-1, 9)[o])
    rr, ri = _project(torch, torch.from_numpy(r["mdl"]), torch.from_numpy(x.astype(f4)), torch.from_numpy(y.astype(f4)),
                      e, r["mdlX"], r["mdlY"], r["mdlZ"], r["mdlInitY"], r["mdlInitZ"], r["maxR2_padded"],
                      f4(r["padding_factor"]))
    scale = r["ctfs"].astype(f4) if r["refs_are_ctf_corrected"] else f4(r["part_scale"])
    rr, ri = rr.numpy().astype(f4) * scale, ri.numpy().astype(f4) * scale
    ph = (r["trans_x"].astype(f4)[:, None] * x.astype(f4) + r["trans_y"].astype(f4)[:, None] * y.astype(f4))
    c, s = np.cos(ph).astype(f4), np.sin(ph).astype(f4)
    xr, xi = r["Fimg_real"].astype(f4), r["Fimg_imag"].astype(f4)
    tr, ti = c * xr - s * xi, c * xi + s * xr                       # [T, P] shifted image, float32
    zr, zi = w @ tr, w @ ti                                         # float32 matmul [O, T] x [T, P]
    sw = w.sum(1, dtype=f4)[:, None]
    XA = (rr * zr + ri * zi).sum(0, dtype=f4)
    AA = (sw * (rr * rr + ri * ri)).sum(0, dtype=f4)
    X2 = (xr * xr + xi * xi) * sw.sum(dtype=f4)
    return ((AA - f4(2) * XA + X2) * walked, XA * walked, AA * walked)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / max(np.linalg.norm(b), 1e-300))


def main():
    worst = np.zeros((2, 4))
    for path in sums.records(sys.argv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else None]:
        r = sums.load(path)
        ref = sums.wavg(r)
        rows = []
        for got in ((r["wdiff2s_parts"], r["wdiff2s_XA"], r["wdiff2s_AA"]), zform32(r)):
            shells = sums.post(r, *[np.asarray(g, np.float64) for g in got])[0]
            rows.append([rel(g, t) for g, t in zip(got, ref)] + [rel(shells, sums.post(r, *ref)[0])])
        worst = np.maximum(worst, rows)
    print("worst relative L2 against float64:  parts      XA         AA         noise shells")
    for name, row in zip(("RELION float32 record", "Z form in float32"), worst):
        print(f"  {name:<32}" + "  ".join(f"{v:9.2e}" for v in row))


if __name__ == "__main__":
    main()
