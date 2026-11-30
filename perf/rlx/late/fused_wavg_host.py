#!/usr/bin/env python3
"""fused_wavg_host.py <record dir> [n]: is the fused chip wavg admissible? Host emulation against float64.

The fused form takes wavg's shell sums from the fine pass's own lane sums: the core adds
fp32(|g ctf ref - g S_t X|^2) with g = sqrt(Minvsigma2 / 2) into lanes that each lie in one shell, plus one zero
image a particle. The host then has, in float64,
    parts_s = (2 / Minv_s) sum_ot w' lanes(o, t)     AA_s = (2 / Minv_s) sum_o sw_o lanes(o, zero)
    XA_s = (AA_s + X2_s - parts_s) / 2
Here the lanes are emulated in numpy: operands and every product and sum on the core in float32, NC pixels a lane
added in order. Per record: relative L2 of parts / XA / AA over the shells against tt_relion/sums.py (float64),
next to RELION's own float32 kernel folded the same way, and the shells the form cannot give (Minv_s = 0 with
pixels inside, or Minvsigma2 not constant over the shell).
"""
import sys

import numpy as np
import torch

from tt_relion import sums
from tt_relion.relion import _project

f32 = np.float32


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def one(path, NC=28):
    r = sums.load(path)
    nx, ny, maxR, P = r["imgX"], r["imgY"], r["maxR"], r["image_size"]
    p = np.arange(P)
    x, iy = p % nx, p // nx
    y = np.where((iy > maxR) & (iy >= ny - maxR), iy - ny, iy)
    ires = r["Mresol_fine"].astype(np.int64)
    shells = r["image_current_size"] // 2 + 1
    pix = np.flatnonzero(ires > -1)
    pix = pix[np.argsort(ires[pix], kind="stable")]
    sh = ires[pix]
    w, o = sums._weights(r)
    e = torch.from_numpy(r["eulers"].reshape(-1, 9)[o])
    ref_r, ref_i = _project(torch, torch.from_numpy(r["mdl"]), torch.from_numpy(x.astype(f32)),
                            torch.from_numpy(y.astype(f32)), e, r["mdlX"], r["mdlY"], r["mdlZ"],
                            r["mdlInitY"], r["mdlInitZ"], r["maxR2_padded"], f32(r["padding_factor"]))
    ref = (ref_r.double() + 1j * ref_i.double()).numpy()[:, pix].astype(np.complex64)      # the core's projection, fp32
    ctf = r["ctfs"].astype(np.float64)[pix] if r["refs_are_ctf_corrected"] else np.full(len(pix), r["part_scale"])
    m = r["Minvsigma2s"].astype(np.float64)[pix]
    ms = np.zeros(shells)
    ms[sh] = m                                                                              # a shell's last pixel
    uneven = np.unique(sh[m != ms[sh]])
    dead = np.setdiff1d(np.flatnonzero(ms == 0), np.setdiff1d(np.arange(shells), sh))
    g = np.sqrt(m / 2)
    G = (g * ctf).astype(f32)
    X = (r["Fimg_real"].astype(np.float64) + 1j * r["Fimg_imag"])[pix]
    S = sums._phases(r, x[pix].astype(np.float64), y[pix].astype(np.float64))               # [T, kept]
    first = np.flatnonzero(np.r_[True, sh[1:] != sh[:-1]])
    k = np.arange(len(pix)) - np.repeat(first, np.diff(np.r_[first, len(pix)]))
    cut = np.flatnonzero(np.r_[True, (sh[1:] != sh[:-1]) | (k[1:] % NC == 0)])              # lane starts, in order
    lane_shell = sh[cut]

    def lanes(A):                    # A [kept] complex64 = g S_t X (0 for the zero image) -> [O, lanes] fp32 sums
        d = G * ref - A
        term = d.real * d.real + d.imag * d.imag                                            # fp32
        out = np.zeros((len(o), len(cut)), f32)
        n = np.diff(np.r_[cut, len(pix)])
        for j in range(NC):                                                                 # in pixel order, fp32 adds
            has = n > j
            out[:, has] += term[:, cut[has] + j]
        return out

    parts_l, aa_l = np.zeros(len(cut)), np.zeros(len(cut))
    for t in np.flatnonzero(w.any(0)):
        L = lanes((g * S[t] * X).astype(np.complex64)).astype(np.float64)
        parts_l += w[:, t] @ L
    aa_l = w.sum(1) @ lanes(np.complex64(0) * G).astype(np.float64)
    ok = ms > 0
    scale = np.where(ok, 2 / np.where(ok, ms, 1), 0)
    parts = np.bincount(lane_shell, parts_l, shells) * scale
    AA = np.bincount(lane_shell, aa_l, shells) * scale
    XA_ref, AA_ref, X2 = sums.wavg_shells(r)
    XA = (AA + X2 - parts) / 2
    parts_ref = AA_ref - 2 * XA_ref + X2
    in_shell = ires > -1
    rl = [np.bincount(ires[in_shell], r["wdiff2s_" + n].astype(np.float64)[in_shell], shells) for n in ("parts", "XA", "AA")]
    return ([rel(a[ok], b[ok]) for a, b in ((parts, parts_ref), (XA, XA_ref), (AA, AA_ref))],
            [rel(a, b) for a, b in zip(rl, (parts_ref, XA_ref, AA_ref))], len(dead), len(uneven), int(w.astype(bool).sum()))


if __name__ == "__main__":
    recs = sums.records(sys.argv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else 12]
    worst = np.zeros((2, 3))
    for path in recs:
        f, rl, dead, uneven, pairs = one(path)
        worst = np.maximum(worst, [f, rl])
        print(path.split(".")[-2], "fused parts %.2e XA %.2e AA %.2e | relion %.2e %.2e %.2e | shells Minv=0 %d uneven %d pairs %d"
              % (*f, *rl, dead, uneven, pairs), flush=True)
    print("worst of %d: fused parts %.2e XA %.2e AA %.2e | relion %.2e %.2e %.2e" % (len(recs), *worst[0], *worst[1]))
