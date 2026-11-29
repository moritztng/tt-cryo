#!/usr/bin/env python3
"""lanes.py <record dir> [n]: wavg's shell sums from the chip's direct squared-difference form, emulated in numpy.

The direct kernel (proj_rot with img) returns, per (orientation, translation), 1,024 float32 lane sums of
|g ref - A_t|^2, a lane adding the same slot of every 1,024-pixel chunk. RELION keeps only shell sums of wavg's three
per-pixel sums. So lay the pixels out with one shell per group of lanes, give the kernel g = ctf and A_t = S_t X for
the significant pairs plus one zero image per orientation, and fold on the host in float64:

    parts[s] = sum_ot w'[o, t] lanes(o, t)[s]        AA[s] = sum_o (sum_t w'[o, t]) lanes(o, zero)[s]
    XA[s]    = (AA[s] + X2[s] - parts[s]) / 2         X2[s] = sum_ot w' sum_px |X|^2, host only

This script does the kernel's float32 arithmetic in numpy (projection taken from the float64 reference and rounded
once, so the chip's own interpolation is not graded here) and compares the shell sums with the float64 reference,
next to RELION's own float32 loops folded the same way.
"""
import sys

import numpy as np
import torch

from tt_relion import sums
from tt_relion.relion import _project


def layout(ires, nc):
    """Slot (chunk, lane) of every in-shell pixel, one shell per run of lanes, and each lane's shell."""
    pix = np.flatnonzero(ires > -1)
    pix = pix[np.argsort(ires[pix], kind="stable")]
    shell = ires[pix]
    first = np.flatnonzero(np.r_[True, shell[1:] != shell[:-1]])
    k = np.arange(len(pix)) - np.repeat(first, np.diff(np.r_[first, len(pix)]))      # index within the shell
    lanes_per = -(-np.diff(np.r_[first, len(pix)]) // nc)
    lane0 = np.repeat(np.cumsum(np.r_[0, lanes_per[:-1]]), np.diff(np.r_[first, len(pix)]))
    lane = lane0 + k // nc
    assert lanes_per.sum() <= 1024, f"{lanes_per.sum()} lanes at {nc} chunks"
    lane_shell = np.full(1024, -1)
    lane_shell[lane] = shell
    return pix, k % nc, lane, lane_shell


def lane_sums(r, nc):
    """(parts, XA, AA) per shell from float32 lane sums, and the chunk count used."""
    f32 = np.float32
    nx, ny, maxR, P = r["imgX"], r["imgY"], r["maxR"], r["image_size"]
    p = np.arange(P)
    x, iy = p % nx, p // nx
    y = np.where((iy > maxR) & (iy >= ny - maxR), iy - ny, iy)
    ires = r["Mresol_fine"].astype(np.int64)
    pix, chunk, lane, lane_shell = layout(ires, nc)
    w, o = sums._weights(r)
    e = torch.from_numpy(r["eulers"].reshape(-1, 9)[o])
    rr, ri = _project(torch, torch.from_numpy(r["mdl"]), torch.from_numpy(x[pix].astype(f32)), torch.from_numpy(y[pix].astype(f32)),
                      e, r["mdlX"], r["mdlY"], r["mdlZ"], r["mdlInitY"], r["mdlInitZ"], r["maxR2_padded"], f32(r["padding_factor"]))
    g = (r["ctfs"][pix] if r["refs_are_ctf_corrected"] else np.full(len(pix), r["part_scale"])).astype(f32)
    gr, gi = rr.numpy().astype(f32) * g, ri.numpy().astype(f32) * g                # [O, pixels] float32, as the core's g ref
    X = (r["Fimg_real"].astype(np.float64) + 1j * r["Fimg_imag"])[pix]
    S = sums._phases(r, x[pix], y[pix])                                              # [T, pixels]
    shells = r["image_current_size"] // 2 + 1

    def fold(d2):                       # float32 [pixels] -> float64 [shells] through the lanes
        tiles = np.zeros((nc, 1024), f32)
        tiles[chunk, lane] = d2
        acc = tiles[0].copy()
        for c in range(1, nc):
            acc += tiles[c]             # the core adds chunk after chunk into one float32 tile
        return np.bincount(lane_shell[lane_shell > -1], acc[lane_shell > -1].astype(np.float64), shells)

    parts, AA = np.zeros(shells), np.zeros(shells)
    for j in range(len(o)):
        AA += w[j].sum() * fold(gr[j] * gr[j] + gi[j] * gi[j])
        for t in np.flatnonzero(w[j]):
            a = S[t] * X
            dr, di = gr[j] - a.real.astype(f32), gi[j] - a.imag.astype(f32)
            parts += w[j, t] * fold(dr * dr + di * di)
    X2 = np.bincount(ires[pix], np.abs(X) ** 2, shells) * w.sum()
    return parts, (AA + X2 - parts) / 2, AA


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def main():
    paths = sums.records(sys.argv[1])[:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    worst = {}
    for path in paths:
        r = sums.load(path)
        ires = r["Mresol_fine"].astype(np.int64)
        nc = next(n for n in range(-(-int((ires > -1).sum()) // 1024), 64) if (-(-np.bincount(ires[ires > -1]) // n)).sum() <= 1024)
        XA, AA, X2 = sums.wavg_shells(r)
        ref = dict(parts=AA - 2 * XA + X2, XA=XA, AA=AA)
        got = dict(zip(("parts", "XA", "AA"), lane_sums(r, nc)))
        shells = len(XA)
        stock = {k: np.bincount(ires[ires > -1], r["wdiff2s_" + k].astype(np.float64)[ires > -1], shells) for k in ref}
        row = {f"{k}_{n}": rel(v[k], ref[k]) for k in ref for n, v in (("lanes", got), ("relion", stock))}
        print(r["part_id"], "chunks", nc, " ".join(f"{k}={v:.2e}" for k, v in row.items()), flush=True)
        for k, v in row.items():
            worst[k] = max(worst.get(k, 0), v)
    print(f"worst over {len(paths)}:", " ".join(f"{k}={v:.2e}" for k, v in worst.items()))


if __name__ == "__main__":
    main()
