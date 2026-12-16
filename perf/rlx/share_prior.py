#!/usr/bin/env python3
"""share_prior.py DATA_STAR SAMPLING_STAR: fraction of it025 coarse projections that prior-sorted batches could share.

Reproduces RELION's local-search selection (healpix_sampling.cpp selectOrientationsWithNonZeroPriorProbability):
a direction is kept if its angle to the prior direction is < 3 sigma, a psi if |dpsi| < 3 sigma (C1, sigma 0.46875
at it024). A projection is keyed by (direction index, psi index, half-set), since each half-set has its own map and
the projection does not depend on the translation or CTF. Reports 1 - unique/total for: the whole half-set on one
device (an infinite cache, the absolute bound), one chip's share (half of a half-set), and prior-sorted batches of B.
"""
import sys
import numpy as np
from scipy.spatial import cKDTree

SIG = 0.46875
CUT = 3 * SIG


def star_loop(path, block):
    cols, rows, inb, inloop = [], [], False, False
    for line in open(path):
        s = line.strip()
        if s.startswith("data_"):
            if inloop and rows:
                break
            inb, inloop = s == block, False
            continue
        if not inb:
            continue
        if s.startswith("loop_"):
            inloop = True
        elif s.startswith("_rln"):
            cols.append(s.split()[0])
        elif inloop and s and not s.startswith("#"):
            rows.append(s.split())
    return cols, rows


def unitvec(rot, tilt):
    r, t = np.radians(rot), np.radians(tilt)
    return np.stack([np.cos(r) * np.sin(t), np.sin(r) * np.sin(t), np.cos(t)], -1)


def main(data, samp):
    _, drows = star_loop(samp, "data_sampling_directions")
    dirs = np.array(drows, float)
    dv = unitvec(dirs[:, 0], dirs[:, 1])
    tree = cKDTree(dv)
    psis = np.arange(0, 360, SIG)
    cols, prow = star_loop(data, "data_particles")
    ci = {c: i for i, c in enumerate(cols)}
    P = np.array([[float(r[ci[c]]) for c in ("_rlnAngleRot", "_rlnAngleTilt", "_rlnAnglePsi")] for r in prow])
    half = np.array([int(r[ci["_rlnRandomSubset"]]) for r in prow])
    pv = unitvec(P[:, 0], P[:, 1])
    chord = 2 * np.sin(np.radians(CUT) / 2)
    near = tree.query_ball_point(pv, chord)
    nearest = tree.query(pv)[1]
    keys, n_or = [], []
    for i in range(len(P)):
        d = np.array(near[i], int)
        ang = np.degrees(np.arccos(np.clip(dv[d] @ pv[i], -1, 1)))
        d = d[ang < CUT]
        dp = np.abs(((psis - P[i, 2]) + 180) % 360 - 180)
        p = np.nonzero(dp < CUT)[0]
        k = (d[:, None] * len(psis) + p[None, :]).ravel() * 2 + (half[i] - 1)
        keys.append(k)
        n_or.append(k.size)
    n_or = np.array(n_or)
    print(f"particles {len(P)}  coarse orientations/particle mean {n_or.mean():.1f} (min {n_or.min()} max {n_or.max()})")

    def shared(idx_groups):
        tot = uniq = 0
        for g in idx_groups:
            ks = np.concatenate([keys[j] for j in g])
            tot += ks.size
            uniq += np.unique(ks).size
        return 1 - uniq / tot

    halves = [np.nonzero(half == h)[0] for h in (1, 2)]
    print(f"whole half-set on one device (infinite cache): shared {100 * shared(halves):.2f} %")
    # 4 followers, 2 per half-set: each chip sees half of one half-set (RELION hands out particles in order).
    chips = [h[k::2] for h in halves for k in (0, 1)]
    print(f"one chip's particles (infinite cache per chip): shared {100 * shared(chips):.2f} %")
    # Prior sort: healpix-nested index of the nearest direction (locality-preserving), then psi.
    for name, key in (("dir,psi", lambda c: np.lexsort((P[c, 2], nearest[c]))),
                      ("psi,dir", lambda c: np.lexsort((nearest[c], np.floor(P[c, 2] / 3)))),):
        for B in (12, 20, 48, 256):
            groups = []
            for c in chips:
                o = c[key(c)]
                groups += [o[j:j + B] for j in range(0, len(o), B)]
            print(f"prior-sorted batches key={name} B={B}: shared {100 * shared(groups):.2f} %")
    rng = np.random.default_rng(0)
    groups = []
    for c in chips:
        o = rng.permutation(c)
        groups += [o[j:j + 12] for j in range(0, len(o), 12)]
    print(f"random batches B=12 (today): shared {100 * shared(groups):.3f} %")


if __name__ == "__main__":
    main(*sys.argv[1:3])
