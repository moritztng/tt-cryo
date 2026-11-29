#!/usr/bin/env python3
"""mapcmp.py <iteration> <reference run dir> <run dir>...: each run's half maps against the reference's.
Prints relative L2, the least-squares scale of the run on the reference, the relative L2 left after that scale,
and 1 - correlation. A difference that is only a scale says the two runs summed different total weight."""
import sys
import numpy as np

it, ref, runs = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
m = lambda d, h: np.fromfile("%s/run_it%03d_half%d_class001.mrc" % (d, it, h), np.float32, offset=1024).astype(np.float64)
for d in runs:
    for h in (1, 2):
        r, a = m(ref, h), m(d, h)
        s = (r @ a) / (r @ r)
        print("%s half%d vs %s: relative L2 %.3e, scale - 1 %+.3e, after scale %.3e, 1 - corr %.3e" % (
            d, h, ref, np.linalg.norm(a - r) / np.linalg.norm(r), s - 1, np.linalg.norm(a - s * r) / np.linalg.norm(r), 1 - np.corrcoef(a, r)[0, 1]))
