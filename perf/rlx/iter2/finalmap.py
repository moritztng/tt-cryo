"""Final maps of two arms: relative L2 and 1 - corr of the unfiltered half maps and the joined map.

usage: finalmap.py RUN_A RUN_B
"""
import sys
import numpy as np


def rd(p):
    h = np.fromfile(p, dtype=np.int32, count=256)
    return np.fromfile(p, dtype=np.float32, offset=1024 + h[23]).astype(np.float64)


for n in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc"):
    a, b = rd(sys.argv[1] + "/" + n), rd(sys.argv[2] + "/" + n)
    a0, b0 = a - a.mean(), b - b.mean()
    print(n, "relative L2 %.3e" % (np.linalg.norm(a - b) / np.linalg.norm(a)),
          "1 - corr %.3e;" % (1 - a0.dot(b0) / np.linalg.norm(a0) / np.linalg.norm(b0)))
