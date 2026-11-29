"""inp.py <record dir a> <record dir b>: field by field, are two sums records of the same particles bit-equal?"""
import sys, glob, os, collections, numpy as np
from tt_relion import sums
eq = collections.Counter(); worst = {}; n = 0
for f in sorted(glob.glob(sys.argv[1] + "/sums.*.bin")):
    pid = os.path.basename(f).split(".")[2]; g = glob.glob(sys.argv[2] + "/sums.*.%s.bin" % pid)
    if not g: continue
    r = sums.load(f); q = sums.load(g[0]); n += 1
    for k in r:
        x, y = r[k], q[k]
        if not (isinstance(x, np.ndarray) and x.size > 8): continue
        if x.shape == y.shape and x.tobytes() == y.tobytes(): eq[k] += 1
        else:
            d = float(np.linalg.norm(np.nan_to_num(x.astype(np.float64) - y)) / max(np.linalg.norm(np.nan_to_num(x.astype(np.float64))), 1e-300)) if x.shape == y.shape else float("inf")
            worst[k] = max(worst.get(k, 0.0), d); eq[k] += 0
print("particles", n)
for k in eq: print("%-22s bit-equal on %d of %d%s" % (k, eq[k], n, "" if eq[k] == n else "  worst rel diff %.2e" % worst[k]))
