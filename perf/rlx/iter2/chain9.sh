#!/bin/bash
# rlx-iter2: rerun noise of the final iteration. f1b is f1 again (it027 + the final all-data iteration from full5's it026,
# every 8th particle, lever on): chain6's f0 / f1 differ in 1 pose row and 2.6e-5 in the final half maps, and a chip arm
# is not bit-reproducible, so the same pair of numbers is read between two arms with the lever on.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-yc/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
arm f1b 8 1500 "$J" chips 026
cmp f1 f1b 027
say "cmp f1 f1b final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f1/run_data.star $I/runs/f1b/run_data.star 2>&1 | tr '\n' ' ')"
say "map f1 f1b final: $($PY - $I/runs/f1 $I/runs/f1b <<'PYEOF' 2>&1 | tr '\n' ' '
import sys, numpy as np
def rd(p):
    h = np.fromfile(p, dtype=np.int32, count=256)
    return np.fromfile(p, dtype=np.float32, offset=1024 + h[23]).astype(np.float64)
for n in ("run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc", "run_class001.mrc"):
    a, b = rd(sys.argv[1] + "/" + n), rd(sys.argv[2] + "/" + n); a0, b0 = a - a.mean(), b - b.mean()
    print(n, "relative L2 %.3e" % (np.linalg.norm(a - b) / np.linalg.norm(a)),
          "1 - corr %.3e;" % (1 - a0.dot(b0) / np.linalg.norm(a0) / np.linalg.norm(b0)))
PYEOF
)"
rm -f $I/runs/f1b/run_it*_half?_class001.mrc
say "chain9 done"
