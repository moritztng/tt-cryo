# FSC(combined map, sum of its own unfiltered halves) for any run dirs
import sys, numpy as np
sys.path.insert(0, "perf/rlx")
from fsc import read, fsc
for d in sys.argv[1:]:
    try:
        m, px = read(d + "/run_class001.mrc"); s = read(d + "/run_half1_class001_unfil.mrc")[0] + read(d + "/run_half2_class001_unfil.mrc")[0]
    except Exception as e:
        print(d, "skip", repr(e)[:80]); continue
    c = fsc(m, s); n = len(c)
    print("%-28s box %d: " % (d, m.shape[0]) + " ".join("s%d %.4f" % (k, c[k]) for k in (n // 6, n // 3, n // 2, 2 * n // 3, 5 * n // 6, n - 1)))
