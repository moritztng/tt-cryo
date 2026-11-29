# PROTOCOL gate: FSC(TT, GPU seed 0) at every shell up to the reported resolution >= worst GPU seed-pair FSC - 0.02
import sys, numpy as np
sys.path.insert(0, "perf/rlx")
from fsc import read, fsc
R = "runs/"
for m in ("run_class001.mrc", "run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc"):
    g = [read(R + "ref_gpu_full_s%d/%s" % (i, m)) for i in range(3)]
    t, px = read(R + "full4_L2/" + m)
    n = t.shape[0]; res = 3.237584; top = int(n * px / res)
    pair = np.minimum.reduce([fsc(g[0][0], g[1][0]), fsc(g[0][0], g[2][0]), fsc(g[1][0], g[2][0])])
    c = fsc(g[0][0], t)
    d = (c - pair)[1:top + 1]; k = int(np.argmin(d)) + 1
    print("%s shells 1-%d (to %.2f A): min FSC(TT,s0) %.4f, worst margin vs worst seed pair %+.4f at shell %d (%.2f A: TT %.4f pair %.4f) %s; to Nyquist: min margin %+.4f at shell %d"
          % (m, top, n * px / top, c[1:top + 1].min(), d.min(), k, n * px / k, c[k], pair[k], "PASS" if d.min() >= -0.02 else "FAIL",
             (c - pair)[1:].min(), int(np.argmin((c - pair)[1:])) + 1))
