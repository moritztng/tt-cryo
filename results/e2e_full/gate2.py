# where does the combined-map gap come from: the data (sum of unfiltered halves) or the final joined reconstruction?
import sys, numpy as np
sys.path.insert(0, "perf/rlx")
from fsc import read, fsc
R = "runs/"; H = "run_half%d_class001_unfil.mrc"; C = "run_class001.mrc"
def hs(d): return read(R + d + "/" + H % 1)[0] + read(R + d + "/" + H % 2)[0]
dirs = ["ref_gpu_full_s0", "ref_gpu_full_s1", "ref_gpu_full_s2", "full4_L2"]
S = {d: hs(d) for d in dirs}; M = {d: read(R + d + "/" + C)[0] for d in dirs}
top = 149; sh = [60, 90, 114, 130, 149, 179]
def row(name, c): print("%-34s min<=149 %.4f | " % (name, c[1:top + 1].min()) + " ".join("s%d %.4f" % (k, c[k]) for k in sh))
pair = np.minimum.reduce([fsc(S[dirs[0]], S[dirs[1]]), fsc(S[dirs[0]], S[dirs[2]]), fsc(S[dirs[1]], S[dirs[2]])])
c = fsc(S[dirs[0]], S[dirs[3]])
row("halfsum worst GPU pair", pair); row("halfsum TT vs s0", c)
print("halfsum gate: worst margin %+.4f at shell %d" % ((c - pair)[1:top + 1].min(), int(np.argmin((c - pair)[1:top + 1])) + 1))
for d in dirs: row("combined vs own halfsum " + d[-5:], fsc(M[d], S[d]))
row("combined s0 vs s1", fsc(M[dirs[0]], M[dirs[1]])); row("combined s0 vs s2", fsc(M[dirs[0]], M[dirs[2]])); row("combined s1 vs s2", fsc(M[dirs[1]], M[dirs[2]])); row("combined TT vs s0", fsc(M[dirs[0]], M[dirs[3]]))
