"""intervals.py REFINE_LOG: where the no-chip seconds of a job sit, from its TTIT lines (TT_RELION_ITER_CLOCK=1).

Sums over the iterations after the first and before the last (the last one printed apart):
  setup     leader's top -> x_setup
  trim      last follower's s_ref -> x_setup (reference in place on every follower; what follows is the heap trim and the barrier)
  close     last follower's last job -> last follower's x_close (sums into wsum, plans and bundle freed)
  M         fsc -> max on the leader's clock (rank 1 / 2 reconstruct)
  write     res -> write on the leader
"""
import re, sys

tt = {}
for line in open(sys.argv[1],errors="replace"):
    for rank,i,ph,t in re.findall(r"TTIT (\d+) (\d+) (\w+) (\d+\.\d+)",line):
        tt.setdefault(int(i),{}).setdefault(int(rank),{})[ph]=float(t)
def T(i,r,ph): return tt[i][r][ph]
its = sorted(tt)[1:-1]
trim = clo = wr = mx = se = 0
for i in its:
    F = [r for r in tt[i] if r]
    xs = T(i, 0, "x_setup")
    se += xs - T(i, 0, "top")
    if "s_ref" in tt[i][F[0]]:
        trim += xs - max(T(i, r, "s_ref") for r in F)
    clo += max(T(i, r, "x_close") for r in F) - max(T(i, r, "x_jobs") for r in F)
    mx += T(i, 0, "max") - T(i, 0, "fsc")
    wr += T(i, 0, "write") - T(i, 0, "res")
print(f"it{its[0]:03d}-it{its[-1]:03d}: setup {se:.1f}  trim {trim:.1f}  close {clo:.1f}  M {mx:.1f}  write {wr:.1f}")
i = sorted(tt)[-1]
print(f"it{i:03d}: setup {T(i, 0, 'x_setup') - T(i, 0, 'top'):.1f}")
for r in sorted(r for r in tt[i] if r):
    e = tt[i][r]
    if "s_ref" in e:
        print(f"  rank {r}: s_own {e['s_own'] - e['pre']:.1f}  s_ref {e['s_ref'] - e['s_own']:.1f}  x_setup {e['x_setup'] - e['s_ref']:.1f}")
