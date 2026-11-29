"""How long each chip took to take an iteration's model (its table build, upload and the wait for a place), per iteration:
the batches whose request took 0.5 s or more, from the TTB and TTP line pairs of a run with TT_RELION_BATCHLOG=1.
usage: ttmodel.py refine.log"""
import sys
ev, prev = [], None
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTB "):
        prev = ln.split()
    elif ln.startswith("TTP ") and prev:
        f = ln.split()
        rr = float(f[3].split("=")[1])
        if rr >= 0.5 and f[1] == prev[5] and f[2] == prev[8]:
            ev.append((float(prev[1]), rr, int(f[2])))
        prev = None
ev.sort()
g = []
for t, rr, P in ev:
    if g and t - g[-1][-1][0] < 45:
        g[-1].append((t, rr, P))
    else:
        g.append([(t, rr, P)])
tot = 0
for i, e in enumerate(g):
    r = sorted(x[1] for x in e)
    tot += sum(r)
    print(f"group {i} t0 {e[0][0]:.0f} P {e[0][2]} chips {len(e)} min {r[0]:.1f} median {r[len(r)//2]:.1f} max {r[-1]:.1f} sum {sum(r):.0f} starts_within {e[-1][0]-e[0][0]:.1f}")
print(f"total chip-s {tot:.0f}")
