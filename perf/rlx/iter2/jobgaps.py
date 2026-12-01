"""Where a follower's chips stand still in one E-step, by job: from the TTJ lines (relion5-peer-memory, TT_RELION_ITER_CLOCK)
and the TTC batch lines. Every stretch >= min_gap s in which none of a rank's K chips works is cut at the job edges into
drain (job n still running, its last particles on the host), hand-out (job n returned, job n+1 not in hand yet),
ramp (job n+1 in hand, no batch yet) and in-job (anything else).
usage: jobgaps.py refine.log K iteration [min_gap_s [first_chip]]   (chips c of follower r: (r - 1) * K <= c - first_chip < r * K,
the order rankgaps.py assumes)"""
import sys
from collections import defaultdict
K, it = int(sys.argv[2]), int(sys.argv[3]); g0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
c0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
jobs, bat = defaultdict(list), defaultdict(list)
for ln in open(sys.argv[1], errors="replace"):
    f = ln.split()
    if ln.startswith("TTJ ") and len(f) == 7 and int(f[2]) == it:
        jobs[int(f[1])].append((float(f[5]), float(f[6])))
    elif ln.startswith("TTC ") and len(f) == 5:
        bat[(int(f[1]) - c0) // K + 1].append((float(f[2]), float(f[2]) + float(f[3])))
if not jobs: sys.exit(f"no TTJ lines for iteration {it}")
t0 = min(j[0][0] for j in map(sorted, jobs.values())); t1 = max(j[-1][1] for j in map(sorted, jobs.values()))
tot = defaultdict(float)
print(f"iteration {it}: {len(jobs)} followers, first job in hand -> last job out {t1 - t0:.1f} s, gaps >= {g0} s")
for r in sorted(jobs):
    js = sorted(jobs[r]); bs = sorted(b for b in bat[r] if js[0][0] - 1 <= b[0] <= js[-1][1])
    # idle stretches of the rank inside [first in, last out]
    idle, e = [], js[0][0]
    for s, t in bs:
        if s - e >= g0: idle.append((e, s))
        e = max(e, t)
    if js[-1][1] - e >= g0: idle.append((e, js[-1][1]))
    part = defaultdict(float)
    for a, b in idle:
        cuts = []  # (start, end, kind) pieces of the job timeline
        for n, (i, o) in enumerate(js):
            nxt = js[n + 1][0] if n + 1 < len(js) else o
            cuts += [(i, o, "job"), (o, nxt, "hand-out")]
        for s, t, kind in cuts:
            lo, hi = max(a, s), min(b, t)
            if hi <= lo: continue
            if kind == "hand-out": part[kind] += hi - lo
            elif hi >= t - 1e-3: part["drain"] += hi - lo          # runs into the job's return
            elif lo <= s + 1e-3: part["ramp"] += hi - lo           # starts at the job's arrival
            else: part["in-job"] += hi - lo
    span = js[-1][1] - js[0][0]
    for k, v in part.items(): tot[k] += v
    tot["span"] += span
    print(f"  rank {r}: {len(js)} jobs, {span:.1f} s, idle " + " ".join(f"{k} {part[k]:.1f}" for k in ("drain", "hand-out", "ramp", "in-job")))
print("  all ranks, rank-s: " + " ".join(f"{k} {tot[k]:.1f}" for k in ("drain", "hand-out", "ramp", "in-job")) + f" of {tot['span']:.1f}")
