"""AICLK min and samples under 1200 MHz inside one E-step span of a full-job log. usage: aiclk_estep.py rundir estep..."""
import sys
d = sys.argv[1]; rows = []
for ln in open(d + "/refine.log", errors="replace"):
    if ln.startswith("TTB "):
        f = ln.split()
        if len(f) == 9: rows.append((float(f[1]), float(f[2])))
rows.sort(); segs, cur, end = [], [], None
for r in rows:
    if end is not None and r[0] - end > 2.0: segs.append(cur); cur = []
    cur.append(r); end = max(end or 0, r[0] + r[1])
segs.append(cur); segs = [g for g in segs if len(g) >= 100]
A = [ln.split("\t") for ln in open(d + "/aiclk.tsv") if not ln.startswith("t")]
for e in map(int, sys.argv[2:]):
    g = segs[e - 1]; a, b = g[0][0], max(r[0] + r[1] for r in g)
    v = [int(x) for f in A if a <= float(f[0]) <= b for x in f[1:] if x.strip().isdigit()]
    print(f"estep {e}: aiclk samples {len(v)} min {min(v)} under1200 {sum(x < 1200 for x in v)}")
