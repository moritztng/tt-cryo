"""load1 (rss.tsv) and RELION rank RSS inside each E-step span of a full-job log. usage: load_by_estep.py rundir"""
import sys, statistics as st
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
L = {}
for ln in open(d + "/rss.tsv"):
    f = ln.split("\t")
    if f[0] != "t": L[int(f[0])] = float(f[2])
for i, g in enumerate(segs, 1):
    a, b = g[0][0], max(r[0] + r[1] for r in g)
    v = [x for t, x in L.items() if a <= t <= b]
    gap = (segs[i][0][0] - b) if i < len(segs) else 0
    print(f"estep {i}: span {b-a:.1f} s load1 median {st.median(v) if v else 0:.0f} max {max(v) if v else 0:.0f}  gap to next {gap:.1f} s")
