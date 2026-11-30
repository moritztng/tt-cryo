"""Per rank (K chips each), from the TTC lines of one E-step: time before its first batch, gaps inside where none of
its chips works (job boundaries), time after its last batch. usage: rankgaps.py refine.log K [min_gap_s [estep]]
(estep: the n-th E-step of the log, 1-based; default the one with most batches)"""
import sys
from collections import defaultdict
K = int(sys.argv[2]); g0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
iv = defaultdict(list)
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTC "):
        f = ln.split()
        if len(f) == 5: iv[int(f[1]) // K].append((float(f[2]), float(f[2]) + float(f[3]), int(f[4])))
allr = sorted(x for v in iv.values() for x in v)
# longest E-step: split at > 2 s with no batch anywhere
segs, cur, end = [], [], None
for r in allr:
    if end is not None and r[0] - end > 2.0: segs.append(cur); cur = []
    cur.append(r); end = max(end or 0, r[1])
segs.append(cur); segs = [g for g in segs if len(g) >= 100]
seg = segs[int(sys.argv[4]) - 1] if len(sys.argv) > 4 else max(segs, key=len); a, b = seg[0][0], max(r[1] for r in seg)
tot = defaultdict(float)
print(f"span {b-a:.1f} s, {len(iv)} ranks x {K} chips, gaps >= {g0} s")
for rk in sorted(iv):
    rows = sorted(r for r in iv[rk] if a - .01 <= r[0] < b)
    if not rows: continue
    head, e, gaps = rows[0][0] - a, rows[0][1], []
    for s, t, n in rows[1:]:
        if s - e >= g0: gaps.append((e - a, s - e))
        e = max(e, t)
    tail = b - e
    tot["head"] += head; tot["gaps"] += sum(g for _, g in gaps); tot["tail"] += tail; tot["n"] += len(gaps)
    print(f"  rank {rk}: head {head:.1f} gaps {sum(g for _, g in gaps):.1f} in {len(gaps)} [{' '.join(f'{t:.0f}:{g:.1f}' for t, g in gaps)}] tail {tail:.1f} particles {sum(r[2] for r in rows)}")
chips = len(iv) * K
print(f"  whole-rank idle chip-s: head {tot['head']*K:.0f} gaps {tot['gaps']*K:.0f} ({int(tot['n'])}) tail {tot['tail']*K:.0f} of span x chips {(b-a)*chips:.0f}")
