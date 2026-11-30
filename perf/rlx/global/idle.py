"""Idle chip time of one E-step by where it sits: per tenth of the span, busy share and request rate; per chip
gaps between batches split into short (< 20 ms, the reply / next-request turnaround), mid and long (> 200 ms).
usage: idle.py refine.log chips [estep]   (estep: the n-th E-step of the log as ttsplit.py counts them; default the longest)"""
import sys
from collections import defaultdict
chips = int(sys.argv[2])
rows = []
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTB "):
        f = ln.split()
        if len(f) == 9:
            rows.append((float(f[1]), float(f[2]), int(f[5]), int(f[8])))
rows.sort()
# longest E-step span (gap > 2 s with no batch splits)
segs, cur, end = [], [], None
for r in rows:
    if end is not None and r[0] - end > 2.0:
        segs.append(cur); cur = []
    cur.append(r); end = max(end or 0, r[0] + r[1])
segs.append(cur)
segs = [g for g in segs if len(g) >= 100]
seg = segs[int(sys.argv[3]) - 1] if len(sys.argv) > 3 else max(segs, key=len)
a, b = seg[0][0], max(r[0] + r[1] for r in seg)
parts = max(sum(r[2] for r in seg if r[3] == P) for P in {r[3] for r in seg})
ms = lambda s: 1e3 * s / parts
print(f"span {b-a:.1f} s particles {parts} batches {len(seg)} wall chip-ms/p {ms((b-a)*chips):.2f}")
n = 10
busy = [0.0] * n; cnt = [0] * n
for t0, w, N, P in seg:
    t1 = t0 + w
    for k in range(n):
        lo, hi = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
        busy[k] += max(0.0, min(t1, hi) - max(t0, lo))
    cnt[min(n - 1, int((t0 - a) / (b - a) * n))] += N
for k in range(n):
    cap = (b - a) / n * chips
    print(f"  tenth {k}: busy_share {busy[k]/cap:.3f} idle chip-ms/p {ms(cap-busy[k]):.2f} particles started {cnt[k]}")
# concurrency-based gap classes: at each instant count active chips; idle time by number of active chips
ev = sorted([(r[0], 1) for r in seg] + [(r[0] + r[1], -1) for r in seg])
act, last, hist = 0, a, defaultdict(float)
for t, d in ev:
    hist[act] += t - last; act += d; last = t
tot = sum((chips - k) * v for k, v in hist.items() if k <= chips)
print("  idle chip-s by active chips:", " ".join(f"{lo}-{hi}:{ms(sum((chips-k)*v for k,v in hist.items() if lo<=k<=hi)):.2f}" for lo, hi in ((0,7),(8,15),(16,23),(24,27),(28,31),(32,99))))
print(f"  max active {max(hist)} total idle chip-ms/p {ms(tot):.2f}")
# per chip, from the TTC lines (chip start wall N) when the log has them: when each chip ran its last batch of the
# E-step and how many particles it took, so a rank or a half set that ends early shows as its chips
last, took = defaultdict(float), defaultdict(int)
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTC "):
        f = ln.split()
        if len(f) == 5 and a - 0.01 <= float(f[2]) < b:
            last[f[1]], took[f[1]] = max(last[f[1]], float(f[2]) + float(f[3])), took[f[1]] + int(f[4])
if last:
    print("  chip: last batch ends s before the span's end / particles (both passes)")
    print("  " + " ".join(f"{c}:{b - last[c]:.1f}/{took[c]}" for c in sorted(last, key=lambda c: (len(c), c))))
