"""Floor of each term of the fine batch in one E-step: what the batch costs when the host is not in the way.

Reads the same "TTB"/"TTP" lines as ttsplit.py. Among the fine batches of the E-step whose rows x orientations lie
within 15 % of the median it prints, per term, the mean and the 5th percentile in ms per batch. A device term's 5th
percentile is the nearest this log gets to the kernel's own time (a server that got its core at once); mean minus
that is host time booked as chip busy. Replay on an idle host is the measurement, this is the estimate before it.
usage: ttfloor.py refine.log <estep>"""
import sys
from collections import defaultdict, deque

TERMS = ("read_req", "host", "proj", "refdig", "imgdig", "prod", "read")
rows, pend = [], defaultdict(deque)
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTB "):
        f = ln.split()
        if len(f) == 9:
            r = dict(t0=float(f[1]), wall=float(f[2]), N=int(f[5]), R=int(f[6]), O=int(f[7]), P=int(f[8]), ph={})
            rows.append(r)
            pend[(r["N"], r["P"])].append(r)
    elif ln.startswith("TTP "):
        f = ln.split()
        q = pend.get((int(f[1]), int(f[2])))
        if q:
            q.popleft()["ph"] = {k: float(v) for k, v in (kv.split("=") for kv in f[3:])}
ev = sorted([(r["t0"], 1) for r in rows] + [(r["t0"] + r["wall"], -1) for r in rows])
cuts, act, last = [ev[0][0]], 0, ev[0][0]
for t, d in ev:
    if act == 0 and t - last > 2.0:
        cuts += [last, t]
    act, last = act + d, t
cuts.append(last)
a, b = list(zip(cuts[0::2], cuts[1::2]))[int(sys.argv[2]) - 1]
seg = [r for r in rows if a - 0.01 <= r["t0"] < b and r["ph"]]
pmin = min(r["P"] for r in seg)
fine = [r for r in seg if r["P"] != pmin]
med = sorted(r["R"] * r["O"] for r in fine)[len(fine) // 2]
near = [r for r in fine if abs(r["R"] * r["O"] / med - 1) < 0.15]
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]      # noqa: E731
npb = sum(r["N"] for r in near) / len(near)
print(f"estep {sys.argv[2]}: fine batches {len(fine)}, {len(near)} within 15 % of R x O {med} "
      f"(P {near[0]['P']}, particles/batch {npb:.1f}); ms per batch, mean / p5 / p50")
tm = tf = 0.0
for k in TERMS + ("wall", "slept"):
    v = [1e3 * (r["wall"] if k == "wall" else r["ph"].get(k, 0.0)) for r in near]
    m, f = sum(v) / len(v), q(v, 0.05)
    if k in TERMS:
        tm, tf = tm + m, tf + f
    print(f"  {k:8s} {m:7.1f} {f:7.1f} {q(v, 0.5):7.1f}")
print(f"  terms    {tm:7.1f} {tf:7.1f}   per particle {tm / npb:.2f} / {tf / npb:.2f} ms")
