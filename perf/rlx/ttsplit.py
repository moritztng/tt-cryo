"""Chip milliseconds per particle of every E-step in a RELION run on the resident op, split by term.

Reads the device servers' batch lines (TT_RELION_BATCHLOG=1): "TTB start wall host_s dev_s N R O P" and the "TTP N P
term=seconds ..." line each server prints right after it. An E-step is a span with no gap of more than 2 s in which
no chip is in a batch. Per E-step and pass (coarse: the smallest image size of the E-step, fine: the others) it prints
the batches, particles and rows per batch, and each term as chip-ms per particle; `wait` is the batch wall outside
the op and the request read (reply, pipe), `idle` the chip time between batches. The terms of the op overlap `slept`:
that is the part of a device wait the server spent asleep (TT_RELION_SYNC_SLEEP), printed beside them, not added.
usage: ttsplit.py refine.log <chips> [estep ...]"""
import sys
from collections import defaultdict, deque

TERMS = ("read_req", "host", "proj", "refdig", "imgdig", "prod", "read")
chips, only = int(sys.argv[2]), {int(a) for a in sys.argv[3:]}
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
        try: q = pend.get((int(f[1]), int(f[2])))
        except (ValueError, IndexError): continue  # two ranks' lines written into each other
        if q:
            try: ph = {k: float(v) for k, v in (kv.split("=") for kv in f[3:])}
            except ValueError: ph = {}
            q.popleft()["ph"] = ph
ev = sorted([(r["t0"], 1) for r in rows] + [(r["t0"] + r["wall"], -1) for r in rows])
cuts, act, last = [ev[0][0]], 0, ev[0][0]
for t, d in ev:
    if act == 0 and t - last > 2.0:
        cuts += [last, t]
    act, last = act + d, t
cuts.append(last)
for n, (a, b) in enumerate(zip(cuts[0::2], cuts[1::2]), 1):
    if only and n not in only:
        continue
    seg = [r for r in rows if a - 0.01 <= r["t0"] < b]
    g, pmin = defaultdict(list), min((r["P"] for r in seg), default=0)
    for r in seg:
        g[(r["P"], "coarse" if r["P"] == pmin else "fine")].append(r)
    parts = max(sum(r["N"] for r in v) for v in g.values()) if g else 0
    if parts < 100:
        continue
    wall, busy = b - a, sum(r["wall"] for r in seg)
    ms = lambda s: 1e3 * s / parts      # noqa: E731
    print(f"estep {n}: wall_s {wall:.1f} particles {parts} chip_ms/p {ms(wall * chips):.2f} busy {ms(busy):.2f} "
          f"idle {ms(wall * chips - busy):.2f} busy_share {busy / (wall * chips):.3f}")
    for (P, kind), v in sorted(g.items(), key=lambda kv: -sum(r["wall"] for r in kv[1])):
        w = sum(r["wall"] for r in v)
        t = {k: sum(r["ph"].get(k, 0.0) for r in v) for k in TERMS + ("slept", "cpu", "cand_dense")}
        wait = w - sum(t[k] for k in TERMS)
        nb = len(v)
        print(f"  P {P} {kind}: batches {nb} p/b {sum(r['N'] for r in v) / nb:.1f} rows/b {sum(r['R'] for r in v) / nb:.0f} "
              f"O/b {sum(r['O'] for r in v) / nb:.0f} ms/b {1e3 * w / nb:.0f} | chip_ms/p {ms(w):.2f}: "
              + " ".join(f"{k} {ms(t[k]):.2f}" for k in TERMS) + f" wait {ms(wait):.2f} | slept {ms(t['slept']):.2f} "
              f"cpu {ms(t['cpu']):.2f} dense_chunks {t['cand_dense']:.0f} "
              f"reproj_batches {sum(1 for r in v if r['ph'].get('proj', 0) > 0)}")
