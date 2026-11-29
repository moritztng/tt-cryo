#!/usr/bin/env python3
"""Steady per-particle phase split of a chip server's batches from its TTP lines (TT_RELION_BATCHLOG=1).

  split.py <log or replay run directory> ...

A directory stands for its replay.jsonl.*.err files; a RELION arm passes its refine.log. Skips the first 6 batches
(program builds). own-direct = a batch with no refdig term, own-digit = refdig and proj > 0.3 s, union = the rest.
Prints ms per particle per term and the steady dev total over all batches."""
import glob
import os
import sys

for arg in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(os.path.join(arg, "replay.jsonl.*.err"))) if os.path.isdir(arg) else [arg]:
        for ln in open(f, errors="replace"):
            if ln.startswith("TTP "):
                p = ln.split()
                rows.append((int(p[1]), {k: float(v) for k, v in (x.split("=") for x in p[3:])}))
    rows = rows[6:]
    cls = {}
    for n, d in rows:
        c = "own-direct" if "refdig" not in d else ("own-digit" if d.get("proj", 0) > 0.3 else "union")
        a = cls.setdefault(c, [0, 0, {}])
        a[0] += 1
        a[1] += n
        for k, v in d.items():
            a[2][k] = a[2].get(k, 0.0) + v
    tot, N = sum(d.get("dev", 0) for _, d in rows), sum(n for n, _ in rows)
    print(f"{arg}: batches {len(rows)} particles {N} dev {tot:.2f} s = {1e3 * tot / max(N, 1):.2f} ms/particle")
    for c, (b, n, s) in sorted(cls.items()):
        print(f"  {c:10s} b={b:3d} n={n:5d} " + " ".join(f"{k}={1e3 * v / n:.2f}" for k, v in s.items() if k not in ("slept", "cpu", "read_req")))
