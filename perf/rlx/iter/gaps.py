"""Between-iteration wall of a tt-relion job, from its own log.

usage: gaps.py RUN_DIR
RELION's stdout carries no clock, so each marker line is bracketed by the nearest chip
request lines (TTB <epoch> ...) before and after it in refine.log, and by the mtime of the
iteration's files (all written at the end of the M-step).
  tail   last chip request of the E-step -> run_itNNN_optimiser.star written
         (ranks finish their sums, MPI combine, reconstruct, FSC, M-step, writes)
  write  optimiser.star -> last file of the iteration
  setup  last file -> first chip request of the next E-step
         (accuracy estimate, expectation setup, reference transforms, bridge start)
"""
import glob, os, re, sys

run = sys.argv[1]
ends = {}
for f in glob.glob(os.path.join(run, "run_it[0-9][0-9][0-9]_*")):
    it = int(os.path.basename(f)[6:9])
    m = os.stat(f).st_mtime
    a, b = ends.get(it, (m, m))
    ends[it] = (min(a, m), max(b, m))
final = [os.stat(f).st_mtime for f in glob.glob(os.path.join(run, "run_*")) if "_it" not in os.path.basename(f)]

first, last, n, marks = {}, {}, {}, {}
it, ts = 0, None
pending = []
with open(os.path.join(run, "refine.log"), errors="replace") as fh:
    for line in fh:
        if line.startswith("TTB "):
            ts = float(line.split()[1])
            first.setdefault(it, ts)
            last[it] = ts
            n[it] = n.get(it, 0) + 1
            for k in pending:
                marks[k] = marks[k][:1] + (ts,)
            pending = []
            continue
        m = re.search(r"Expectation iteration (\d+)", line)
        if m:
            it = int(m.group(1))
        for key in ("Auto-refine: Iteration=", "Estimating accuracies", "Expectation iteration", "Averaging half",
                    "Calculating gold", "Maximization"):
            if key in line:
                k = (it, key)
                marks[k] = (ts, None)
                pending.append(k)

start = float(os.popen(f"date -d $(cat {run}/start) +%s").read())
print("it  n_req   E_chip    tail   write   setup_next   gap_total")
tot = dict(tail=0.0, write=0.0, setup=0.0)
prev_end = start
rows = sorted(set(ends) - {0})
for i in rows:
    a, b = ends[i]
    f0, l0 = first.get(i), last.get(i)
    nxt = first.get(i + 1)
    setup_prev = (f0 - prev_end) if f0 else float("nan")
    tail = a - l0 if l0 else a - prev_end
    print(f"{i:3d} {n.get(i,0):6d} {(l0-f0) if f0 else 0:8.1f} {tail:7.1f} {b-a:7.1f}   setup_before={setup_prev:6.1f}")
    if f0:
        tot["setup"] += setup_prev
        tot["tail"] += tail
    tot["write"] += b - a
    prev_end = b
if final:
    fi = max(first)
    print(f"final: n_req {n.get(fi)} setup_before={first[fi]-prev_end:.1f} E_chip={last[fi]-first[fi]:.1f} tail+M+write={max(final)-last[fi]:.1f}")
print("sums over chip iterations:", {k: round(v, 1) for k, v in tot.items()})
