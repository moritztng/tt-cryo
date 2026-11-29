"""phases.py RUN_DIR: host phases between E-steps, from clock.tsv (run.sh with RLX_CLOCK=1) and the TTB lines.

Per iteration, seconds:
  acc    "Auto-refine: Iteration=" -> "Expectation iteration" (accuracy estimate, sampling update)
  setup  "Expectation iteration" -> first chip request (expectation setup, reference transforms, bridge, table);
         without chips: -> first progress bar redraw
  E      first -> last chip request (without chips: bar start -> "yum!")
  fin    last chip request -> first of "Averaging half" / "Calculating gold" / "Maximization" (ranks finish, combine)
  fsc    -> "Maximization..."
  M      -> its "yum!"
  write  -> next "Auto-refine: Iteration=" (or the last file of the run)
"""
import os, re, sys

run = sys.argv[1]
ttb, it = {}, 0
for line in open(os.path.join(run, "refine.log"), errors="replace"):
    if line.startswith("TTB "):
        t = float(line.split()[1])
        a = ttb.setdefault(it, [t, t])
        a[1] = t
    else:
        m = re.search(r"Expectation iteration (\d+)", line)
        if m:
            it = int(m.group(1))
rows, cur = [], None
for line in open(os.path.join(run, "clock.tsv"), errors="replace"):
    t, _, s = line.partition(" ")
    t = float(t)
    if "Auto-refine: Iteration=" in s:
        if cur:
            cur["next"] = t
            rows.append(cur)
        cur = {"it": int(s.split("=")[1]), "t0": t}
    elif cur is None:
        continue
    elif "Expectation iteration" in s:
        cur["exp"] = t
    elif "Averaging half" in s or "Calculating gold" in s:
        cur.setdefault("comb", t)
    elif "Maximization..." in s:
        cur["max"] = t
    elif "yum!" in s:
        cur["mend" if "max" in cur else "eend"] = t
    elif "exp" in cur and "bar0" not in cur and re.search(r"\d/\s*[\d?.]+ (sec|min|hrs)", s):
        cur["bar0"] = t
if cur:
    cur["next"] = max(os.stat(os.path.join(run, f)).st_mtime for f in os.listdir(run) if f.startswith("run_"))
    rows.append(cur)
print(" it     acc   setup       E     fin     fsc       M   write   host")
tot = 0.0
for r in rows:
    try:
        e0, e1 = ttb.get(r["it"], (r["bar0"], r["eend"]))
        v = [r["exp"] - r["t0"], e0 - r["exp"], e1 - e0, r.get("comb", r["max"]) - e1, r["max"] - r.get("comb", r["max"]),
             r["mend"] - r["max"], r["next"] - r["mend"]]
    except KeyError:
        continue
    host = sum(v) - v[2]
    tot += host
    print(f"{r['it']:3d} " + " ".join(f"{x:7.1f}" for x in v) + f" {host:6.1f}")
print(f"host-only total {tot:.1f} s over {len(rows)} iterations")

# TTIT lines (relion5-iter-clock, TT_RELION_ITER_CLOCK=1): seconds each rank spent reaching a phase end from the one before.
# Per iteration and phase: the leader's seconds and the slowest follower's. x_* are inside expectation().
tt = {}
for line in open(os.path.join(run, "refine.log"), errors="replace"):
    for rank, i, ph, t in re.findall(r"TTIT (\d+) (\d+) (\w+) (\d+\.\d+)", line):  # a progress bar may share the line
        tt.setdefault(int(i), {}).setdefault(int(rank), []).append((ph, float(t)))
for i in sorted(tt):
    order, d = [], {}
    for rank, ev in tt[i].items():
        for (_, t0), (ph, t1) in zip(ev, ev[1:]):
            if ph not in order:
                order.append(ph)
            d.setdefault(ph, {})[rank] = t1 - t0
    print(f"it{i:03d} leader / slowest follower: " + "  ".join(
        f"{ph} {d[ph].get(0, 0):.1f}/{max([v for r, v in d[ph].items() if r] or [0]):.1f}" for ph in order))
