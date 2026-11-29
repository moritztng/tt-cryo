"""Chip seconds per batch and per particle in a RELION run on the resident op, by E-step, image size and form,
split by the op's phases. Reads the device servers' lines (TT_RELION_BATCHLOG=1): "TTB start wall host dev N R O P"
and the "TTP N P phase=seconds ..." line each server prints after it.

A batch is `shared` when its particles score one orientation set (O is the set), else its O is the sum of the
particles' own sets: `own` when the bridge's TT_RELION_OWN_FORM gate sends it to Resident.d2_own (O >= own_form and
two particles or more), `union` when d2 scores every row against all of them. rows_pad is what the chip computes:
512-row tiles for shared and union, 32 rows per particle for own. An E-step ends where no chip is in a batch for 2 s.
usage: table.py refine.log <chips> [own_form=1500] [first_iteration=1]"""
import sys
import bisect
from collections import defaultdict

PH = ("host", "proj", "refdig", "imgdig", "prod", "read")
chips, own_form = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1500
it0 = int(sys.argv[4]) if len(sys.argv) > 4 else 1
rows, wait = [], defaultdict(list)
for ln in open(sys.argv[1], errors="replace"):
    f = ln.split()
    if ln.startswith("TTB ") and len(f) == 9:
        r = dict(t=float(f[1]), wall=float(f[2]), N=int(f[5]), R=int(f[6]), O=int(f[7]), P=int(f[8]))
        rows.append(r)
        wait[(r["N"], r["P"])].append(r)
    elif ln.startswith("TTP ") and wait.get((int(f[1]), int(f[2]))):
        r = wait[(int(f[1]), int(f[2]))].pop(0)        # servers interleave: the oldest open batch of that N and P
        r.update((k, float(v)) for k, v in (x.split("=") for x in f[3:]))
if not rows:
    sys.exit("no TTB lines")
rows.sort(key=lambda r: r["t"])
ev = sorted([(r["t"], 1) for r in rows] + [(r["t"] + r["wall"], -1) for r in rows])
cuts, act, last = [], 0, ev[0][0]
for t, d in ev:
    if act == 0 and t - last > 2.0:
        cuts.append(t)
    act, last = act + d, t
blk = lambda v, b: -(-v // b) * b  # noqa: E731


def fit(v, key):
    """least squares key = a + b N over the batches: the cost of a batch of no particles, and of one more particle"""
    n, sx, sy = len(v), sum(r["N"] for r in v), sum(r.get(key, 0.0) for r in v)
    sxx, sxy = sum(r["N"] ** 2 for r in v), sum(r["N"] * r.get(key, 0.0) for r in v)
    d = n * sxx - sx * sx
    b = (n * sxy - sx * sy) / d if d else 0.0
    return (sy - b * sx) / n, b


print("it P pass form batches N/b R/b O/b rows_fill wall_s/b chip_ms/particle " + " ".join(PH)
      + " other slept share_of_chip_s fixed_ms/b ms/more_particle")
ts = [r["t"] for r in rows]
for n, (a, b) in enumerate(zip([rows[0]["t"]] + cuts, cuts + [1e18])):
    seg = rows[bisect.bisect_left(ts, a):bisect.bisect_left(ts, b)]
    span = max(r["t"] + r["wall"] for r in seg) - seg[0]["t"]
    sizes = sorted({r["P"] for r in seg})
    g = defaultdict(list)
    for r in seg:
        if r.get("proj", 0.0) == 0.0 and r["O"] > 64 * r["N"]:
            g[(r["P"], "coarse", "shared")].append(r)       # the set is held on the chip: no projection in the batch
            continue
        # a local search runs both passes at one image size; its coarse sets are the prior's (~180 a particle at
        # 0.23 deg), its fine sets the children of the few significant ones
        coarse = r["P"] == sizes[0] if len(sizes) > 1 else r["O"] >= 100 * r["N"]
        g[(r["P"], "coarse" if coarse else "fine", "own" if r["O"] >= own_form and r["N"] >= 2 else "union")].append(r)
    tot = sum(r["wall"] for r in seg)
    for (P, pas, form), v in sorted(g.items()):
        k = len(v)
        s = lambda key: sum(r.get(key, 0.0) for r in v)  # noqa: E731
        N, wall = s("N"), s("wall")
        pad = sum(32 * r["N"] if form == "own" else blk(r["R"], 512) for r in v)
        ph = [s(p) for p in PH]
        fa, fb = fit(v, "wall")
        print(f"{n + it0} {P} {pas} {form} {k} {N / k:.1f} {s('R') / k:.0f} {s('O') / k:.0f} {s('R') / pad:.2f} {wall / k:.3f} "
              f"{1e3 * wall / N:.1f} " + " ".join(f"{1e3 * x / N:.1f}" for x in ph)
              + f" {1e3 * (wall - sum(ph)) / N:.1f} {1e3 * s('slept') / N:.1f} {wall / tot:.3f} {1e3 * fa:.0f} {1e3 * fb:.1f}")
    npart = sum(r["N"] for r in seg if r["P"] == sizes[0] and (len(sizes) > 1 or r["O"] >= 100 * r["N"]))
    print(f"{n + it0} all: span_s {span:.1f} batches {len(seg)} chip_s {tot:.0f} busy_share {tot / (span * chips):.3f} "
          f"particles {npart} chip_ms/particle {1e3 * tot / npart:.1f} (busy) {1e3 * span * chips / npart:.1f} (wall)")
