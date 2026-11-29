"""Which arm holds the float64 optimum for the particles two arms disagree on (wg2t.sh's record).

    python perf/rlx/global/t_cmp.py <wg2t run dir> <arm A dir> <arm B dir> [iteration, default 4]

Per recorded fine call, in star order per half set: the float64 minimum of the squared difference, its orientation
and translation, and the next best distinct translations with their distance to the minimum (a weight ratio of
exp(-gap)). Then the run's particles with the origin each arm and RELION's own CPU kernel wrote, so the call's
translation can be laid beside the step each arm took from the state it continued.
"""
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bridge"))
from ref64 import Call, f32  # noqa: E402

from tt_relion import record  # noqa: E402

run, arm_a, arm_b = sys.argv[1:4]
it = int(sys.argv[4]) if len(sys.argv) > 4 else 4
COLS = ["_rlnRandomSubset", "_rlnAngleRot", "_rlnAngleTilt", "_rlnAnglePsi", "_rlnOriginXAngst", "_rlnOriginYAngst",
        "_rlnMaxValueProbDistribution", "_rlnNrOfSignificantSamples"]


def star(path):
    lines = open(path).read().split("data_particles")[1].splitlines()
    cols = [ln.split()[0] for ln in lines if ln.startswith("_rln")]
    name = cols.index("_rlnImageName")
    return {r[name]: [r[cols.index(c)] for c in COLS] for r in (ln.split() for ln in lines) if len(r) == len(cols)}


for rec in sorted(glob.glob(run + "/rec/rec.*.pkl")):
    models, euls, calls = record.load(rec)
    print(rec, "calls", len(calls), "fine", sum(r["k"] == "F" for r in calls))
    for i, r in enumerate(calls):
        if r["k"] != "F":
            continue
        c = Call(models, euls, r)
        d = c.d2()
        trans = np.unique(np.frombuffer(r["mv"][6], dtype=np.uint64)).astype(np.intp)
        tx, ty = f32(r["mv"][0]).numpy()[trans], f32(r["mv"][1]).numpy()[trans]
        best = np.full(len(trans), np.inf)
        np.minimum.at(best, c.tr, d)
        order = np.argsort(best)[:4]
        k = int(d.argmin())
        e = c.eul[int(c.rot[k])].numpy()
        px = c.imgY / (2 * math.pi)
        print(f" call {i} samples {len(d)} O {c.O} T {len(trans)} min {d.min():.6f} tilt {math.degrees(math.acos(max(-1, min(1, e[8])))):.3f}"
              f" eul0 {e[0]:.5f} | translations by best d2 (phase x size / 2pi, gap): "
              + "; ".join(f"({tx[j] * px:+.2f}, {ty[j] * px:+.2f}) +{best[j] - best[order[0]]:.4g}" for j in order))

s0 = star(glob.glob(run + "/st/run_it*_data.star")[0])
out = {n: star(f"{d}/run_it{it:03d}_data.star") for n, d in (("cpu", run), ("A", arm_a), ("B", arm_b))}
print("particle: " + " ".join(c[4:] for c in COLS))
for name, row in s0.items():
    print(name.split("/")[-1])
    print("   from", *row)
    for n, s in out.items():
        print(f"   {n:4s}", *s.get(name, ["missing"]), "<- A and B differ" if n == "B" and out["A"].get(name, [])[1:6] != s.get(name, [])[1:6] else "")
