#!/usr/bin/env python3
"""fused_check.py <record dir> <dump dir>: row_bench's fused pass (DUMP=<dump dir>) against the float64 reference.

Per particle the relative L2 of the three per-pixel sums and of their shell sums, for the fused pass and for RELION's
own float32 loops (the record). The gate for a changed summation order is "closer to float64 than RELION on every
graded sum"; the last line counts on how many particles each sum meets it.
"""
import os
import sys

import numpy as np

from tt_relion import sums


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def main():
    names = ("parts", "XA", "AA")
    worst, closer, n = {}, {}, 0
    for path in sums.records(sys.argv[1]):
        dump = os.path.join(sys.argv[2], "fused." + os.path.basename(path))
        if not os.path.exists(dump):
            continue
        r = sums.load(path)
        P = r["image_size"]
        fused = dict(zip(names, np.fromfile(dump, np.float32).reshape(3, P).astype(np.float64)))
        ref = dict(zip(names, sums.wavg(r)))
        stock = {k: r["wdiff2s_" + k].astype(np.float64) for k in names}
        ires = r["Mresol_fine"].astype(np.int64)
        m, shells = ires > -1, r["image_current_size"] // 2 + 1
        row = {}
        for k in names:
            for tag, v in (("fused", fused), ("relion", stock)):
                row[f"{k}_{tag}"] = rel(v[k], ref[k])
                row[f"{k}_shells_{tag}"] = rel(np.bincount(ires[m], v[k][m], shells), np.bincount(ires[m], ref[k][m], shells))
        if os.path.exists(dump + ".vol") and "bp_index" in r:
            d = np.fromfile(dump + ".vol", np.dtype([("i", "<i8"), ("v", "<f4", 3)]))
            ref, rec = sums.backproject(r), sums.recorded_backprojection(r)
            got = [np.zeros(len(ref[0])) for _ in range(3)]
            for c in range(3):
                got[c][d["i"]] = d["v"][:, c]
            for tag, v in (("fused", got), ("relion", rec)):
                row[f"bp_data_{tag}"] = rel(v[0] + 1j * v[1], ref[0] + 1j * ref[1])
                row[f"bp_weight_{tag}"] = rel(v[2], ref[2])
        n += 1
        print(r["part_id"], " ".join(f"{k}={v:.2e}" for k, v in row.items()), flush=True)
        for k, v in row.items():
            worst[k] = max(worst.get(k, 0), v)
        for k in names + (("bp",) if "bp_data_fused" in row else ()):
            for q in ((k, k + "_shells") if k != "bp" else ("bp_data", "bp_weight")):
                closer[q] = closer.get(q, 0) + (row[q + "_fused"] <= row[q + "_relion"])
    print(f"worst over {n}:", " ".join(f"{k}={v:.2e}" for k, v in worst.items()))
    print(f"fused closer to float64 than RELION, particles of {n}:", " ".join(f"{k}={v}" for k, v in closer.items()))


if __name__ == "__main__":
    main()
