"""Compare a multi-shape run (multishape.py --order A,B,C,A) against each input run alone.

    python perf/progcache/compare.py abca.npz --solo A=a.npz B=b.npz C=c.npz
Prints per output the max |diff| against the solo run and exits 1 if any differs.
"""
import sys

import numpy as np


def main():
    multi = np.load(sys.argv[1])
    solo = {}
    for kv in sys.argv[3:]:
        name, path = kv.split("=")
        solo[name] = np.load(path)
    bad = 0
    for key in multi.files:
        path, i, name, *rest = key.split("_")
        ref_key = "_".join([path, "0", name, *rest])
        if name not in solo or ref_key not in solo[name].files:
            continue
        a, b = multi[key].astype(np.float64), solo[name][ref_key].astype(np.float64)
        d = float(np.abs(a - b).max()) if a.shape == b.shape else float("inf")
        bad += d != 0.0
        print(f"{key:28s} vs solo: max|diff| {d:.3g}{'  DIFFERS' if d else ''}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
