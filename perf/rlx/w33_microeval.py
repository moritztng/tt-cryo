"""Summarize the w33 micro chain: per-arm median of leg medians, and how far the int8 arm's d2 moves from stock.

python perf/rlx/w33_microeval.py DIR   (DIR holds micro.jsonl and d2_<leg>.npy)

Stock legs must agree with each other bit for bit. A correct int8 table moves d2 by about 1e-5 relative on the random
model; a wrong voxel layout projects unrelated values and moves it by percent.
"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    d = Path(sys.argv[1])
    rows = [json.loads(line) for line in open(d / "micro.jsonl")]
    arms = {}
    for r in rows:
        if r["r"]:
            arms.setdefault(r["leg"][0], []).append(r)
    out = {}
    for a, rs in sorted(arms.items()):
        meds = [x["r"]["ms_med"] for x in rs]
        clk = min(min(x["r"]["aiclk_min"].values()) for x in rs)
        out[a] = {"legs": [x["leg"] for x in rs], "ms_med": meds, "median": float(np.median(meds)),
                  "aiclk_min": clk, "nan": sum(x["r"]["nan"] for x in rs),
                  "load": [x["load0"] for x in rs]}
    if "s" in out:
        for a in out:
            out[a]["vs_stock"] = round(out[a]["median"] / out["s"]["median"] - 1, 4)
    ref = d / "d2_s1.npy"
    if ref.exists():
        s1 = np.load(ref).astype(np.float64)
        dev = {}
        for f in sorted(d.glob("d2_*.npy")):
            v = np.load(f).astype(np.float64)
            rel = np.abs(v - s1) / np.maximum(np.abs(s1), 1e-30)
            dev[f.stem[3:]] = {"max_rel": float(rel.max()), "mean_rel": float(rel.mean()),
                               "bitwise": bool(np.array_equal(v, s1))}
        out["d2_vs_s1"] = dev
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
