"""What a direct float32 squared difference on the chip would lose, on a recorded call stream, against float64.

The device form today expands sum w (ref - img)^2 into a norm and a cross term and needs exact digit products for
both, because the terms cancel to one part in 1e7. Formed directly, every element is a positive float32 term and the
only rounding is that of the elements and of the running sums. This emulates the arithmetic a fused kernel would do:
float32 projection values, g = sqrt(w) on both sides, d = g ref - (g img), d^2 summed per lane over the 1,024-pixel
chunks (real and imaginary part of a chunk into the same lane), then the 1,024 lanes folded to 32 on the chip and
those summed in float64 on the host. Three folds are compared: plain float32 adds, adds that keep their rounding
(TwoSum, a (hi, lo) pair per lane), and no fold at all (the host reads all 1,024 lanes). The plain float32 running
sum over all pixels is printed for scale.

    python perf/rlx/fill/direct_emul.py --rec rec/rec.1234.pkl [--limit 40] [--kind C]
"""
import argparse
import sys

import numpy as np
import torch as t

sys.path.insert(0, "perf/rlx/bridge")
from ref64 import Call  # noqa: E402

from tt_relion import record  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--kind", default="C")
    a = ap.parse_args()
    t.set_num_threads(2)
    models, euls, calls = record.load(a.rec, a.limit)
    worst = dict(lane=0.0, two=0.0, host=0.0, seq=0.0)
    near = dict(worst)
    flips, n, mag = 0, 0, 0.0
    for r in calls:
        if r["k"] != a.kind or r["k"] == "F":
            continue
        c = Call(models, euls, r)
        P = len(c.x)
        ref = c.refs(0, c.O)                                    # [O, 2P] float64
        exact = ((ref[:, None, :] - c.sh[None]) ** 2 * c.w).sum(-1).numpy()             # [O, T]
        g = c.w.sqrt().float()
        d = g * ref.float()[:, None, :] - (c.sh * c.w.sqrt()).float()[None]             # float32 [O, T, 2P]
        sq = d * d
        NC = -(-P // 1024)
        pad = t.zeros(*sq.shape[:2], 2, NC * 1024, dtype=t.float32)
        pad[:, :, 0, :P], pad[:, :, 1, :P] = sq[..., :P], sq[..., P:]
        pad = pad.reshape(*sq.shape[:2], 2, NC, 1024)
        lane = t.zeros(*sq.shape[:2], 1024, dtype=t.float32)
        for ch in range(NC):                                    # float32 running sum per lane, chunk by chunk
            lane = lane + (pad[:, :, 0, ch] + pad[:, :, 1, ch])
        fold = t.zeros(*sq.shape[:2], 32, dtype=t.float32)
        for i in range(32):                                     # 1,024 lanes to 32 on the chip
            fold = fold + lane[..., i * 32:(i + 1) * 32]
        hi, lo = t.zeros_like(fold), t.zeros_like(fold)         # the same fold with the rounding of each add kept (TwoSum)
        for i in range(32):
            b = lane[..., i * 32:(i + 1) * 32]
            s = hi + b
            bb = s - hi
            lo, hi = lo + ((hi - (s - bb)) + (b - bb)), s
        got = dict(lane=fold.double().sum(-1).numpy(), two=(hi.double() + lo.double()).sum(-1).numpy(),
                   host=lane.double().sum(-1).numpy(), seq=np.cumsum(sq.numpy(), axis=-1, dtype=np.float32)[..., -1].astype(np.float64))
        m = exact.min()
        sel = exact < m + 15.0                                  # the samples that carry the weight
        for k, v in got.items():
            e = np.abs(v - exact)
            worst[k], near[k] = max(worst[k], e.max()), max(near[k], e[sel].max())
        flips += int(got["lane"].argmin() != exact.argmin())
        n, mag = n + 1, max(mag, m)
    print("calls", n, "d2 min up to %.0f" % mag, "argmin flips (float32 fold)", flips)
    for k, name in (("lane", "lanes folded to 32 in float32"), ("two", "folded with TwoSum (hi, lo)"),
                    ("host", "1,024 lanes summed on the host"), ("seq", "float32 running sum over all pixels")):
        print("  %-36s max err %.2e, near the minimum %.2e" % (name, worst[k], near[k]))
