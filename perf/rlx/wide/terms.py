#!/usr/bin/env python3
"""terms.py <record dir>: what storeWeightedSums has to do for the recorded particles of a wide iteration.

Per rank: orientations and (orientation, translation) pairs at or above the significance threshold per particle,
pixels walked by each kernel, and how many distinct euler matrices the particles share. The two kernels cost
    wavg         orientations x pixels (project the reference) + pairs x pixels (shift, three sums)
    backproject  pairs x kept pixels (shift, weight) + orientations x kept pixels (8-voxel splat)
so the table says which of the two products the CPU time follows.
"""
import collections
import sys

import numpy as np

from tt_relion import sums


def main():
    ranks = collections.defaultdict(list)
    for path in sums.records(sys.argv[1]):
        ranks[path.split(".")[-3]].append(sums.read(path))
    for pid, rs in ranks.items():
        o, p, t, keys = [], [], [], collections.Counter()
        for r in rs:
            w = r["weights"].reshape(r["orientation_num"], r["translation_num"]) >= np.float32(r["significant_weight"])
            live = np.flatnonzero(w.any(1))
            o.append(len(live)); p.append(int(w.sum())); t.append(int(w.any(0).sum()))
            keys.update(e.tobytes() for e in r["eulers"].reshape(-1, 9)[live])
        r = rs[0]
        ny, nx = r["imgY"], r["imgX"]
        y = np.arange(ny); y = np.where(y > ny // 2, y - ny, y)
        kept = int(np.sqrt(((ny // 2) ** 2 - y * y).astype(np.float32)).astype(int).clip(0, nx).sum())
        o, p, t = map(np.array, (o, p, t))
        print(f"rank {pid}: {len(rs)} particles, image {nx} x {ny} = {r['image_size']} pixels, {kept} kept by the splat, "
              f"{r['translation_num']} translations, volume {r['bp_mdlX']} x {r['bp_mdlY']} x {r['bp_mdlZ']}")
        for name, v in (("orientations", o), ("pairs", p), ("translations", t)):
            print(f"  significant {name} per particle: mean {v.mean():.1f} median {np.median(v):.0f} max {v.max()}")
        print(f"  pairs per orientation {p.sum() / o.sum():.1f}; distinct euler matrices {len(keys)} of {o.sum()} "
              f"(particle, orientation) rows")
        print(f"  per particle, million pixel visits: pairs x pixels {p.mean() * r['image_size'] / 1e6:.2f}, "
              f"orientations x pixels {o.mean() * r['image_size'] / 1e6:.3f}, splat {o.mean() * kept / 1e6:.3f}")


if __name__ == "__main__":
    main()
