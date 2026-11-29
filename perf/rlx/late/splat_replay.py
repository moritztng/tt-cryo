"""Float64 gate of the chip back-projection on recorded particles.

  python perf/rlx/late/splat_replay.py <particles> <sums.*.bin> ...

Each record's significant orientations become the images the RELION patch sends (fp32 real, imag, weight; zero where
RELION drops the pixel), go through splat.Host (the kernel's own code built for the host) in batches, and the volume
read back is compared with a float64 splat of the same images straight from the matrices. Beside it the same images
splatted as RELION does: coordinates, weights, products and sums in fp32. Relative L2 per array; the gate is < 1e-8.
"""
import json
import sys

import numpy as np

from tt_relion import splat, sums


def images(r):
    """(eul [O, 9] fp32, rows [O, 2 h + 1, h + 1, 3] fp32) of a record, as backprojectRef3D hands them to the chip."""
    x, y, e, B, F = sums._back_rows(r)
    f32 = np.float32
    pf, h = f32(r["bp_padding_factor"]), r["imgY"] // 2
    p = [(e[:, 3 * i:3 * i + 1] * x.astype(f32) + e[:, 3 * i + 1:3 * i + 2] * y.astype(f32)) * pf for i in range(3)]
    F = np.where(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > int(f32(r["bp_maxR2"]) * pf * pf), 0, F)
    live = F > 0
    rows = np.zeros((len(e), 2 * h + 1, h + 1, 3), f32)
    rows[:, y + h, x] = np.stack([np.where(live, B.real, 0), np.where(live, B.imag, 0), np.where(live, F, 0)], -1)
    return e, rows


def splat_at(out, p, v, init, dtype):
    """Trilinear splat of values v at points p (x', y', z'; x' >= 0) into out [Z, Y, X, 3], arithmetic in dtype."""
    p0 = np.floor(p)
    f = (p - p0).astype(dtype)
    p0, one = p0.astype(np.int64), dtype(1)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                g = (f[:, 2] if dz else one - f[:, 2]) * (f[:, 1] if dy else one - f[:, 1]) * (f[:, 0] if dx else one - f[:, 0])
                np.add.at(out, (p0[:, 2] + dz - init[0], p0[:, 1] + dy - init[1], p0[:, 0] + dx), g[:, None] * v.astype(dtype))


def points(e, h, pf, dtype):
    """Pixel (y, x) of an orientation -> its point in the volume and whether it was mirrored, arithmetic in dtype."""
    y, x = np.meshgrid(np.arange(-h, h + 1).astype(dtype), np.arange(h + 1).astype(dtype), indexing="ij")
    e = e.astype(dtype)
    p = np.stack([(e[3 * i] * x + e[3 * i + 1] * y) * dtype(pf) for i in range(3)], -1)
    neg = p[..., 0] < 0
    p[neg] = -p[neg]
    return p, neg


def main(n, paths):
    r = sums.read(paths[0])
    h, pf = r["imgY"] // 2, int(r["bp_padding_factor"])
    shape, init = (r["bp_mdlZ"], r["bp_mdlY"], r["bp_mdlX"]), (r["bp_mdlInitZ"], r["bp_mdlInitY"])
    host = splat.Host(h, pf)
    want, relion = np.zeros((*shape, 3)), np.zeros((*shape, 3), np.float32)
    planes = 0
    for path in paths[:n]:
        e, rows = images(sums.read(path))
        host.batch(e, rows)
        planes += len(e)
        for k, v in zip(e, rows):
            for out, dtype in ((want, np.float64), (relion, np.float32)):
                p, neg = points(k, h, pf, dtype)
                v2 = v.copy()
                v2[neg, 1] = -v2[neg, 1]
                keep = v2[..., 2] > 0
                splat_at(out, p[keep], v2[keep], init, dtype)
    got = host.read(shape, init)
    line = {"gate": "chip splat against float64", "records": min(n, len(paths)), "size": r["imgY"], "orientations": planes}
    for k, name in enumerate(("real", "imag", "weight")):
        den = np.linalg.norm(want[..., k])
        line[f"chip_{name}"] = float(f"{np.linalg.norm(got[..., k] - want[..., k]) / den:.4g}")
        line[f"relion_fp32_{name}"] = float(f"{np.linalg.norm(relion[..., k] - want[..., k]) / den:.4g}")
    line["pass"] = all(line[f"chip_{k}"] < 1e-8 for k in ("real", "imag", "weight"))
    print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
