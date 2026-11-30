"""Float64 gate of the chip back-projection on recorded particles.

  python perf/rlx/late/splat_replay.py <particles> <sums.*.bin> ...

Each record becomes what the RELION patch sends (fp32): its shifted images A_t for the translations that carry
weight, its weight image W (zero where RELION drops the pixel) and, per significant orientation, the matrix and the
terms (t, w_t). They go through splat.Host (the kernel's own code built for the host) and the volume read back is
compared with a float64 splat of sum_t w_t A_t and (sum_t w_t) W, formed in float64 from the same fp32 inputs,
straight from the matrices. Beside it the same weighted images splatted as RELION does: values, coordinates,
weights, products and sums in fp32. Relative L2 per array; the gate is < 1e-8.
"""
import json
import sys

import numpy as np

from tt_relion import splat, sums


def request(r):
    """Host.batch's arguments for one record (image 0 is W, then one A_t per translation with weight)."""
    f32 = np.float32
    nx, ny = r["imgX"], r["imgY"]
    h, pix = ny // 2, np.arange(r["image_size"])
    x, iy = pix % nx, pix // nx
    y = np.where(iy > h, iy - ny, iy)
    keep = x < np.sqrt((h * h - y * y).astype(f32)).astype(np.int64)
    pix, x, y = pix[keep], x[keep], y[keep]
    assert int(f32(r["bp_maxR2"])) >= h * h                 # no kept pixel is beyond RELION's radius cut, whatever the matrix
    w, o = sums._weights(r)
    t = np.flatnonzero(w.any(0))
    ctf, m = r["ctfs"].astype(np.float64)[pix], r["Minvsigma2s"].astype(np.float64)[pix]
    gain = m if r["ctf_premultiplied"] else m * ctf
    A = sums._phases(r, x, y)[t] * (gain * (r["Fimg_nomask_real"].astype(np.float64) + 1j * r["Fimg_nomask_imag"])[pix])
    rows = np.zeros((1 + len(t), 2 * h + 1, h + 1, 2), f32)
    rows[0, y + h, x, 0] = np.maximum(gain * ctf, 0)
    rows[1:, y + h, x, 0], rows[1:, y + h, x, 1] = A.real, A.imag
    oo, tt = np.nonzero(w[:, t])
    return r["eulers"].reshape(-1, 9)[o], np.zeros(len(o), np.int64), np.bincount(oo, minlength=len(o)), 1 + tt, w[:, t][oo, tt].astype(f32), rows


def weighted(wimg, cnt, timg, tw, rows):
    """The orientations' weighted images [O, rows, pixels, 3] (real, imag, weight) in float64."""
    rows, tw, at = rows.astype(np.float64), tw.astype(np.float64), np.cumsum(cnt) - cnt
    return np.stack([np.concatenate([np.tensordot(tw[a:a + c], rows[timg[a:a + c]], 1), tw[a:a + c].sum() * rows[i, ..., :1]], -1)
                     for i, c, a in zip(wimg, cnt, at)])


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
    planes = terms = images = 0
    for path in paths[:n]:
        e, *req = request(sums.read(path))
        host.batch(e, *req)
        planes, terms, images = planes + len(e), terms + len(req[2]), images + len(req[4])
        for k, v in zip(e, weighted(*req)):
            for out, dtype in ((want, np.float64), (relion, np.float32)):
                p, neg = points(k, h, pf, dtype)
                v2 = v.astype(dtype)
                v2[neg, 1] = -v2[neg, 1]
                keep = v2[..., 2] > 0
                splat_at(out, p[keep], v2[keep], init, dtype)
    got = host.read(shape, init)
    line = {"gate": "chip splat against float64", "records": min(n, len(paths)), "size": r["imgY"], "orientations": planes, "terms": terms, "images": images}
    for k, name in enumerate(("real", "imag", "weight")):
        den = np.linalg.norm(want[..., k])
        line[f"chip_{name}"] = float(f"{np.linalg.norm(got[..., k] - want[..., k]) / den:.4g}")
        line[f"relion_fp32_{name}"] = float(f"{np.linalg.norm(relion[..., k] - want[..., k]) / den:.4g}")
    line["pass"] = all(line[f"chip_{k}"] < 1e-8 for k in ("real", "imag", "weight"))
    print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
