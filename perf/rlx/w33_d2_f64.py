"""The w33 micro-benchmark's device d2 against a float64 reference, no device needed.

python perf/rlx/w33_d2_f64.py DIR   (DIR holds d2_<leg>.npy saved by w33_projbench.py --save)

Rebuilds w33_projbench's inputs from its seed, projects the float32 model in float64 with relion._project
(RELION's trilinear, verified bit-identical to RELION), shifts in float64 and sums w |ref - sh|^2 in float64.
Every arm's d2 is then compared with that, so the int8 table's error is measured against the exact answer
and not against the int16 table.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w33_projbench import rotations  # noqa: E402
from tt_cryo.refine.relion import _project  # noqa: E402


def inputs():
    rng = np.random.default_rng(33)
    X, Y, Z, R = 141, 280, 280, 92
    mdl = rng.standard_normal((X * Y * Z, 2)).astype(np.float32) * 0.05
    xs = np.arange(0, R + 1, dtype=np.int32)
    ys = np.arange(-R, R + 1, dtype=np.int32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    r2 = xx * xx + yy * yy
    m = (r2 > 0) & (r2 <= R * R) & ~((xx == 0) & (yy < 0))
    x, y = xx[m].astype(np.float32), yy[m].astype(np.float32)
    P = len(x)
    N, PER, T = 12, 343, 9
    eul = rotations(rng, N, PER, 4.0)
    xr = rng.standard_normal((N, P)).astype(np.float32) * 0.1
    xi = rng.standard_normal((N, P)).astype(np.float32) * 0.1
    w = (np.abs(rng.standard_normal((N, P))) + 0.1).astype(np.float32)
    tx = rng.uniform(-0.1, 0.1, N * T).astype(np.float32)
    ty = rng.uniform(-0.1, 0.1, N * T).astype(np.float32)
    return (X, Y, Z), mdl, x, y, eul, xr, xi, w, tx, ty, N, PER, T


def reference():
    (X, Y, Z), mdl, x, y, eul, xr, xi, w, tx, ty, N, PER, T = inputs()
    f64 = torch.float64
    M = torch.from_numpy(mdl).to(f64)
    xt, yt = torch.from_numpy(x).to(f64), torch.from_numpy(y).to(f64)
    out = np.empty((N, PER, T))
    for n in range(N):
        e = torch.from_numpy(eul[n * PER:(n + 1) * PER]).to(f64)
        rr, ri = _project(torch, M, xt, yt, e, X, Y, Z, -140, -140, 128 * 128, 1)
        ph = (xt[None] * torch.from_numpy(tx[n * T:(n + 1) * T]).to(f64)[:, None]
              + yt[None] * torch.from_numpy(ty[n * T:(n + 1) * T]).to(f64)[:, None])
        a, b = torch.from_numpy(xr[n]).to(f64), torch.from_numpy(xi[n]).to(f64)
        c, s = torch.cos(ph), torch.sin(ph)
        sr, si = c * a - s * b, c * b + s * a
        wn = torch.from_numpy(w[n]).to(f64)
        dr = rr[:, None] - sr[None]
        di = ri[:, None] - si[None]
        out[n] = ((dr * dr + di * di) * wn).sum(-1).numpy()
    return out


def main():
    d = Path(sys.argv[1])
    ref = reference()                                    # [N, PER, T]
    lay = {"n_o_t": ref.reshape(-1), "n_t_o": ref.transpose(0, 2, 1).reshape(-1)}
    s1 = np.load(d / "d2_s1.npy").astype(np.float64)
    pick = min(lay, key=lambda k: np.abs(lay[k] - s1).max())
    r = lay[pick]
    res = {"layout": pick, "ref_mean": float(r.mean())}
    # what the weights see: d2 differences across one particle's orientations, so the error is also quoted
    # against that particle's d2 spread (std over its orientations and translations)
    spread = r.reshape(ref.shape[0], -1).std(1)
    res["spread"] = spread.tolist()
    for f in sorted(d.glob("d2_*.npy")):
        v = np.load(f).astype(np.float64)
        rel = np.abs(v - r) / np.abs(r)
        err = np.abs(v - r)
        res[f.stem[3:]] = {"max_rel": float(rel.max()), "mean_rel": float(rel.mean()),
                           "p99_rel": float(np.quantile(rel, 0.99)), "max_abs": float(err.max()),
                           "max_abs_over_spread": float((err.reshape(spread.shape[0], -1) / spread[:, None]).max())}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
