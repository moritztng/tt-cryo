"""Projection error of a block-scaled int8 table vs the shipped int16 one, both against a float64 reference.

python perf/rlx/w33_quant_acc.py HALF_MAP.mrc MODEL.star [--n 64]

Builds the Fourier volume the refine projector reads (2x zero padding, r <= 140 padded voxels), quantizes it like
table_blk16 (5x5x5 blocks sharing a power-of-two scale: 15-bit or 7-bit signed mantissa), takes trilinear central
slices at random orientations in float64 from all three, and prints, per resolution shell, the quantization error power
relative to the slice power, times the shell's SSNR from the model star (error power / data noise power).
"""
import json
import sys

import numpy as np

R_MAX, PAD = 140, 2


def read_mrc(path):
    with open(path, "rb") as f:
        h = np.frombuffer(f.read(1024), np.int32)
        nx, ny, nz, mode, next_ = h[0], h[1], h[2], h[3], h[23]
        assert mode == 2
        f.seek(1024 + int(next_))
        return np.frombuffer(f.read(), np.float32, nx * ny * nz).reshape(nz, ny, nx).astype(np.float64)


def ssnr(path):
    rows, on, cols = [], False, {}
    for ln in open(path):
        if ln.startswith("data_model_class_1"):
            on = True
            continue
        if on and ln.startswith("_rln"):
            cols[ln.split()[0]] = len(cols)
        elif on and cols and ln.strip() and not ln.startswith(("loop_", "_", "#")):
            rows.append(ln.split())
        elif on and rows and not ln.strip():
            break
    return np.array([float(r[cols["_rlnSsnrMap"]]) for r in rows])


def main():
    vol = read_mrc(sys.argv[1])
    snr = ssnr(sys.argv[2])
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 64
    N = vol.shape[0]
    big = np.zeros((PAD * N,) * 3)
    o = (PAD * N - N) // 2
    big[o:o + N, o:o + N, o:o + N] = vol
    F = np.fft.fftshift(np.fft.rfftn(np.fft.ifftshift(big)), axes=(0, 1))
    del big
    c = PAD * N // 2
    V = F[c - R_MAX:c + R_MAX, c - R_MAX:c + R_MAX, :R_MAX + 1]  # [z, y, x], x >= 0
    del F
    V = V / np.abs(V).max()

    def quant(bits):
        out = np.empty_like(V)
        mmax = (1 << (bits - 1)) - 1
        Z, Y, X = V.shape
        for bz in range(0, Z, 4):
            for by in range(0, Y, 4):
                for bx in range(0, X, 4):
                    blk = V[bz:bz + 5, by:by + 5, bx:bx + 5]
                    m = max(np.abs(blk.real).max(), np.abs(blk.imag).max())
                    s = 2.0 ** (np.floor(np.log2(m)) - (bits - 2)) if m > 0 else 1.0
                    q = lambda a: np.clip(np.round(a / s), -mmax, mmax) * s  # noqa: E731
                    out[bz:bz + 4, by:by + 4, bx:bx + 4] = (q(blk.real) + 1j * q(blk.imag))[:4, :4, :4]
        return out

    tabs = {"f64": V, "i16": quant(16), "i8": quant(8)}
    rng = np.random.default_rng(5)
    R = 128
    xs, ys = np.meshgrid(np.arange(0, R + 1), np.arange(-R, R + 1), indexing="xy")
    m = (xs * xs + ys * ys <= R * R)
    px, py = xs[m].astype(np.float64), ys[m].astype(np.float64)
    shell = np.round(np.hypot(px, py) * N / (PAD * N)).astype(int)  # shell index in the unpadded box
    acc = {k: np.zeros(shell.max() + 1) for k in ("sig", "i16", "i8")}
    rel = {"i16": [], "i8": []}
    for _ in range(n):
        q = rng.standard_normal(4)
        w, a, b, d = q / np.linalg.norm(q)
        Rm = np.array([[1 - 2 * (b * b + d * d), 2 * (a * b - w * d), 2 * (a * d + w * b)],
                       [2 * (a * b + w * d), 1 - 2 * (a * a + d * d), 2 * (b * d - w * a)],
                       [2 * (a * d - w * b), 2 * (b * d + w * a), 1 - 2 * (a * a + b * b)]])
        k = Rm[:, 0:1] * px + Rm[:, 1:2] * py
        neg = k[0] < 0
        k[:, neg] *= -1
        x0 = np.floor(k[0]).astype(int)
        y0 = np.floor(k[1]).astype(int)
        z0 = np.floor(k[2]).astype(int)
        fx, fy, fz = k[0] - x0, k[1] - y0, k[2] - z0
        ok = (x0 + 1 <= R_MAX) & (np.abs(y0) + 1 < R_MAX) & (np.abs(z0) + 1 < R_MAX)
        sl = {}
        for name, T in tabs.items():
            v = np.zeros(px.size, complex)
            for dz in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        wgt = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * (fz if dz else 1 - fz)
                        v[ok] += wgt[ok] * T[z0[ok] + dz + R_MAX, y0[ok] + dy + R_MAX, x0[ok] + dx]
            v[neg] = np.conj(v[neg])
            sl[name] = v
        acc["sig"] += np.bincount(shell, np.abs(sl["f64"]) ** 2, shell.max() + 1)
        for q_ in ("i16", "i8"):
            e = np.abs(sl[q_] - sl["f64"])
            acc[q_] += np.bincount(shell, e ** 2, shell.max() + 1)
            nz = np.abs(sl["f64"]) > 0
            rel[q_].append(e[nz] / np.abs(sl["f64"][nz]))
    out = {}
    for q_ in ("i16", "i8"):
        r = np.concatenate(rel[q_])
        ratio = acc[q_] / np.maximum(acc["sig"], 1e-300)
        s = snr[:ratio.size] if snr.size >= ratio.size else np.r_[snr, np.zeros(ratio.size - snr.size)]
        out[q_] = {"rel_err_mean": float(r.mean()), "rel_err_median": float(np.median(r)),
                   "rel_err_p99": float(np.percentile(r, 99)), "rel_err_max": float(r.max()),
                   "err_power_over_signal_max_shell": float(ratio[1:].max()),
                   "err_power_over_noise_max_shell": float((ratio * s)[1:].max()),
                   "err_power_over_noise_shell_argmax": int(np.argmax((ratio * s)[1:]) + 1)}
    print(json.dumps({"n_orient": n, "pixels": int(px.size), "box": N, **out}, indent=1))


if __name__ == "__main__":
    main()
