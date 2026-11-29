# Where does the joined map depart from its own halves? Per shell: FSC(c,h1), FSC(c,h2), FSC(h1,h2), FSC(c,h1+h2),
# and the real-space radial profile of the residual after per-shell amplitude matching.
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perf/rlx"))
from fsc import read, fsc, shells
for d in sys.argv[1:]:
    c, px = read(d + "/run_class001.mrc"); h1 = read(d + "/run_half1_class001_unfil.mrc")[0]; h2 = read(d + "/run_half2_class001_unfil.mrc")[0]
    n = c.shape[0]; ks = [n // 12, n // 6, n // 3, n // 2 - 1]
    f = dict(c1=fsc(c, h1), c2=fsc(c, h2), h12=fsc(h1, h2), cs=fsc(c, h1 + h2))
    print(d, " ".join("s%d: c1 %.4f c2 %.4f h12 %.4f cs %.4f ideal_c1 %.4f |" % (k, f["c1"][k], f["c2"][k], f["h12"][k], f["cs"][k], np.sqrt((1 + f["h12"][k]) / 2)) for k in ks))
    # per-shell least-squares fit c ~ a*h1 + b*h2
    C, H1, H2 = np.fft.rfftn(c), np.fft.rfftn(h1), np.fft.rfftn(h2)
    s, m = shells(n); bc = lambda x: np.bincount(s[m], x.ravel()[m])
    a11, a22, a12 = bc(abs(H1) ** 2), bc(abs(H2) ** 2), bc((H1 * H2.conj()).real)
    b1, b2 = bc((C * H1.conj()).real), bc((C * H2.conj()).real)
    det = a11 * a22 - a12 ** 2; a = (b1 * a22 - b2 * a12) / det; b = (b2 * a11 - b1 * a12) / det
    print("   fit c = a*h1 + b*h2:", " ".join("s%d a %.3f b %.3f" % (k, a[k], b[k]) for k in ks))
    sh = np.minimum(s, n // 2 - 1).reshape(C.shape)
    R = C - a[sh] * H1 - b[sh] * H2; R[s.reshape(C.shape) >= n // 2] = 0; C2 = C.copy(); C2[s.reshape(C.shape) >= n // 2] = 0
    r, cc = np.fft.irfftn(R, c.shape), np.fft.irfftn(C2, c.shape)
    g = np.indices(c.shape) - n // 2; rad = np.sqrt((g ** 2).sum(0)).astype(int).ravel()
    er, ec = np.bincount(rad, (r ** 2).ravel()), np.bincount(rad, (cc ** 2).ravel()); cnt = np.bincount(rad)
    print("   residual rms / map rms by radius (px):", " ".join("r%d %.3f/%.3f" % (k, np.sqrt(er[k] / cnt[k]) * 1e3, np.sqrt(ec[k] / cnt[k]) * 1e3) for k in (10, 40, 80, 120, 134, 150, 170, 200, 250)))
    print("   residual energy fraction total %.4f, inside r<134 %.4f of residual" % (er.sum() / ec.sum(), er[:134].sum() / er.sum()))
