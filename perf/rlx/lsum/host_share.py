"""Host share of Resident.wavg_shells: the same call as chip_wavg.py with the kernel replaced by zeros."""
import sys, time, types, zlib
import numpy as np
sys.path.insert(0, __file__.rsplit("/perf/", 1)[0])
import torch
sys.modules["ttnn"] = ttnn = types.SimpleNamespace(TILE_LAYOUT=0, ROW_MAJOR_LAYOUT=1, Tensor=object)
for m in ("tt_relion.oz_fused", "tt_relion.proj_lerp"):
    sys.modules[m] = types.SimpleNamespace(cand_compact=None, oz_combine=None, oz_cut=None, oz_fused=None, proj_rot=None,
                                           corner_table=None, T_MAX=16, VP=512)
import tt_relion.resident as res
from tt_relion import sums
res.ttnn.to_torch = torch.from_numpy
res.ttnn.deallocate = lambda t: None
kt = [0.0, 0, 0, 0]                  # -, rows, upload bytes, crc32 of the uploaded images
def kernel(tab, pix, rot, geom, img=None, T=0, fold=False):
    kt[1] += len(rot) * T; kt[2] += img.nbytes; kt[3] = zlib.crc32(img, kt[3])
    return np.zeros((len(rot) * T, 1024), np.float32)
res.proj_rot = kernel
paths = sums.records(sys.argv[1])[:int(sys.argv[2])]
batch = int(sys.argv[3])
r0 = res.Resident(None)
r0._put = lambda a, layout=None: np.ascontiguousarray(a, np.float32)
r0.tab, r0.geom, r0.pf, r0.free = None, {}, 2.0, 12 << 30
walls = []
for b0 in range(0, len(paths), batch):
    rs = [sums.read(p) for p in paths[b0:b0 + batch]]      # the model is the kernel's, not the host's
    r = rs[0]
    nx, ny, maxR, P = r["imgX"], r["imgY"], r["maxR"], r["image_size"]
    p = np.arange(P); x, iy = p % nx, p // nx
    y = np.where((iy > maxR) & (iy >= ny - maxR), iy - ny, iy)
    ires = r["Mresol_fine"].astype(np.int64); shells = r["image_current_size"] // 2 + 1
    wo = [sums._weights(q) for q in rs]
    cols = [np.flatnonzero(w.any(0)) for w, _ in wo]
    eul = np.concatenate([q["eulers"].reshape(-1, 9)[o] for q, (_, o) in zip(rs, wo)])
    on = np.array([len(o) for _, o in wo])
    g = np.stack([(q["ctfs"] if q["refs_are_ctf_corrected"] else np.full(P, q["part_scale"])).astype(np.float32) for q in rs])
    xr, xi = np.stack([q["Fimg_real"] for q in rs]), np.stack([q["Fimg_imag"] for q in rs])
    w = [w_[:, c] for (w_, _), c in zip(wo, cols)]
    tx = [q["trans_x"].astype(np.float64)[c] for q, c in zip(rs, cols)]; ty = [q["trans_y"].astype(np.float64)[c] for q, c in zip(rs, cols)]
    kt[1] = kt[2] = 0
    t0, c0 = time.time(), time.process_time()
    r0.wavg_shells("k", x.astype(np.float32), y.astype(np.float32), ires, shells, eul, on, w, xr, xi, g, tx, ty)
    dt, dc = time.time() - t0, time.process_time() - c0
    pairs = sum(int((a > 0).sum()) for a in w)
    print("batch %d particles %d orientations %d live translations %.1f pairs %d rows(o x t) %d upload MB %.0f readback MB %.1f host wall %.1f ms/particle cpu %.1f crc %08x" % (
        b0 // batch, len(rs), on.sum(), np.mean([len(c) for c in cols]), pairs, kt[1], kt[2] / 1e6, kt[1] * 4096 / 1e6, 1e3 * dt / len(rs), 1e3 * dc / len(rs), kt[3]))
