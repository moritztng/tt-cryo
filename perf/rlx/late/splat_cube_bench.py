"""One-chip screen of the integer splat kernel (tt_relion/kernels/splat_cube): parity and seconds per pixel on a core.

Every core of the grid owns one cube of C^3 voxels (96-bit sums, 36 B a voxel) and adds NR pages of PP random pixels.
Parity: the cubes read back must equal the same terms in Python integers, word for word (NR_CHECK pages a core).
Timing: NR = 0 is the cube's load and store alone; the slope over NR is the cost of a page, with the NoC read of
every page (mode 0) and without (mode 1, the first page added NR times). AICLK is sampled during every timed run.
Mode 2 is the splat as the job would run it: a core gets its cube's origin and NH half planes of a size-SIZE image
(padding 2), drops the planes that pass its cube by (their normals, held in L1), finds its pixels in the others
and reads their runs from the image rows. Parity as above against a brute force over every pixel. Timing: all NH
half planes against a random cube a core (the slowest core sets the wall), and against a cube far outside the
volume, where nearly every plane is dropped: that is the cost of asking. Last, the job's form: the volume's
whole half sphere of cubes resident in DRAM, dealt to the cores by expected load, one batch of NH half planes.
  TT_VISIBLE_DEVICES=16 timeout 900 python splat_cube_bench.py [C=24] [PP=8] [SIZE=258]
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from _tt import Clock, open_dev  # noqa: E402

import ttnn  # noqa: E402
from tt_bio import core_split  # noqa: E402
from tt_relion.kdir import kernel_dir  # noqa: E402

C = int(sys.argv[1]) if len(sys.argv) > 1 else 24
PP = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 258
S, NR_MAX, NR_CHECK = C + 1, 2048, 16
CW, PW = S * S * S * 9, PP * 10
dev, nodes = open_dev()
g = dev.compute_with_storage_grid_size()
ncores, grid, cg1, cg2, _, _ = core_split.split_work_to_cores(g, g.x * g.y, 0)
rng = np.random.default_rng(0)


def pixels(n):
    """n pixels as uint32 [n, 10]: corner voxel, fx, fy, fz (Q30), real, imag, weight (int64 as lo, hi; up to 46 bits)."""
    p = np.zeros((n, 10), np.uint32)
    x, y, z = (rng.integers(0, C, n) for _ in range(3))
    p[:, 0] = (z * S + y) * S + x
    p[:, 1:4] = rng.integers(0, 1 << 30, (n, 3))
    p[::97, 1:4] = 0                                    # a zero fraction gives the weight 2^31
    v = rng.integers(-(1 << 45), 1 << 45, (n, 3)) >> rng.integers(0, 40, (n, 3))
    p[:, 4::2] = (v & 0xffffffff).astype(np.uint32)
    p[:, 5::2] = ((v >> 32) & 0xffffffff).astype(np.uint32)
    return p, v


def reference(p, v, acc=None):
    """The cube of one core in Python integers -> uint32 [S^3 * 9]. acc: sums to add to (returned instead)."""
    words = acc is None
    acc = [0] * (S * S * S * 3) if words else acc
    one = 1 << 30
    for i in range(len(p)):
        fx, fy, fz = (int(t) for t in p[i, 1:4])
        val = [int(t) for t in v[i]]
        for dz in (0, 1):
            for dy in (0, 1):
                zy = ((fz if dz else one - fz) * (fy if dy else one - fy) + (1 << 28)) >> 29
                for dx in (0, 1):
                    gw = (zy * (fx if dx else one - fx) + (1 << 29)) >> 30
                    q = 3 * (int(p[i, 0]) + (dz * S + dy) * S + dx)
                    for k in range(3):
                        acc[q + k] += gw * val[k]
    if not words:
        return acc
    return to_words(acc)


def to_words(acc):
    out = np.zeros(S * S * S * 9, np.uint32)
    for i, a in enumerate(acc):
        a &= (1 << 96) - 1
        out[3 * i:3 * i + 3] = (a & 0xffffffff, (a >> 32) & 0xffffffff, a >> 64)
    return out


def put(a):
    return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a).view(np.int32)), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)


P, V = pixels(ncores * NR_MAX * PP)
PIX = put(P.reshape(ncores * NR_MAX, PW))
CUBE = put(np.zeros((ncores, CW), np.uint32))
KDIR = kernel_dir("splat_cube")

# mode 2: NO orientations at padding 2, each a half plane and its mirror, over NI size-SIZE images; a core owns one cube
R, NO, NI = SIZE // 2, 2048, 32
ROWS, W, NH = 2 * R + 1, R + 1, 2 * NO
YY, XX = np.meshgrid(np.arange(-R, R + 1), np.arange(W), indexing="ij")
INSIDE = XX * XX + YY * YY <= R * R
A = np.zeros((NH, 2, 3), np.int64)                      # a0, a1 in Q40
HDR = np.zeros((NH, 20), np.uint32)
NRM = np.zeros((1, NO * 3), np.uint32)
for o in range(NO):
    u, w = np.linalg.qr(rng.normal(size=(3, 2)))[0].T
    for h, sign in ((2 * o, 1), (2 * o + 1, -1)):
        A[h] = [[int(round(sign * 2 * float(t) * 2.0**40)) for t in u], [int(round(sign * 2 * float(t) * 2.0**40)) for t in w]]
        HDR[h, 0:12:2] = (A[h].reshape(6) & 0xffffffff).astype(np.uint32)
        HDR[h, 1:12:2] = ((A[h].reshape(6) >> 32) & 0xffffffff).astype(np.uint32)
        for i in range(3):
            fr, ex = math.frexp(1.0 / max(1, abs(int(A[h, 0, i]))))
            HDR[h, 12 + i], HDR[h, 15 + i] = min(2**32 - 1, math.floor(fr * 2.0**32)), 32 - ex
        HDR[h, 18], HDR[h, 19] = sign < 0, o % NI * ROWS
    NRM[0, 3 * o:3 * o + 3] = np.round(np.cross(u, w) * 2.0**30).astype(np.int64) & 0xffffffff
IMG = (rng.normal(size=(NI, ROWS, W, 3)) * 2.0 ** rng.integers(-30, 21, (NI, ROWS, W, 3))).astype(np.float32)    # as the host sends them
IMG[:, ::7, ::5] = 0
IV = IMG.astype(np.float64) * 2.0**24                               # what the core makes of them: units of 2^-24,
IV = (np.sign(IV) * np.floor(np.abs(IV) + 0.5)).astype(np.int64)     # nearest, ties away from zero
NC = 2 * R // C + 1                                     # cubes along x; y and z have 2 NC, origin in the middle
cand = np.array([(cx, cy, cz) for cx in range(NC) for cy in range(-NC, NC) for cz in range(-NC, NC)])
cand = cand[(np.where(cand >= 0, cand, -(cand + 1)).astype(float) ** 2).sum(1) <= (2 * R / C) ** 2]    # every cube the sphere touches
LO = cand[rng.choice(len(cand), ncores, replace=False)] * C


def hits(lo, nh):
    """Per half plane < nh: the pixels (y index, x) whose lower corner voxel is in the cube at lo, and their Q40 points."""
    out = []
    for h in range(nh):
        X = A[h, 0][None, None, :] * XX[..., None] + A[h, 1][None, None, :] * YY[..., None]
        c = X >> 40
        ok = INSIDE & ((X[..., 0] > 0) if h & 1 else (X[..., 0] >= 0)) & ((c >= lo) & (c < lo + C)).all(-1)
        out.append((np.nonzero(ok), X[ok]))
    return out


def reference2(lo, nh, times=1):
    acc = [0] * (S * S * S * 3)
    for h, ((yi, xi), X) in enumerate(hits(lo, nh)):
        if len(yi) == 0:
            continue
        p = np.zeros((len(yi), 10), np.uint32)
        c = (X >> 40) - lo
        p[:, 0] = (c[:, 2] * S + c[:, 1]) * S + c[:, 0]
        p[:, 1:4] = ((X & ((1 << 40) - 1)) + (1 << 9)) >> 10
        v = IV[h // 2 % NI, yi, xi].copy()
        if h & 1:
            v[:, 1] = -v[:, 1]
        reference(p, v, acc)
    return to_words([a * times for a in acc])


def counts(nh, org):
    """Per cube of org: the pixels of half planes < nh that fall in it, and how many of those planes have any."""
    key = {tuple(int(t) for t in org[j] // C): j for j in range(len(org))}
    npx, npl = np.zeros(len(org), np.int64), np.zeros(len(org), np.int64)
    for h in range(nh):
        X = A[h, 0][None, None, :] * XX[..., None] + A[h, 1][None, None, :] * YY[..., None]
        ok = INSIDE & ((X[..., 0] > 0) if h & 1 else (X[..., 0] >= 0))
        cubes, n = np.unique((X[ok] >> 40) // C, axis=0, return_counts=True)
        for c, k in zip(cubes, n):
            j = key.get(tuple(int(t) for t in c))
            if j is not None:
                npx[j] += k
                npl[j] += 1
    return npx, npl


HEAD, IMGT, NORM = put(HDR), put(IMG.view(np.uint32).reshape(NI * ROWS, W * 3)), put(NRM)
FAR = np.full((ncores, 3), 30000)                       # cubes no plane's disc reaches; one plane in ~2,000 passes near them
ALL = cand * C


def deal(org, one=False):
    """Cubes to cores -> (the deal as a tensor: page, origin per cube, grouped by core; per core its first entry and count;
    per core its cubes). one: cube j to core j. Else heaviest first to the lightest core, a cube's load taken as
    1 / its distance from the origin (planes through the origin fill a shell of cubes evenly)."""
    mine = [[j] for j in range(ncores)] if one else [[] for _ in range(ncores)]
    if not one:
        w = 1 / np.sqrt(((np.asarray(org) / C + .5) ** 2).sum(1))
        load = np.zeros(ncores)
        for j in np.argsort(-w, kind="stable"):
            k = int(np.argmin(load))
            load[k] += w[j]
            mine[k].append(int(j))
    flat = [j for m in mine for j in m]
    tab = np.concatenate([np.array(flat, np.int64)[:, None], np.asarray(org, np.int64)[flat]], 1)
    first = np.cumsum([0] + [len(m) for m in mine[:-1]])
    return put((tab.reshape(1, -1) & 0xffffffff).astype(np.uint32)), [(int(f), len(m)) for f, m in zip(first, mine)], mine


def run(nr, mode, vol=None, out=None):
    """Modes 0, 1: nr pages of pixels into a cube a core. Mode 2: nr half planes into vol = (cubes, their deal).
    Mode 3: vol's sums as float64 into out, a page a cube."""
    def cb(i, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=page)
        return ttnn.CBDescriptor(total_size=page, core_ranges=grid, format_descriptors=[fmt])

    cube, (tab, share, _) = vol or (CUBE, ONE)
    rt = ttnn.RuntimeArgs()
    core = 0
    for group in (cg1, cg2):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [*share[core], nr] if mode >= 2 else [core, core * NR_MAX, nr]
                    core += 1
    assert core == ncores
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    io = [cube, out if mode == 3 else IMGT if mode == 2 else PIX, HEAD, NORM, tab]
    k = ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=grid, compile_time_args=sum((acc(t) for t in io), []) + [S, PP, mode, R, NO * 12, int(tab.shape[-1]) * 4],
                              runtime_args=rt, common_runtime_args=[t.buffer_address() for t in io], config=ttnn.ReaderConfigDescriptor())
    cbs = [cb(0, CW * 4), cb(1, max(PW * 4, W * 12 + 64)), cb(2, 80), cb(3, NO * 12), cb(4, int(tab.shape[-1]) * 4)]
    t0 = time.perf_counter()
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    ttnn.synchronize_device(dev)
    return time.perf_counter() - t0


def cubes_back(t, n):
    return np.ascontiguousarray(ttnn.to_torch(t).numpy()).view(np.uint32).reshape(n, CW)


ONE, ONE_FAR = deal(LO, one=True), deal(FAR, one=True)

# parity: NR_CHECK pages a core into zero cubes
run(NR_CHECK, 0)
got = cubes_back(CUBE, ncores)
bad = 0
for j in (0, 1, ncores // 2, ncores - 1):
    a = j * NR_MAX * PP
    bad += int((got[j] != reference(P[a:a + NR_CHECK * PP], V[a:a + NR_CHECK * PP])).sum())
print(json.dumps(dict(check="parity", cores=ncores, cube=C, pixels_a_core=NR_CHECK * PP, cores_checked=4, words_differ=bad)), flush=True)

for mode in (0, 1):
    run(1, mode)                                        # the mode's build
    walls = {}
    clk = Clock(nodes)
    for nr in (0, 512, NR_MAX):
        walls[nr] = min(run(nr, mode) for _ in range(3))
    lo, med = clk.stop()
    per_page = (walls[NR_MAX] - walls[512]) / (NR_MAX - 512)
    print(json.dumps(dict(mode="read every page" if mode == 0 else "adds only", cores=ncores, cube=C, pixels_a_page=PP,
                          cube_load_store_s=round(walls[0], 4), s_512=round(walls[512], 4), s_2048=round(walls[NR_MAX], 4),
                          us_a_pixel_a_core=round(per_page / PP * 1e6, 3), us_a_page=round(per_page * 1e6, 2),
                          aiclk_min=lo, aiclk_med=med, load1=open("/proc/loadavg").read().split()[0])), flush=True)

# mode 2. Parity: 64 half planes into zero cubes, the four cores with the most pixels against the brute force.
CUBE = put(np.zeros((ncores, CW), np.uint32))
run(64, 2)
got = cubes_back(CUBE, ncores)
bad, nz = 0, [0, 0]
n64 = counts(64, LO)[0]
check = np.argsort(n64)[-4:]
for j in check:
    want = reference2(LO[j], 64)
    bad += int((got[j] != want).sum())
    nz[0] += int((got[j] != 0).sum())
    nz[1] += int((want != 0).sum())
print(json.dumps(dict(check="parity planes", size=SIZE, cube=C, half_planes=64, cores_checked=4, pixels=int(n64[check].sum()),
                      words_nonzero_chip=nz[0], words_nonzero_want=nz[1], words_differ=bad)), flush=True)
npx, npl = counts(NH, LO)
walls = {}
clk = Clock(nodes)
for key in (0, NH, "far"):
    walls[key] = min(run(NH if key == "far" else key, 2, (CUBE, ONE_FAR) if key == "far" else None) for _ in range(3))
lo, med = clk.stop()
print(json.dumps(dict(mode="planes", size=SIZE, cube=C, cores=ncores, half_planes=NH, s_0=round(walls[0], 4), s_far=round(walls["far"], 4),
                      s_all=round(walls[NH], 4), pixels_mean_core=round(float(npx.mean()), 1), pixels_max_core=int(npx.max()),
                      planes_hit_mean_core=round(float(npl.mean()), 1), planes_hit_max_core=int(npl.max()),
                      us_a_half_plane_dropped=round((walls["far"] - walls[0]) / NH * 1e6, 3),
                      us_a_pixel_slowest_core=round((walls[NH] - walls["far"]) / max(1, npx.max()) * 1e6, 3),
                      aiclk_min=lo, aiclk_med=med, load1=open("/proc/loadavg").read().split()[0])), flush=True)

# The job's form: every cube of the half sphere resident, batches of NH half planes (NO orientations, about NO / 17
# particles at the it026 shape) added one after the other into the same volume. The first run of this shape also
# builds the kernel, so the wall is the second batch's; s_0 is the cubes' loads and stores alone. Parity on four
# cubes of a few thousand pixels after both batches: twice the brute force's sums.
NV = len(ALL)
VOL, DEAL = put(np.zeros((NV, CW), np.uint32)), deal(ALL)
vpx = counts(NH, ALL)[0]
run(0, 2, (VOL, DEAL))
clk = Clock(nodes)
wall0 = run(0, 2, (VOL, DEAL))
walls = [run(NH, 2, (VOL, DEAL)) for _ in range(2)]
lo, med = clk.stop()
wall = walls[1]
got = cubes_back(VOL, NV)
check = np.argsort(np.abs(vpx - 3000))[:4]
bad = sum(int((got[j] != reference2(ALL[j], NH, 2)).sum()) for j in check)
dealt = np.array([vpx[m].sum() for m in DEAL[2]])
print(json.dumps(dict(mode="volume", size=SIZE, cube=C, cores=ncores, cubes=NV, volume_mb=round(NV * CW * 4 / 1e6), half_planes=NH,
                      batches=2, pixels=int(vpx.sum()), pixels_a_core_mean=int(dealt.mean()), pixels_a_core_max=int(dealt.max()),
                      cubes_checked=4, pixels_checked=int(vpx[check].sum()), words_differ=bad, s_0=round(wall0, 4),
                      s_batch_1=round(walls[0], 4), s_batch=round(wall, 4),
                      us_a_pixel_slowest_core=round((wall - wall0) / max(1, dealt.max()) * 1e6, 3),
                      chip_ms_a_particle=round(wall / (NO / 17) * 1e3, 2), aiclk_min=lo, aiclk_med=med,
                      load1=open("/proc/loadavg").read().split()[0])), flush=True)

# The volume back: every sum as float64 bits, made on the cores (24 B a voxel instead of 36), then read to the host.
# Parity: every sum of every cube against Python's correctly rounded int -> float of the words read above.
# The convert zeroes the sums it has read, so the first run (which also builds the kernel) is the one checked and the
# second, over the zeroed volume into a second tensor, the one timed: the same loads, conversions and stores.
OUT = put(np.zeros((NV, S * S * S * 6), np.uint32))
run(0, 3, (VOL, DEAL), OUT)
clk = Clock(nodes)
wall3 = run(0, 3, (VOL, DEAL), put(np.zeros((NV, S * S * S * 6), np.uint32)))
t0 = time.perf_counter()
f64 = np.ascontiguousarray(ttnn.to_torch(OUT).numpy()).view(np.float64).reshape(NV, S * S * S * 3)
back = time.perf_counter() - t0
lo, med = clk.stop()
nzc = np.nonzero((got != 0).any(1))[0]
nzc = nzc[:: max(1, len(nzc) // 32)]                                    # ~32 cubes with sums, spread over the volume
w = got[nzc].astype(object)
ints = w[:, 0::3] + (w[:, 1::3] << 32) + (w[:, 2::3] << 64)
want = np.array([[math.ldexp(float(a - (1 << 96) if a >> 95 else a), -55) for a in row] for row in ints])
print(json.dumps(dict(mode="volume as float64", cubes=NV, mb=round(NV * S * S * S * 24 / 1e6), cubes_checked=len(nzc),
                      sums_checked=int(want.size), sums_nonzero=int((want != 0).sum()),
                      bits_differ=int((want.view(np.uint64) != f64[nzc].view(np.uint64)).sum()),
                      s_convert_chip=round(wall3, 4), s_read_host=round(back, 4), aiclk_min=lo, aiclk_med=med,
                      load1=open("/proc/loadavg").read().split()[0])), flush=True)
