"""One-chip screen of the integer splat kernel (tt_relion/kernels/splat_cube): parity and seconds per pixel on a core.

Every core of the grid owns one cube of C^3 voxels (96-bit sums, 36 B a voxel) and adds NR pages of PP random pixels.
Parity: the cubes read back must equal the same terms in Python integers, word for word (NR_CHECK pages a core).
Timing: NR = 0 is the cube's load and store alone; the slope over NR is the cost of a page, with the NoC read of
every page (mode 0) and without (mode 1, the first page added NR times). AICLK is sampled during every timed run.
  TT_VISIBLE_DEVICES=16 timeout 900 python splat_cube_bench.py [C=24] [PP=8]
"""
import json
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
S, NR_MAX, NR_CHECK = C + 1, 2048, 16
CW, PW = S * S * S * 9, PP * 10
dev, nodes = open_dev()
g = dev.compute_with_storage_grid_size()
ncores, grid, cg1, cg2, _, _ = core_split.split_work_to_cores(g, g.x * g.y, 0)
rng = np.random.default_rng(0)


def pixels(n):
    """n pixels as uint32 [n, 10]: corner voxel, fx, fy, fz (Q24), real, imag, weight (int64 as lo, hi; up to 46 bits)."""
    p = np.zeros((n, 10), np.uint32)
    x, y, z = (rng.integers(0, C, n) for _ in range(3))
    p[:, 0] = (z * S + y) * S + x
    p[:, 1:4] = rng.integers(0, 1 << 24, (n, 3))
    p[::97, 1:4] = 0                                    # a zero fraction gives the weight 2^31
    v = rng.integers(-(1 << 45), 1 << 45, (n, 3)) >> rng.integers(0, 40, (n, 3))
    p[:, 4::2] = (v & 0xffffffff).astype(np.uint32)
    p[:, 5::2] = ((v >> 32) & 0xffffffff).astype(np.uint32)
    return p, v


def reference(p, v):
    """The cube of one core in Python integers -> uint32 [S^3 * 9]."""
    acc = [0] * (S * S * S * 3)
    one = 1 << 24
    for i in range(len(p)):
        fx, fy, fz = (int(t) for t in p[i, 1:4])
        val = [int(t) for t in v[i]]
        for dz in (0, 1):
            for dy in (0, 1):
                zy = ((fz if dz else one - fz) * (fy if dy else one - fy) + (1 << 16)) >> 17
                for dx in (0, 1):
                    gw = (zy * (fx if dx else one - fx) + (1 << 23)) >> 24
                    q = 3 * (int(p[i, 0]) + (dz * S + dy) * S + dx)
                    for k in range(3):
                        acc[q + k] += gw * val[k]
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


def run(nr, mode):
    def cb(i, page):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=page)
        return ttnn.CBDescriptor(total_size=page, core_ranges=grid, format_descriptors=[fmt])

    rt = ttnn.RuntimeArgs()
    core = 0
    for group in (cg1, cg2):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [core, core * NR_MAX, nr]
                    core += 1
    assert core == ncores
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    k = ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=grid, compile_time_args=acc(CUBE) + acc(PIX) + [S, PP, mode], runtime_args=rt,
                              common_runtime_args=[CUBE.buffer_address(), PIX.buffer_address()],
                              config=ttnn.ReaderConfigDescriptor())
    t0 = time.perf_counter()
    ttnn.generic_op([CUBE, PIX], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb(0, CW * 4), cb(1, PW * 4)]))
    ttnn.synchronize_device(dev)
    return time.perf_counter() - t0


# parity: NR_CHECK pages a core into zero cubes
run(NR_CHECK, 0)
got = np.ascontiguousarray(ttnn.to_torch(CUBE).numpy()).view(np.uint32).reshape(ncores, CW)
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
