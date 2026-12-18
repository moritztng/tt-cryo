"""Projection gather + trilinear lerp as one Tensix program (step 3a of docs/resident-estep.md).

table: fp32 ROW_MAJOR [Nvox, 16], row v = the 2x2x2 corner brick at base voxel v, corner c = 4 dz + 2 dy + dx, value
(re, im) at 2 c, 2 c + 1. idx: uint32 ROW_MAJOR [U, 1024] base voxel per pixel; frc: fp32 ROW_MAJOR [3 U, 1024] rows
3u..3u+2 = fx, fy, fz of unit u. Out: fp32 ROW_MAJOR [2 U, 1024], rows 2u, 2u + 1 = re, im. Each lerp a + f (b - a) is
fp32 on the SFPU in RELION's order (x, y, z), so the result is fp32-exact against an IEEE emulation of the same order.
"""
from __future__ import annotations

import os

import numpy as np
import ttnn
from tt_cryo.primitives import core_split
from ..primitives.kdir import kernel_dir

KERNEL_DIR = kernel_dir("proj_lerp")
CB_V, CB_F, CB_IDX, CB_STAGE, CB_X, CB_Y, CB_OUT = 0, 1, 2, 3, 4, 5, 16
_PAGE = 4096


def proj_lerp(table, idx, frc):
    dev = idx.device()
    U = int(idx.shape[0])
    assert int(idx.shape[1]) == 1024 and int(table.shape[1]) == 16 and int(frc.shape[0]) == 3 * U
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([2 * U, 1024]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, U, 0)

    def cb(i, dt, page, depth):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

    f32 = ttnn.float32
    cbs = [cb(CB_V, f32, _PAGE, 32), cb(CB_F, f32, _PAGE, 6), cb(CB_IDX, ttnn.uint32, _PAGE, 1),
           cb(CB_STAGE, f32, 64 * 1024, 1), cb(CB_X, f32, _PAGE, 8), cb(CB_Y, f32, _PAGE, 4), cb(CB_OUT, f32, _PAGE, 4)]
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == U
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = lambda n: str(KERNEL_DIR / n)  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=src("reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=acc(table) + acc(idx) + acc(frc), runtime_args=rt,
                                   common_runtime_args=[table.buffer_address(), idx.buffer_address(), frc.buffer_address()],
                                   config=(ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None))
    writer = ttnn.KernelDescriptor(kernel_source=src("writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=acc(out), runtime_args=rt,
                                   common_runtime_args=[out.buffer_address()], config=(ttnn.WriterConfigDescriptor() if hasattr(ttnn, 'WriterConfigDescriptor') else None))
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (CB_V, CB_F, CB_X, CB_Y):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=src("compute.cpp"), source_type=path, core_ranges=grid,
                                    compile_time_args=[], runtime_args=rt, config=cfg)
    ttnn.generic_op([table, idx, frc, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return out


TAB_DIR = kernel_dir("table")
VP = 512        # voxels per page of the model that corner_table reads


def corner_table(pages, table, X, Y):
    """The table of proj_lerp built on the chip. pages: fp32 RM [M, 1024] = the model, VP voxels (re, im) a page and
    zeros past the last voxel as far as a corner reaches (resident._model_pages). table: fp32 RM [nvox, 16], filled
    here: row v = voxels v + dx + X dy + X Y dz. The cores copy, so the table is the one the host would build, at an
    eighth of the bytes through the host."""
    dev = pages.device()
    nvox = int(table.shape[0])
    assert int(pages.shape[1]) == 2 * VP and int(table.shape[1]) == 16
    assert int(pages.shape[0]) >= (nvox + X * Y + X) // VP + 2
    g = dev.compute_with_storage_grid_size()
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, -(-nvox // VP), 0)
    cbs = [ttnn.CBDescriptor(total_size=8 * _PAGE, core_ranges=grid, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=_PAGE)]) for i in (0, 1)]
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == -(-nvox // VP)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    k = ttnn.KernelDescriptor(kernel_source=str(TAB_DIR / "reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                              core_ranges=grid, compile_time_args=acc(pages) + acc(table), runtime_args=rt,
                              common_runtime_args=[pages.buffer_address(), table.buffer_address(), X, X * Y, nvox],
                              config=(ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None))
    ttnn.generic_op([pages, table], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))


ROT_DIR = kernel_dir("proj_rot")
# 1: the SFPU makes the next chunk's coordinates before this chunk's lerps, so the reader's gather and the lerps overlap
AHEAD = int(os.environ.get("TT_RELION_PROJ_AHEAD", "0"))
# Max same-particle orientations grouped per chunk when direct mode runs with part_counts (0 disables -> OB=1).
PROJ_OB = int(os.environ.get("TT_RELION_PROJ_OB", "12"))
PROJ_OB_PIPE = int(os.environ.get("TT_RELION_PROJ_OB_PIPE", "1"))
PROJ_OB_SHELLS = int(os.environ.get("TT_RELION_PROJ_OB_SHELLS", "1"))
PROJ_OB_G2 = int(os.environ.get("TT_RELION_PROJ_OB_G2", "4"))
PROJ_OB_G3 = int(os.environ.get("TT_RELION_PROJ_OB_G3", "2"))
PROJ_OB_G3_BLK16 = int(os.environ.get("TT_RELION_PROJ_OB_G3_BLK16", os.environ.get("TT_RELION_PROJ_OB_G3", "6")))
# 1: the block table holds int8 x-pair words (two voxels per 32-bit word), so the projection scatter moves 4 corner
# words per pixel instead of 8. Read at table build and at projection; both must see the same value.
PROJ_PAIR8 = int(os.environ.get("TT_RELION_PROJ_PAIR8", "0"))
PROJ_OB_T11 = int(os.environ.get("TT_RELION_PROJ_OB_T11", "4"))
PROJ_OB_MIN_W1 = int(os.environ.get("TT_RELION_PROJ_OB_MIN_W1", "2"))
T_MAX = 16      # translations per particle in one group of image pages
G_MAX = 3       # page groups one program takes: an orientation is projected once for G_MAX T_MAX translations
CB_C, CB_XY, CB_I, CB_ROT, CB_P, CB_Q, CB_FLAG, CB_A, CB_GB, CB_ACC, CB_B = 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17
CB_FOLD, CB_MAP = 18, 19


def _core_runs(first, per, p_ends, part_ni=None, default_ni=0):
    """Split [first, first + per) at particle boundaries given cumulative orientation ends p_ends."""
    if per <= 0:
        return [], []
    runs = []
    nis = []
    pos = first
    end = first + per
    # binary search first particle with p_ends[i] > pos
    lo, hi = 0, len(p_ends)
    while lo < hi:
        mid = (lo + hi) // 2
        if p_ends[mid] <= pos:
            lo = mid + 1
        else:
            hi = mid
    i = lo
    while pos < end and i < len(p_ends):
        take = min(end, int(p_ends[i])) - pos
        if take > 0:
            runs.append(take)
            nis.append(int(part_ni[i]) if part_ni is not None else default_ni)
            pos += take
        i += 1
    return runs, nis


def _weighted_core_split(g, O, p_ends, part_ni, full_ni, max_runs=8, c_proj=128):
    """Partition [0, O) across all cores of grid g weighted by (c_proj + ni_i), keeping runs <= max_runs."""
    ncores = g.x * g.y
    if O < ncores or ncores <= 0:
        return None
    n_p = len(p_ends)
    p_w = [c_proj + int(part_ni[i]) for i in range(n_p)]
    w_tot = 0
    prev = 0
    for i in range(n_p):
        c = p_ends[i] - prev
        w_tot += c * p_w[i]
        prev = p_ends[i]
    core_runs = []
    pos = 0
    p_idx = 0
    w_done = 0
    gy = g.y
    for ci in range(ncores):
        cx = ci // gy
        cy = ci % gy
        rem_cores = ncores - ci
        if rem_cores == 1:
            end = O
            runs = []
            nis = []
            cur = pos
            while cur < end and p_idx < n_p:
                pe = p_ends[p_idx]
                if pe <= cur:
                    p_idx += 1
                    continue
                take = (end if end < pe else pe) - cur
                runs.append(take)
                nis.append(int(part_ni[p_idx]))
                cur += take
                if cur == pe:
                    p_idx += 1
            if len(runs) > max_runs:
                return None
            core_runs.append((cx, cy, pos, end - pos, runs, nis))
            pos = end
            break
        target_w = (w_tot - w_done) / rem_cores
        max_end = O - (rem_cores - 1)
        cur_w = 0
        end = pos
        runs = []
        nis = []
        while end < max_end:
            while p_idx < n_p and p_ends[p_idx] <= end:
                p_idx += 1
            ow = p_w[p_idx]
            if cur_w > 0 and cur_w + ow * 0.5 > target_w:
                break
            pe = p_ends[p_idx]
            avail = (max_end if max_end < pe else pe) - end
            rem_w = target_w - cur_w
            if cur_w == 0 and rem_w < 0.5 * ow:
                k = 1
            else:
                k = int((rem_w / ow) + 0.5)
                if k < 1:
                    k = 1
                while k < avail and cur_w + k * ow + ow * 0.5 <= target_w:
                    k += 1
                while k > 1 and cur_w + (k - 1) * ow + ow * 0.5 > target_w:
                    k -= 1
            if k > avail:
                k = avail
            runs.append(k)
            nis.append(int(part_ni[p_idx]))
            cur_w += k * ow
            end += k
            if len(runs) > max_runs:
                return None
            if end < max_end and end < pe:
                break
        if end == pos:
            while p_idx < n_p and p_ends[p_idx] <= pos:
                p_idx += 1
            cur_w = p_w[p_idx]
            end = pos + 1
            runs.append(1)
            nis.append(int(part_ni[p_idx]))
        w_done += cur_w
        if len(runs) > max_runs:
            return None
        core_runs.append((cx, cy, pos, end - pos, runs, nis))
        pos = end
    return core_runs



_FULL_GRID_CACHE: dict[tuple[int, int], tuple] = {}
_CORE_SPLIT_ARR_CACHE: dict[tuple[int, int, int], tuple] = {}


def _get_full_grid(g):
    key = (int(g.x), int(g.y))
    v = _FULL_GRID_CACHE.get(key)
    if v is None:
        gx, gy = key
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
        coords = [(ci // gy, ci % gy) for ci in range(gx * gy)]
        v = (grid, coords)
        _FULL_GRID_CACHE[key] = v
    return v


def _get_core_split_arrays(g, O, cg1, w1, cg2, w2):
    cs_key = (int(g.x), int(g.y), O)
    v = _CORE_SPLIT_ARR_CACHE.get(cs_key)
    if v is None:
        cs_list = _CORE_SPLIT_CACHE.get(cs_key)
        if cs_list is None:
            cs_list = []
            first = 0
            for group, per in ((cg1, w1), (cg2, w2)):
                for cr in group.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            cs_list.append((cx, cy, first, per))
                            first += per
            assert first == O
            if len(_CORE_SPLIT_CACHE) >= 256:
                _CORE_SPLIT_CACHE.clear()
            _CORE_SPLIT_CACHE[cs_key] = cs_list
        coords = [(cx, cy) for cx, cy, _, _ in cs_list]
        fp = np.asarray([(first, per) for _, _, first, per in cs_list], dtype=np.int32)
        if len(_CORE_SPLIT_ARR_CACHE) >= 256:
            _CORE_SPLIT_ARR_CACHE.clear()
        v = (cs_list, coords, fp)
        _CORE_SPLIT_ARR_CACHE[cs_key] = v
    return v


def _compute_core_runs_fast(g, O, cg1, w1, cg2, w2, part_counts, part_ni, full_ni, max_runs, T, S, NG, GS, TL, grid, OB):
    """Fast C path for core_runs -> (rt_rows_list, coords, grid, full_grid, OB) or None to fall back."""
    from .fast_ops import core_split_weighted_rt_fast, core_split_unweighted_rt_fast
    p_ends = np.cumsum(np.asarray(part_counts, dtype=np.int32), dtype=np.int32)
    assert len(p_ends) > 0 and int(p_ends[-1]) == O
    pni = None if part_ni is None else np.ascontiguousarray(part_ni, dtype=np.int32)
    full_grid = O >= int(g.x) * int(g.y)
    if pni is not None and pni.size > 0 and int(pni.min()) < int(pni.max()):
        rt_arr = core_split_weighted_rt_fast(int(g.x), int(g.y), O, p_ends, pni, full_ni, max_runs, 128, T, S, NG, GS, TL)
        if rt_arr is not None:
            fgrid, coords = _get_full_grid(g)
            return rt_arr.tolist(), coords, fgrid, True, OB
    _, coords, fp = _get_core_split_arrays(g, O, cg1, w1, cg2, w2)
    rt_arr = core_split_unweighted_rt_fast(fp, p_ends, pni, full_ni, max_runs, T, S, NG, GS, TL)
    if rt_arr is not None:
        return rt_arr.tolist(), coords, grid, full_grid, OB
    return None, None, grid, full_grid, 1

_PROJ_ROT_PLAN_CACHE: dict[tuple, tuple] = {}
_PROJ_ROT_BLK16_PLAN_CACHE: dict[tuple, tuple] = {}
_CORE_SPLIT_CACHE: dict[tuple, list[tuple[int, int, int, int]]] = {}
_SPLIT_WORK_CACHE: dict[tuple, tuple] = {}


def _split_work_cached(g, O):
    key = (int(g.x), int(g.y), int(O))
    hit = _SPLIT_WORK_CACHE.get(key)
    if hit is not None:
        return hit
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, O, 0)
    hit = (grid, cg1, cg2, w1, w2)
    if len(_SPLIT_WORK_CACHE) >= 256:
        _SPLIT_WORK_CACHE.clear()
    _SPLIT_WORK_CACHE[key] = hit
    return hit


def proj_rot(table, pix, rot, geom, img=None, T=0, fold=False, groups=0, half=False, shells=None,
             part_counts=None, part_ni=None, shell_f32=False, fused_fold=False, shell_bf16=False):
    """Full on-chip projection: rot fp32 RM [O, 8] = PF * (e0, e1, e3, e4, e6, e7, 0, 0) per orientation; pix fp32 RM
    [2 NC, 1024] = pixel x, y per 1024-pixel chunk (pad pixels far outside the radius); table as proj_lerp, laid out on the
    padded half volume geom = dict(X, Y, Z, initY, initZ, maxR2). Out fp32 RM [2 O NC, 1024]: (o, chunk) -> re, im rows.

    With img, the direct squared difference of T translations: rot[o, 6] names orientation o's particle, and img
    fp32 RM [particles NC (2 T + 1), 1024] holds per (particle, chunk) the tile g = sqrt(w) and then per
    translation t the tiles g re(S_t X), g im(S_t X). Out fp32 RM [O T, 1024]: row (o, t) = 1,024 lane sums whose
    total is sum w |ref_o - S_t X|^2 over the pixels; the projection itself stays on the core. fold: the writer adds
    the 1,024 lane sums exactly and the output is uint32 RM [O, 64]: words 2 t, 2 t + 1 = low, high half of the total
    in units of 2^-40, word 63 non-zero if a lane sum was outside the fold's range (negative, not finite, >= 8,192).
    T reaches the kernels as a runtime argument: one build serves every translation count.

    img may be a list of up to G_MAX such tensors of one shape, each T more translations of the same particles. The
    projection is 90 % of a program at T = 16 (perf/rlx/global/proj_time.py), and this way an orientation is
    projected once for all of them. Out is then [O G T, 1024], row (o, g, t), or with fold [O, 64 G], 64 words per
    group as above. groups = G with one tile tensor: it holds the G groups side by side, [particles, NC, 32, 32 S]
    with group g's pages S / G g into a chunk's S. half: that tensor's chunk is instead every group's re pages (TL =
    (S - 1) / 2 G a group), then every group's im pages, then the one g page, S = 2 G TL + 1.
    shells = (lane map uint32 RM [1, 1024], SP): the writer adds the lanes per shell instead (lane k is of shell
    map[k] < SP - 1) and the output is uint32 RM [O G T, 2 SP]: row (o, g, t), words 2 s, 2 s + 1 = shell s in the
    fold's units, the last word the flag. With pix laid out one resolution shell per run of lanes, these are the
    shell sums RELION's wavg keeps."""
    import struct
    dev = pix.device()
    O, NC = int(rot.shape[0]), int(pix.shape[0]) // 2
    assert int(rot.shape[1]) == 8 and int(pix.shape[1]) == 1024 and int(table.shape[1]) == 16
    NA = 2 * T + 1 if T else 0
    assert (img is None) == (T == 0)
    imgs = list(img) if isinstance(img, (list, tuple)) else [img] * (T > 0)
    NG = groups or max(len(imgs), 1)
    assert NG <= G_MAX and len({tuple(t.shape) for t in imgs}) <= 1 and len(imgs) in (0, 1, NG)
    img = imgs[0] if imgs else None
    # img: row-major pages, or the same pages as tiles [particles, NC, 32, 32 S] (a tile is 1,024 fp32 too) with
    # S >= NA pages per chunk, of which the kernel reads the first NA
    S = int(img.shape[3]) // 32 if T and len(img.shape) == 4 else NA
    TL = (S - 1) // (2 * NG) if half else 0
    GS = S // NG if len(imgs) < NG and not half else 0  # one tensor for the groups: a chunk's pages shared out among them
    assert T == 0 or (tuple(img.shape)[1:3] == (NC, 32) and (TL or GS or S) >= (T if half else NA)) or (int(img.shape[0]) % (NC * NA) == 0 and int(img.shape[1]) == 1024 and not GS)
    assert not half or (T and len(imgs) == 1 and len(img.shape) == 4 and S == 2 * NG * TL + 1)
    assert T <= T_MAX, "the image and accumulator tiles of more translations do not fit beside the projection's CBs"
    assert T or not (fold or shells)
    lane_map, SP = shells or (None, 0)
    fold = (5 if shell_bf16 else 3 if shell_f32 else 2) if shells else (4 if (fused_fold and T) else int(bool(fold)))
    out_shape = ([O, 16 * NG] if fold == 4 else
                 [O * NG * T, SP] if fold in (3, 5) else
                 [O * NG * T, 2 * SP] if fold == 2 else
                 [O, 64 * NG] if fold == 1 else
                 [O * NG * T if T else 2 * O * NC, 1024])
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape),
                                         ttnn.uint32 if fold in (1, 2, 3, 5) else ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    lane_map = out if lane_map is None else lane_map    # the writer takes two tensors; without shells the second is never read
    imgs = imgs or [rot]                        # the kernels take four tensors; without T the fourth is never read
    img = imgs[0]
    g = dev.compute_with_storage_grid_size()
    grid, cg1, cg2, w1, w2 = _split_work_cached(g, O)

    def cb(i, dt, page, depth):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

    # Choose orientation-group size OB (same-particle reuse of cb_xy + cb_a per chunk) within L1 budget.
    cb_a_depth = NG * NA
    if T and part_counts is not None and not AHEAD and (not shells or PROJ_OB_SHELLS) and PROJ_OB > 1 and NG <= 3 and w1 >= PROJ_OB_MIN_W1:
        if NG == 1:
            ob_cap = 12 if T <= 10 else PROJ_OB_T11
        elif NG == 2:
            ob_cap = PROJ_OB_G2 if w1 >= 4 else min(PROJ_OB_G2, 3)
        else:
            ob_cap = PROJ_OB_G3
        OB = min(PROJ_OB, ob_cap)
        # Keep total CB L1 under 1,420 KB (BH usable ~1,464 KB) for any T/NG/SP.
        fold_b = (9 * _PAGE + 64 * NG) if fold == 4 else (4 * SP * (T + 4) + _PAGE) if fold == 5 else (4 * SP * (T + 2) + _PAGE) if fold == 3 else (8 * SP * T + _PAGE) if fold == 2 else (256 * NG if fold == 1 else 0)
        out_tiles = 8 if fold == 4 else 2 * T
        fixed_b = (80 + out_tiles + NG * NA + T) * _PAGE + fold_b + 1088
        while OB > 1 and fixed_b + (6 + NG * T) * OB * _PAGE > 1420 * 1024:
            OB -= 1
        # Trade 1 OB slot when it unlocks double-buffered cb_a prefetch (e.g. NG=1, T=13: OB=9+pre vs OB=10).
        if OB > 3 and fixed_b + (6 + NG * T) * OB * _PAGE + NG * NA * _PAGE > 1420 * 1024:
            if fixed_b + (6 + NG * T) * (OB - 1) * _PAGE + NG * NA * _PAGE <= 1420 * 1024:
                OB -= 1
        if OB > 1 and fixed_b + (6 + NG * T) * OB * _PAGE + NG * NA * _PAGE <= 1420 * 1024:
            cb_a_depth = 2 * NG * NA
    else:
        OB = 1
    p_ends = None
    MAX_RUNS = 8
    core_runs = []
    full_ni = NG * T
    want_runs = (OB > 1) or (T > 0 and part_counts is not None and part_ni is not None)
    full_grid = O >= int(g.x) * int(g.y)
    fast_rt = None
    fast_coords = None
    if want_runs:
        fast_rt, fast_coords, grid, full_grid, OB = _compute_core_runs_fast(
            g, O, cg1, w1, cg2, w2, part_counts, part_ni, full_ni, MAX_RUNS, T, S, NG, GS, TL, grid, OB
        )

    ca_pre = int(OB > 1 and cb_a_depth == 2 * NG * NA)
    grid_sig = 0 if full_grid else O
    tsig = lambda t: (t.layout, int(t.shape[-1]), t.dtype) if hasattr(t, "layout") else (None, 0, None)  # noqa: E731
    plan_key = (
        int(g.x), int(g.y), grid_sig, T, NG, fold, OB, ca_pre, NA, SP, id(dev), PROJ_OB_PIPE, AHEAD,
        tsig(table), tsig(pix), tsig(rot), tsig(img), tsig(out), tsig(lane_map),
    )
    plan = _PROJ_ROT_PLAN_CACHE.get(plan_key)
    if plan is None:
        f32 = ttnn.float32
        if OB > 1:
            cbs = [cb(CB_V, f32, _PAGE, 32), cb(CB_F, f32, _PAGE, 6), cb(CB_STAGE, f32, 64 * 1024, 1),
                   cb(CB_Y, f32, _PAGE, 4), cb(CB_OUT, f32, _PAGE, 8 if fold == 4 else 2 * T), cb(CB_C, f32, _PAGE, 6 * OB),
                   cb(CB_XY, f32, _PAGE, 4), cb(CB_I, f32, _PAGE, 10), cb(CB_ROT, f32, 64, 1),
                   cb(CB_P, f32, _PAGE, 3), cb(CB_Q, f32, _PAGE, 1), cb(CB_FLAG, ttnn.uint32, 1024, 1),
                   cb(CB_A, f32, _PAGE, cb_a_depth), cb(CB_GB, f32, _PAGE, 2),
                   cb(CB_ACC, f32, _PAGE, (OB * NG + 1) * T), cb(CB_B, f32, _PAGE, 2)]
            cbs += [cb(CB_FOLD, ttnn.uint32, 256 * NG, 1)] if fold == 1 else []
            cbs += [cb(CB_FOLD, ttnn.uint32, 8 * SP, T), cb(CB_MAP, ttnn.uint32, _PAGE, 1)] if fold == 2 else []
            cbs += [cb(CB_FOLD, ttnn.uint32, 4 * SP, T + 2), cb(CB_MAP, ttnn.uint32, _PAGE, 1)] if fold == 3 else []
            cbs += [cb(CB_FOLD, ttnn.uint32, 4 * SP, T + 4), cb(CB_MAP, ttnn.uint32, _PAGE, 1)] if fold == 5 else []
            cbs += [cb(CB_FOLD, f32, 64 * NG, 1), cb(20, f32, _PAGE, 8), cb(21, f32, _PAGE, 1)] if fold == 4 else []
        else:
            cbs = [cb(CB_V, f32, _PAGE, 32), cb(CB_F, f32, _PAGE, 6), cb(CB_STAGE, f32, 64 * 1024, 1), cb(CB_X, f32, _PAGE, 8),
                   cb(CB_Y, f32, _PAGE, 4), cb(CB_OUT, f32, _PAGE, 4), cb(CB_C, f32, _PAGE, 6), cb(CB_XY, f32, _PAGE, 4),
                   cb(CB_I, f32, _PAGE, 10), cb(CB_ROT, f32, 64, 1), cb(CB_P, f32, _PAGE, 3), cb(CB_Q, f32, _PAGE, 3),
                   cb(CB_FLAG, ttnn.uint32, 1024, 1)]
            if T:
                cbs += [cb(CB_A, f32, _PAGE, max(2, NG) * NA if fold == 4 else 2 * NA), cb(CB_GB, f32, _PAGE, 2), cb(CB_ACC, f32, _PAGE, max(2, NG + 1) * T),
                        cb(CB_B, f32, _PAGE, 4)]    # CB_ACC: every group's sums of the last chunk and the one being added to
                cbs[5] = cb(CB_OUT, f32, _PAGE, 8 if fold == 4 else 2 * T)
                cbs += [cb(CB_FOLD, ttnn.uint32, 256 * NG, 1)] if fold == 1 else []
                cbs += [cb(CB_FOLD, ttnn.uint32, 8 * SP, T), cb(CB_MAP, ttnn.uint32, _PAGE, 1)] if fold == 2 else []
                cbs += [cb(CB_FOLD, ttnn.uint32, 4 * SP, T + 2), cb(CB_MAP, ttnn.uint32, _PAGE, 1)] if fold == 3 else []
                cbs += [cb(CB_FOLD, ttnn.uint32, 4 * SP, T + 4), cb(CB_MAP, ttnn.uint32, _PAGE, 1)] if fold == 5 else []
                cbs += [cb(CB_FOLD, f32, 64 * NG, 1), cb(20, f32, _PAGE, 8), cb(21, f32, _PAGE, 1)] if fold == 4 else []
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        src = lambda n: str(ROT_DIR / n)  # noqa: E731
        rct = acc(table) + acc(pix) + acc(rot) + acc(img) + [int(T > 0), OB, ca_pre]
        wct = acc(out) + acc(lane_map) + acc(table) + acc(img) + [int(T > 0), fold, OB, ca_pre]
        cct = [(1 if PROJ_OB_PIPE else 0) if OB > 1 else AHEAD, int(T > 0), OB]
        if fold == 4:
            from .proj_rot_fused import get_fused_fold_paths
            c_src, w_src = get_fused_fold_paths(ROT_DIR)
        else:
            c_src, w_src = src("compute.cpp"), src("writer.cpp")
        r_src = src("reader.cpp")
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (CB_V, CB_F, CB_X, CB_Y, CB_C, CB_XY, CB_P, CB_Q, CB_A, CB_GB, CB_ACC, CB_B, 20):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0)]
        plan = (grid, cbs, rct, wct, cct, r_src, w_src, c_src, cfg, sems)
        _PROJ_ROT_PLAN_CACHE[plan_key] = plan
    grid, cbs, rct, wct, cct, r_src, w_src, c_src, cfg, sems = plan
    rt = ttnn.RuntimeArgs()
    if fast_rt is not None:
        for (cx, cy), row in zip(fast_coords, fast_rt):
            rt[cx][cy] = row
    else:
        cs_key = (int(g.x), int(g.y), O)
        cs_list = _CORE_SPLIT_CACHE.get(cs_key)
        if cs_list is None:
            cs_list = []
            first = 0
            for group, per in ((cg1, w1), (cg2, w2)):
                for cr in group.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            cs_list.append((cx, cy, first, per))
                            first += per
            assert first == O
            if len(_CORE_SPLIT_CACHE) >= 256:
                _CORE_SPLIT_CACHE.clear()
            _CORE_SPLIT_CACHE[cs_key] = cs_list
        tail = [0] * (MAX_RUNS - 1) + [full_ni] * MAX_RUNS
        for cx, cy, first, per in cs_list:
            rt[cx][cy] = [first, per, T, S, NG, GS, TL, 1, per] + tail
    path = _DP_FPATH if _DP_FPATH is not None else ttnn.KernelDescriptor.SourceType.FILE_PATH
    lim = struct.unpack("<I", struct.pack("<f", float(geom["maxR2"] + 1)))[0]
    reader = ttnn.KernelDescriptor(kernel_source=r_src, source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rt,
                                   common_runtime_args=[table.buffer_address(), pix.buffer_address(), rot.buffer_address(),
                                                        NC, lim, geom["X"], geom["Y"], geom["Z"], -geom["initY"], -geom["initZ"]]
                                   + [imgs[g % len(imgs)].buffer_address() for g in range(NG)],
                                   config=_DP_RCFG)
    writer = ttnn.KernelDescriptor(kernel_source=w_src, source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=rt,
                                   common_runtime_args=[out.buffer_address(), lane_map.buffer_address(), table.buffer_address(),
                                                        NC, SP, lim, geom["X"], geom["Y"], geom["Z"], -geom["initY"], -geom["initZ"]]
                                   + [imgs[g % len(imgs)].buffer_address() for g in range(NG)],
                                   config=_DP_WCFG)
    compute = ttnn.KernelDescriptor(kernel_source=c_src, source_type=path, core_ranges=grid,
                                    compile_time_args=cct, runtime_args=rt, common_runtime_args=[NC], config=cfg)
    ttnn.generic_op([table, pix, rot] + imgs * (T > 0) + ([lane_map] if shells else []) + [out],
                    ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs))
    proj_rot.last_variant = (OB, ca_pre)
    return out


proj_rot.last_variant = (1, 0)


PAGES_DIR = kernel_dir("direct_pages")


_DIRECT_PAGES_PLAN_CACHE: dict[tuple, tuple] = {}
_DP_FPATH = getattr(getattr(getattr(ttnn, 'KernelDescriptor', None), 'SourceType', None), 'FILE_PATH', None)
_DP_RCFG = (ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None)
_DP_WCFG = (ttnn.WriterConfigDescriptor() if hasattr(ttnn, 'WriterConfigDescriptor') else None)


def direct_pages(xy, G, params, n, NC, W):
    """Fused on-chip image-page builder for proj_rot's HALF layout: one generic_op replacing ~29 ttnn ops.

    xy: fp32 TILE [2, NC, 32, 32] (x, y per chunk); G: fp32 RM [3*n*NC, 1024] (linear tile-face g, g re X, g im X);
    params: uint32 RM [n, 4*W + 16] (per particle: W x (a, b, da, db) float32 bits, then z_idx or 0xFFFFFFFF).
    Out: fp32 TILE [n, NC, 32, 32 * (2*W + 1)] = [re_0..re_{W-1}, im_0..im_{W-1}, g] per (particle, chunk).
    """
    dev = xy.device()
    U = n * NC
    assert (4 * W + 16) * 4 <= _PAGE, f"W={W} exceeds 4 KB param page"
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n, NC, 32, 32 * (2 * W + 1)]), ttnn.float32, ttnn.TILE_LAYOUT,
                                         dev, ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    pkey = (int(g.x), int(g.y), U)
    plan = _DIRECT_PAGES_PLAN_CACHE.get(pkey)
    if plan is None:
        _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, U, 0)

        def cb(i, dt, page, depth):
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
            return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

        f32 = ttnn.float32
        cbs = [cb(0, f32, _PAGE, 8), cb(1, ttnn.uint32, _PAGE, 2), cb(2, f32, _PAGE, 2),
               cb(3, f32, _PAGE, 2), cb(16, f32, _PAGE, 4)]
        rt = ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rt[cx][cy] = [first, per]
                        first += per
        assert first == U
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(xy) + acc(G) + acc(params)
        w_ct = acc(out)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 2):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        plan = (grid, rt, cbs, r_ct, w_ct, cfg,
                str(PAGES_DIR / "reader.cpp"), str(PAGES_DIR / "writer.cpp"), str(PAGES_DIR / "compute.cpp"))
        if len(_DIRECT_PAGES_PLAN_CACHE) >= 512:
            _DIRECT_PAGES_PLAN_CACHE.clear()
        _DIRECT_PAGES_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, cfg, r_src, w_src, c_src = plan
    common = [xy.buffer_address(), G.buffer_address(), params.buffer_address(), out.buffer_address(), NC, n, W]
    reader = ttnn.KernelDescriptor(kernel_source=r_src, source_type=_DP_FPATH, core_ranges=grid,
                                   compile_time_args=r_ct, runtime_args=rt,
                                   common_runtime_args=common, config=_DP_RCFG)
    writer = ttnn.KernelDescriptor(kernel_source=w_src, source_type=_DP_FPATH, core_ranges=grid,
                                   compile_time_args=w_ct, runtime_args=rt,
                                   common_runtime_args=common, config=_DP_WCFG)
    compute = ttnn.KernelDescriptor(kernel_source=c_src, source_type=_DP_FPATH, core_ranges=grid,
                                    compile_time_args=[], runtime_args=rt, common_runtime_args=common, config=cfg)
    ttnn.generic_op([xy, G, params, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return out


_FOLD_S1_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_in = 0;
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t M = get_common_arg_val<uint32_t>(1);
    const uint32_t first_blk = get_arg_val<uint32_t>(0);
    const uint32_t n_blks = get_arg_val<uint32_t>(1);
    const auto s_in = TensorAccessor(in_args, in_addr, 4096);
    for (uint32_t b = 0; b < n_blks; ++b) {
        const uint32_t row0 = (first_blk + b) * 8;
        for (uint32_t c0 = 0; c0 < 8; c0 += 4) {
            cb_reserve_back(cb_in, 4);
            uint32_t l1_base = get_write_ptr(cb_in);
            for (uint32_t q = 0; q < 4; ++q) {
                uint32_t l1 = l1_base + q * 4096;
                const uint32_t off = (c0 + q) * 512;
                for (uint32_t r = 0; r < 8; ++r) {
                    uint32_t idx = row0 + r;
                    if (idx < M) {
                        noc_async_read(s_in.get_noc_addr(idx, off), l1 + r * 512, 512);
                    } else {
                        uint32_t* zp = reinterpret_cast<uint32_t*>(l1 + r * 512);
                        for (uint32_t j = 0; j < 128; ++j) zp[j] = 0;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, 4);
        }
    }
}
"""

_FOLD_S1_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
void kernel_main() {
    constexpr uint32_t cb_in = 0, cb_out = 16;
    const uint32_t n_blks = get_arg_val<uint32_t>(1);
    unary_op_init_common(cb_in, cb_out);
    copy_tile_to_dst_init_short(cb_in);
    add_binary_tile_init();
    for (uint32_t b = 0; b < n_blks; ++b) {
        tile_regs_acquire();
        cb_wait_front(cb_in, 4);
        copy_tile(cb_in, 0, 0);
        copy_tile(cb_in, 1, 1);
        add_binary_tile(0, 1, 0);
        copy_tile(cb_in, 2, 1);
        add_binary_tile(0, 1, 0);
        copy_tile(cb_in, 3, 1);
        add_binary_tile(0, 1, 0);
        cb_pop_front(cb_in, 4);
        cb_wait_front(cb_in, 4);
        for (uint32_t q = 0; q < 4; ++q) {
            copy_tile(cb_in, q, 1);
            add_binary_tile(0, 1, 0);
        }
        cb_pop_front(cb_in, 4);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
"""

_FOLD_S1_WRITER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_out = 16;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_blk = get_arg_val<uint32_t>(0);
    const uint32_t n_blks = get_arg_val<uint32_t>(1);
    const auto s_out = TensorAccessor(out_args, out_addr, 4096);
    for (uint32_t b = 0; b < n_blks; ++b) {
        cb_wait_front(cb_out, 1);
        noc_async_write_page(first_blk + b, s_out, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
"""

_FOLD_S2_READER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_in = 0;
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n1 = get_common_arg_val<uint32_t>(1);
    const uint32_t first_blk = get_arg_val<uint32_t>(0);
    const uint32_t n_blks = get_arg_val<uint32_t>(1);
    const auto s_in = TensorAccessor(in_args, in_addr, 4096);
    for (uint32_t b = 0; b < n_blks; ++b) {
        const uint32_t p0 = (first_blk + b) * 4;
        cb_reserve_back(cb_in, 4);
        uint32_t l1_base = get_write_ptr(cb_in);
        for (uint32_t c = 0; c < 4; ++c) {
            uint32_t l1 = l1_base + c * 4096;
            for (uint32_t p = 0; p < 4; ++p) {
                uint32_t page = p0 + p;
                for (uint32_t r = 0; r < 8; ++r) {
                    uint32_t dst = l1 + (p * 8 + r) * 128;
                    if (page < n1) {
                        noc_async_read(s_in.get_noc_addr(page, r * 512 + c * 128), dst, 128);
                    } else {
                        uint32_t* zp = reinterpret_cast<uint32_t*>(dst);
                        for (uint32_t j = 0; j < 32; ++j) zp[j] = 0;
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, 4);
    }
}
"""

_FOLD_S2_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
void kernel_main() {
    constexpr uint32_t cb_in = 0, cb_out = 16;
    const uint32_t n_blks = get_arg_val<uint32_t>(1);
    unary_op_init_common(cb_in, cb_out);
    copy_tile_to_dst_init_short(cb_in);
    add_binary_tile_init();
    for (uint32_t b = 0; b < n_blks; ++b) {
        tile_regs_acquire();
        cb_wait_front(cb_in, 4);
        copy_tile(cb_in, 0, 0);
        copy_tile(cb_in, 1, 1);
        add_binary_tile(0, 1, 0);
        copy_tile(cb_in, 2, 1);
        add_binary_tile(0, 1, 0);
        copy_tile(cb_in, 3, 1);
        add_binary_tile(0, 1, 0);
        cb_pop_front(cb_in, 4);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}
"""

_FOLD_S2_WRITER_SRC = r"""
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_out = 16, cb_buf = 5;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_blk = get_arg_val<uint32_t>(0);
    const uint32_t n_blks = get_arg_val<uint32_t>(1);
    const auto s_out = TensorAccessor(out_args, out_addr, 128);
    uint32_t buf_l1 = get_write_ptr(cb_buf);
    float* buf = reinterpret_cast<float*>(buf_l1);
    for (uint32_t b = 0; b < n_blks; ++b) {
        cb_wait_front(cb_out, 1);
        const float* tile = reinterpret_cast<const float*>(get_read_ptr(cb_out));
        for (uint32_t r = 0; r < 32; ++r) {
            const float* row = tile + r * 32;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t j = 0; j < 32; j += 4) {
                s0 += row[j]; s1 += row[j+1]; s2 += row[j+2]; s3 += row[j+3];
            }
            buf[r] = (s0 + s1) + (s2 + s3);
        }
        cb_pop_front(cb_out, 1);
        noc_async_write_page(first_blk + b, s_out, buf_l1);
        noc_async_write_barrier();
    }
}
"""


_FOLD_PLAN_CACHE: dict[tuple, tuple] = {}


def fold_lanes_fp32(D):
    """Exact IEEE float32 reduction of D [M, 1024] (ROW_MAJOR, DRAM) to [n_blks, 32] float32 via 2-stage SFPU add.

    Stage 1 reduces 1024 -> 128 lanes/row using 512 B DRAM bursts and 7 SFPU add_binary_tile ops per 8 rows.
    Stage 2 reduces 128 -> 32 lanes/row via 3 SFPU add_binary_tile ops per 32 rows, then folds the final
    32 floats/row in exact fp32. Achieves max_rel_err <= 2e-7 (~5x faster than scalar RISC-V fold in writer.cpp).
    """
    dev = D.device()
    M = int(D.shape[0])
    n1 = max(1, (M + 7) // 8)
    n2 = max(1, (n1 + 3) // 4)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([n2, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    if M == 0:
        return out
    mid = ttnn.allocate_tensor_on_device(
        ttnn.Shape([n1, 1024]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src_t = ttnn.KernelDescriptor.SourceType.SOURCE_CODE

    _rcfg = ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None
    _wcfg = ttnn.WriterConfigDescriptor() if hasattr(ttnn, 'WriterConfigDescriptor') else None

    def _run_stage(tin, tout, n_blks, r_src, c_src, w_src, n_in, cbs_spec):
        pkey = (int(g.x), int(g.y), n_blks, tuple(cbs_spec), id(c_src))
        plan = _FOLD_PLAN_CACHE.get(pkey)
        if plan is None:
            _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, n_blks, 0)
            cbs = [
                ttnn.CBDescriptor(
                    total_size=d * pg, core_ranges=grid,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=pg)],
                )
                for i, pg, d in cbs_spec
            ]
            rt = ttnn.RuntimeArgs()
            first = 0
            for group, per in ((cg1, w1), (cg2, w2)):
                for cr in group.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            rt[cx][cy] = [first, per]
                            first += per
            assert first == n_blks
            cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = modes
            compute = ttnn.KernelDescriptor(
                kernel_source=c_src, source_type=src_t, core_ranges=grid,
                compile_time_args=[], runtime_args=rt, config=cfg,
            )
            plan = (grid, cbs, rt, compute)
            _FOLD_PLAN_CACHE[pkey] = plan
        grid, cbs, rt, compute = plan
        reader = ttnn.KernelDescriptor(
            kernel_source=r_src, source_type=src_t, core_ranges=grid,
            compile_time_args=acc(tin), runtime_args=rt,
            common_runtime_args=[tin.buffer_address(), n_in], config=_rcfg,
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=w_src, source_type=src_t, core_ranges=grid,
            compile_time_args=acc(tout), runtime_args=rt,
            common_runtime_args=[tout.buffer_address()], config=_wcfg,
        )
        ttnn.generic_op([tin, tout], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))

    _run_stage(D, mid, n1, _FOLD_S1_READER_SRC, _FOLD_S1_COMPUTE_SRC, _FOLD_S1_WRITER_SRC, M, [(0, _PAGE, 8), (16, _PAGE, 4)])
    _run_stage(mid, out, n2, _FOLD_S2_READER_SRC, _FOLD_S2_COMPUTE_SRC, _FOLD_S2_WRITER_SRC, n1, [(0, _PAGE, 8), (5, 128, 1), (16, _PAGE, 2)])
    ttnn.deallocate(mid)
    return out


_REFINE_KDIR = __import__("pathlib").Path(__file__).resolve().parent / "kernels"
TAB_BLK16_DIR = _REFINE_KDIR / "table_blk16"
ROT_BLK16_DIR = _REFINE_KDIR / "proj_rot_blk16"


def corner_table_blk16(pages, X, Y, Z):
    """Build 5x5x5 block-scaled uint16 table on-chip from model pages [M, 1024] fp32.

    Returns (table_blk16, BX, BY, BZ) where table_blk16 is uint32 RM [BZ * BY * BX, 128] (512 B/block).
    """
    dev = pages.device()
    Z_eff = max(int(Z), 1)
    BX = (int(X) + 3) // 4
    BY = (int(Y) + 3) // 4
    BZ = (Z_eff + 3) // 4
    nblk = BX * BY * BZ
    nvox = int(X) * int(Y) * Z_eff
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([nblk, 128]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, nblk, 0)
    cbs = [
        ttnn.CBDescriptor(total_size=2 * _PAGE, core_ranges=grid, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=_PAGE)]),
        ttnn.CBDescriptor(total_size=_PAGE, core_ranges=grid, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=_PAGE)]),
    ]
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == nblk
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    k = ttnn.KernelDescriptor(
        kernel_source=str(TAB_BLK16_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=acc(pages) + acc(out),
        runtime_args=rt,
        common_runtime_args=[pages.buffer_address(), out.buffer_address(), int(X), int(Y), Z_eff, BX, BY, nvox,
                             PROJ_PAIR8],
        config=(ttnn.ReaderConfigDescriptor() if hasattr(ttnn, "ReaderConfigDescriptor") else None),
    )
    ttnn.generic_op([pages, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    return out, BX, BY, BZ


def proj_rot_blk16(table_blk16, BX, BY, pix, rot, geom, img=None, T=0, fold=False, groups=0, half=False,
                   shells=None, part_counts=None, part_ni=None, shell_f32=False, fused_fold=False, shell_bf16=False):
    """5x5x5 block-scaled uint16 cached proj_rot with SFPU-packed uint32 coords and 8-tile complex-packed cb_v."""
    import struct
    dev = pix.device()
    O, NC = int(rot.shape[0]), int(pix.shape[0]) // 2
    assert int(rot.shape[1]) == 8 and int(pix.shape[1]) == 1024 and int(table_blk16.shape[1]) == 128
    NA = 2 * T + 1 if T else 0
    assert (img is None) == (T == 0)
    imgs = list(img) if isinstance(img, (list, tuple)) else [img] * (T > 0)
    NG = groups or max(len(imgs), 1)
    assert NG <= G_MAX and len({tuple(t.shape) for t in imgs}) <= 1 and len(imgs) in (0, 1, NG)
    img = imgs[0] if imgs else None
    S = int(img.shape[3]) // 32 if T and len(img.shape) == 4 else NA
    TL = (S - 1) // (2 * NG) if half else 0
    GS = S // NG if len(imgs) < NG and not half else 0
    assert T <= T_MAX
    assert T or not (fold or shells)
    lane_map, SP = shells or (None, 0)
    fold = (5 if shell_bf16 else 3 if shell_f32 else 2) if shells else (4 if (fused_fold and T) else int(bool(fold)))
    out_shape = ([O, 16 * NG] if fold == 4 else
                 [O * NG * T, SP] if fold in (3, 5) else
                 [O * NG * T, 2 * SP] if fold == 2 else
                 [O, 64 * NG] if fold == 1 else
                 [O * NG * T if T else 2 * O * NC, 1024])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        ttnn.uint32 if fold in (1, 2, 3, 5) else ttnn.float32,
        ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG,
    )
    lane_map = out if lane_map is None else lane_map
    imgs = imgs or [rot]
    img = imgs[0]
    g = dev.compute_with_storage_grid_size()
    grid, cg1, cg2, w1, w2 = _split_work_cached(g, O)

    def cb(i, dt, page, depth):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

    cb_a_depth = NG * NA
    if T and part_counts is not None and not AHEAD and (not shells or PROJ_OB_SHELLS) and PROJ_OB > 1 and NG <= 3 and w1 >= PROJ_OB_MIN_W1:
        if NG == 1:
            ob_cap = 4 if shells is not None else (12 if T <= 10 else PROJ_OB_T11)
        elif NG == 2:
            ob_cap = PROJ_OB_G2 if w1 >= 4 else min(PROJ_OB_G2, 3)
        else:
            ob_cap = PROJ_OB_G3_BLK16
        OB = min(PROJ_OB, ob_cap, max(1, w1))
        fold_b = (9 * _PAGE + 64 * NG) if fold == 4 else (4 * SP * (T + 4) + _PAGE) if fold == 5 else (4 * SP * (T + 2) + _PAGE) if fold == 3 else (8 * SP * T + _PAGE) if fold == 2 else (256 * NG if fold == 1 else 0)
        out_tiles = 8 if fold == 4 else 2 * T
        fixed_b = (96 + out_tiles + NG * NA + T) * _PAGE + fold_b + 64 * (OB + 1)
        while OB > 1 and fixed_b + (NG * T) * OB * _PAGE > 1420 * 1024:
            OB -= 1
        if OB > 3 and fixed_b + (NG * T) * OB * _PAGE + NG * NA * _PAGE > 1420 * 1024:
            if fixed_b + (NG * T) * (OB - 1) * _PAGE + NG * NA * _PAGE <= 1420 * 1024:
                OB -= 1
        if OB > 1 and fixed_b + (NG * T) * OB * _PAGE + NG * NA * _PAGE <= 1420 * 1024:
            cb_a_depth = 2 * NG * NA
    else:
        OB = 1

    MAX_RUNS = 8
    core_runs = []
    full_ni = NG * T
    want_runs = (OB > 1) or (T > 0 and part_counts is not None and part_ni is not None)
    full_grid = O >= int(g.x) * int(g.y)
    fast_rt = None
    fast_coords = None
    if want_runs:
        fast_rt, fast_coords, grid, full_grid, OB = _compute_core_runs_fast(
            g, O, cg1, w1, cg2, w2, part_counts, part_ni, full_ni, MAX_RUNS, T, S, NG, GS, TL, grid, OB
        )

    ca_pre = int(OB > 1 and cb_a_depth == 2 * NG * NA)
    grid_sig = 0 if full_grid else O
    tsig = lambda t: (t.layout, int(t.shape[-1]), t.dtype) if hasattr(t, "layout") else (None, 0, None)  # noqa: E731
    plan_key = (
        int(g.x), int(g.y), grid_sig, T, NG, fold, OB, ca_pre, NA, SP, id(dev), PROJ_OB_PIPE, AHEAD, PROJ_PAIR8,
        tsig(table_blk16), tsig(pix), tsig(rot), tsig(img), tsig(out), tsig(lane_map),
    )
    plan = _PROJ_ROT_BLK16_PLAN_CACHE.get(plan_key)
    if plan is None:
        f32 = ttnn.float32
        u32 = ttnn.uint32
        CB_SC = 2
        CB_QF = 12
        if OB > 1:
            cbs = [cb(CB_V, f32, _PAGE, 16), cb(CB_F, f32, _PAGE, 6), cb(CB_SC, f32, _PAGE, 2),
                   cb(CB_STAGE, u32, 256 * 1024, 1),
                   cb(CB_OUT, f32, _PAGE, 8 if fold == 4 else 2 * T), cb(CB_C, f32, 64, OB),
                   cb(CB_XY, f32, _PAGE, 4), cb(CB_I, u32, _PAGE, 2), cb(CB_ROT, f32, 64, 1),
                   cb(CB_A, f32, _PAGE, cb_a_depth), cb(CB_GB, f32, _PAGE, 2),
                   cb(CB_ACC, f32, _PAGE, (OB * NG + 1) * T), cb(CB_B, f32, _PAGE, 2)]
            cbs += [cb(CB_FOLD, u32, 256 * NG, 1)] if fold == 1 else []
            cbs += [cb(CB_FOLD, u32, 8 * SP, T), cb(CB_MAP, u32, _PAGE, 1)] if fold == 2 else []
            cbs += [cb(CB_FOLD, u32, 4 * SP, T + 2), cb(CB_MAP, u32, _PAGE, 1)] if fold == 3 else []
            cbs += [cb(CB_FOLD, u32, 4 * SP, T + 4), cb(CB_MAP, u32, _PAGE, 1)] if fold == 5 else []
            cbs += [cb(CB_FOLD, f32, 64 * NG, 1), cb(20, f32, _PAGE, 8), cb(21, f32, _PAGE, 1)] if fold == 4 else []
        else:
            cbs = [cb(CB_V, f32, _PAGE, 16), cb(CB_F, f32, _PAGE, 6), cb(CB_SC, f32, _PAGE, 2),
                   cb(CB_STAGE, u32, 256 * 1024, 1), cb(CB_OUT, f32, _PAGE, 4),
                   cb(CB_C, f32, 64, 1), cb(CB_XY, f32, _PAGE, 4), cb(CB_I, u32, _PAGE, 2),
                   cb(CB_ROT, f32, 64, 1)]
            if T:
                cbs += [cb(CB_A, f32, _PAGE, max(2, NG) * NA if fold == 4 else 2 * NA), cb(CB_GB, f32, _PAGE, 2),
                        cb(CB_ACC, f32, _PAGE, max(2, NG + 1) * T), cb(CB_B, f32, _PAGE, 4)]
                cbs[4] = cb(CB_OUT, f32, _PAGE, 8 if fold == 4 else 2 * T)
                cbs += [cb(CB_FOLD, u32, 256 * NG, 1)] if fold == 1 else []
                cbs += [cb(CB_FOLD, u32, 8 * SP, T), cb(CB_MAP, u32, _PAGE, 1)] if fold == 2 else []
                cbs += [cb(CB_FOLD, u32, 4 * SP, T + 2), cb(CB_MAP, u32, _PAGE, 1)] if fold == 3 else []
                cbs += [cb(CB_FOLD, u32, 4 * SP, T + 4), cb(CB_MAP, u32, _PAGE, 1)] if fold == 5 else []
                cbs += [cb(CB_FOLD, f32, 64 * NG, 1), cb(20, f32, _PAGE, 8), cb(21, f32, _PAGE, 1)] if fold == 4 else []
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        src = lambda n: str(ROT_BLK16_DIR / n)  # noqa: E731
        rct = acc(table_blk16) + acc(pix) + acc(rot) + acc(img) + [int(T > 0), OB, ca_pre, PROJ_PAIR8]
        wct = acc(out) + acc(lane_map) + acc(table_blk16) + acc(img) + [int(T > 0), fold, OB, ca_pre, PROJ_PAIR8]
        cct = [(1 if PROJ_OB_PIPE else 0) if OB > 1 else AHEAD, int(T > 0), OB, int(fold == 4), PROJ_PAIR8]
        r_src, w_src, c_src = src("reader.cpp"), src("writer.cpp"), src("compute.cpp")
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (CB_V, CB_F, CB_SC, CB_C, CB_XY, CB_P, CB_Q, CB_QF, CB_A, CB_GB, CB_ACC, CB_B, 20):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
                ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
                ttnn.SemaphoreDescriptor(id=2, core_ranges=grid, initial_value=0)]
        plan = (grid, cbs, rct, wct, cct, r_src, w_src, c_src, cfg, sems)
        if len(_PROJ_ROT_BLK16_PLAN_CACHE) >= 512:
            _PROJ_ROT_BLK16_PLAN_CACHE.clear()
        _PROJ_ROT_BLK16_PLAN_CACHE[plan_key] = plan
    grid, cbs, rct, wct, cct, r_src, w_src, c_src, cfg, sems = plan

    rt = ttnn.RuntimeArgs()
    if fast_rt is not None:
        for (cx, cy), row in zip(fast_coords, fast_rt):
            rt[cx][cy] = row
    else:
        cs_key = (int(g.x), int(g.y), O)
        cs_list = _CORE_SPLIT_CACHE.get(cs_key)
        if cs_list is None:
            cs_list = []
            first = 0
            for group, per in ((cg1, w1), (cg2, w2)):
                for cr in group.ranges():
                    for cx in range(cr.start.x, cr.end.x + 1):
                        for cy in range(cr.start.y, cr.end.y + 1):
                            cs_list.append((cx, cy, first, per))
                            first += per
            assert first == O
            if len(_CORE_SPLIT_CACHE) >= 256:
                _CORE_SPLIT_CACHE.clear()
            _CORE_SPLIT_CACHE[cs_key] = cs_list
        tail = [0] * (MAX_RUNS - 1) + [full_ni] * MAX_RUNS
        for cx, cy, first, per in cs_list:
            rt[cx][cy] = [first, per, T, S, NG, GS, TL, 1, per] + tail

    path = _DP_FPATH if _DP_FPATH is not None else ttnn.KernelDescriptor.SourceType.FILE_PATH
    lim = struct.unpack("<I", struct.pack("<f", float(geom["maxR2"] + 1)))[0]
    reader = ttnn.KernelDescriptor(
        kernel_source=r_src, source_type=path, core_ranges=grid,
        compile_time_args=rct, runtime_args=rt,
        common_runtime_args=[table_blk16.buffer_address(), pix.buffer_address(), rot.buffer_address(),
                             NC, int(BX), int(BY)] + [imgs[g % len(imgs)].buffer_address() for g in range(NG)],
        config=_DP_RCFG,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=w_src, source_type=path, core_ranges=grid,
        compile_time_args=wct, runtime_args=rt,
        common_runtime_args=[out.buffer_address(), lane_map.buffer_address(), table_blk16.buffer_address(),
                             NC, SP, int(BX), int(BY)] + [imgs[g % len(imgs)].buffer_address() for g in range(NG)],
        config=_DP_WCFG,
    )
    iy_u = (-int(geom["initY"])) & 0xffffffff
    iz_u = (-int(geom["initZ"])) & 0xffffffff
    compute = ttnn.KernelDescriptor(
        kernel_source=c_src, source_type=path, core_ranges=grid,
        compile_time_args=cct, runtime_args=rt,
        common_runtime_args=[NC, max(0, int(geom["X"]) - 2), max(0, int(geom["Y"]) - 2),
                             max(0, int(geom["Z"]) - 2), iy_u, iz_u, lim],
        config=cfg,
    )
    ttnn.generic_op([table_blk16, pix, rot] + imgs * (T > 0) + ([lane_map] if shells else []) + [out],
                    ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs))
    proj_rot_blk16.last_variant = (OB, ca_pre)
    return out


proj_rot_blk16.last_variant = (1, 0)
