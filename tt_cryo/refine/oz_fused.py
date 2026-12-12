"""Fused Ozaki digit-pair matmul: S_k = sum_{i<=k} A_i @ B_{k-i} for k < n, exact integers, one Tensix program.

A: bf16 TILE [n, R, K] digits in [-2, 2]; B: bf16 TILE [n, K, O]; S: fp32 TILE [n, R, O]. R a multiple of 32 RB, O of
32 NB, K of 32 tiles times a whole number that splits into the fewest equal runs of at most KR = 15 tiles (the
480-wide run whose FPU partials stay below 2^11, exact). The run partials are
added on the SFPU into an fp32 accumulator in L1, so nothing but S goes back to DRAM (ttnn.matmul + ttnn.add wrote and
re-read an fp32 [R, O] partial per run and pair: DRAM-bound at 8.4 TFLOP/s, results/global_pass_s50_prod_shape.jsonl).
"""
from __future__ import annotations

import os

import ttnn
from tt_cryo.primitives import core_split
from ..primitives.kdir import kernel_dir

KDIR = kernel_dir("oz_fused")
RB, NB, KR = 16, 8, 15
# TT_RELION_OZ_ZIG=1 (default): balanced unit order. A unit is (digit k, row block, column block) and costs k + 1 digit
# pairs; cores take consecutive units, so in the plain k-major order the cores holding the last digits do about twice
# the mean work (2n / (n + 1)) and set the wall. The zigzag order pairs digit k with n - 1 - k. Same sums, same output.
ZIG = int(os.environ.get("TT_RELION_OZ_ZIG", "1") not in ("", "0"))

def oz_fused(A, B, n, rb=RB, nb=NB, bt=False, q=1, adm=False, bdm=False):
    """bt: B is [n, O, K] (row-major digits of the reference, no transpose needed); the unpacker transposes each tile.
    q: independent batches in one program (local passes: one small product per pooled orientation set). A is
    [q*n, R, K], B [q*n, K, O] (or [q*n, O, K]), S [q*n, R, O]; batch j owns digit planes j*n .. j*n+n-1.
    adm: A is digit-major [n*q, R, K] instead (plane i of batch j = i*q + j), as oz_cut emits for q stacked
    particles; bdm: likewise for B (bt only). S stays batch-major."""
    assert bt or not bdm
    dev = A.device()
    R, K = int(A.shape[-2]), int(A.shape[-1])
    O = int(B.shape[-2]) if bt else int(B.shape[-1])
    NRUN = -(-K // (32 * KR))
    kr = K // (32 * NRUN)                    # tiles a run
    assert R % (32 * rb) == 0 and O % (32 * nb) == 0 and K == 32 * kr * NRUN and int(B.shape[-1 if bt else -2]) == K
    RT, OT = R // 32, O // 32
    NRB, NCB = RT // rb, OT // nb
    assert int(A.shape[0]) == q * n and int(B.shape[0]) == q * n
    S = ttnn.allocate_tensor_on_device(ttnn.Shape([q * n, R, O]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    units = q * n * NRB * NCB
    g = dev.compute_with_storage_grid_size()
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, units, 0)

    def cb(i, dt, page, depth):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

    cbs = [cb(0, ttnn.bfloat16, 2048, 2 * kr), cb(1, ttnn.bfloat16, 2048, 2 * kr * nb),
           cb(24, ttnn.float32, 4096, rb * nb), cb(25, ttnn.float32, 32, 1), cb(26, ttnn.float32, 32, 1),
           cb(16, ttnn.float32, 4096, 2)]
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == units
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=acc(A) + acc(B) + [rb, nb, kr, NRUN, RT, OT, NRB, NCB, int(bt), n, int(adm), q, int(bdm), ZIG],
                                   runtime_args=rt, common_runtime_args=[A.buffer_address(), B.buffer_address()],
                                   config=(ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None))
    writer = ttnn.KernelDescriptor(kernel_source=str(KDIR / "writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=acc(S) + [rb, nb, RT, OT, NRB, NCB, n, ZIG], runtime_args=rt,
                                   common_runtime_args=[S.buffer_address()], config=(ttnn.WriterConfigDescriptor() if hasattr(ttnn, 'WriterConfigDescriptor') else None))
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[24] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=str(KDIR / "compute.cpp"), source_type=path, core_ranges=grid,
                                    compile_time_args=[rb, nb, kr, NRUN, NRB, NCB, int(bt), n, ZIG], runtime_args=rt, config=cfg)
    ttnn.generic_op([A, B, S], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return S


ADIR = kernel_dir("oz_all")
_OZ_ALL_PLAN_CACHE: dict[tuple, tuple] = {}
_OZ_CUT_PLAN_CACHE: dict[tuple, tuple] = {}
_FPATH = getattr(getattr(getattr(ttnn, 'KernelDescriptor', None), 'SourceType', None), 'FILE_PATH', None)
_READER_CFG = (ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None)
_WRITER_CFG = (ttnn.WriterConfigDescriptor() if hasattr(ttnn, 'WriterConfigDescriptor') else None)


def _build_grid_rt(g, units: int):
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, units, 0)
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == units
    return grid, rt


def _make_cb(grid, i, dt, page, depth):
    fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
    return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])


def oz_all(A, B, ea, eb, n, rb=None, nb=None):
    """Fused all-diagonals Ozaki product + oz_combine epilogue: returns (hi, lo) fp32 TILE [R, O] directly with
    no intermediate S tensor in DRAM. A: bf16 TILE [n, R, K], B: bf16 TILE [n, O, K] (bt=True), ea: int32 RM
    [R/32, 32], eb: int32 RM [O/32, 32]. Returns None if no (rb, nb) block fits L1 (caller falls back to
    oz_fused + oz_combine)."""
    dev = A.device()
    R, K = int(A.shape[-2]), int(A.shape[-1])
    O = int(B.shape[-2])
    NRUN = -(-K // (32 * KR))
    kr = K // (32 * NRUN)
    RT, OT = R // 32, O // 32
    assert K == 32 * kr * NRUN and int(B.shape[-1]) == K and int(A.shape[0]) == n and int(B.shape[0]) == n
    g = dev.compute_with_storage_grid_size()
    ncores = int(g.x) * int(g.y)

    # Pick largest (rb, nb) that divides (RT, OT), keeps cores busy, and fits L1 (~1.36 MB usable CB budget).
    L1_BUDGET = 1_380_000
    b_depth = 2
    if rb is None or nb is None:
        chosen = None
        # Prefer larger (rb, nb) for fewer DRAM passes, while keeping enough units to fill the grid.
        cands = [(2, 4), (2, 2), (1, 4), (1, 2), (1, 1)]
        for r_c, n_c in cands:
            if RT % r_c or OT % n_c:
                continue
            units = (RT // r_c) * (OT // n_c)
            if units < 64 and (r_c > 1 or n_c > 1):
                continue
            for bd in (2, 1):
                l1 = n * r_c * n_c * 4096 + n * r_c * kr * 2048 + bd * kr * n_c * 2048 + 32768
                if l1 <= L1_BUDGET:
                    chosen = (r_c, n_c, bd)
                    break
            if chosen is not None:
                break
        if chosen is None:
            return None
        rb, nb, b_depth = chosen
    else:
        l1_2 = n * rb * nb * 4096 + n * rb * kr * 2048 + 2 * kr * nb * 2048 + 32768
        l1_1 = n * rb * nb * 4096 + n * rb * kr * 2048 + 1 * kr * nb * 2048 + 32768
        if l1_2 <= L1_BUDGET:
            b_depth = 2
        elif l1_1 <= L1_BUDGET:
            b_depth = 1
        else:
            return None

    NRB, NCB = RT // rb, OT // nb
    units = NRB * NCB
    hi = ttnn.allocate_tensor_on_device(ttnn.Shape([R, O]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    lo = ttnn.allocate_tensor_on_device(ttnn.Shape([R, O]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    pkey = (int(g.x), int(g.y), rb, nb, kr, NRUN, RT, OT, NCB, n, b_depth)
    plan = _OZ_ALL_PLAN_CACHE.get(pkey)
    if plan is None:
        grid, rt = _build_grid_rt(g, units)
        cbs = [_make_cb(grid, 0, ttnn.bfloat16, 2048, n * rb * kr),
               _make_cb(grid, 1, ttnn.bfloat16, 2048, b_depth * kr * nb),
               _make_cb(grid, 2, ttnn.float32, 4096, 2),
               _make_cb(grid, 3, ttnn.int32, 128, rb + nb),
               _make_cb(grid, 24, ttnn.float32, 4096, n * rb * nb),
               _make_cb(grid, 16, ttnn.float32, 4096, 2),
               _make_cb(grid, 17, ttnn.float32, 4096, 2)]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(A) + acc(B) + acc(ea) + acc(eb) + [rb, nb, kr, NRUN, RT, OT, NCB, n]
        w_ct = acc(hi) + acc(lo) + [rb, nb, OT, NCB]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[24] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        compute = ttnn.KernelDescriptor(kernel_source=str(ADIR / "compute.cpp"), source_type=_FPATH, core_ranges=grid,
                                        compile_time_args=[rb, nb, kr, NRUN, n], runtime_args=rt, config=cfg)
        plan = (grid, rt, cbs, r_ct, w_ct, compute, str(ADIR / "reader.cpp"), str(ADIR / "writer.cpp"))
        _OZ_ALL_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, compute, r_src, w_src = plan
    reader = ttnn.KernelDescriptor(kernel_source=r_src, source_type=_FPATH, core_ranges=grid,
                                   compile_time_args=r_ct, runtime_args=rt,
                                   common_runtime_args=[A.buffer_address(), B.buffer_address(), ea.buffer_address(), eb.buffer_address()],
                                   config=_READER_CFG)
    writer = ttnn.KernelDescriptor(kernel_source=w_src, source_type=_FPATH, core_ranges=grid,
                                   compile_time_args=w_ct, runtime_args=rt,
                                   common_runtime_args=[hi.buffer_address(), lo.buffer_address()],
                                   config=_WRITER_CFG)
    ttnn.generic_op([A, B, ea, eb, hi, lo], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return hi, lo


CDIR = kernel_dir("oz_combine")


def oz_combine(S, ea, eb, n, q=1):
    """S fp32 TILE [n, R, O] from oz_fused; ea int32 RM [R/32, 32] row exponents, eb int32 RM [O/32, 32] column
    exponents. q batches (oz_fused q-batched): S [q n, R, O], ea [q R/32, 32], eb [q O/32, 32], out [q R, O].
    Returns (hi, lo) fp32 TILE [R, O], the df32 of sum_k S_k 2^-(2k+2) 2^(ea[r] + eb[c]): Horner
    (H <- 4 H + S_k, exact x4) with TwoSum on the SFPU in one pass over S, then one exact 2^(ea + eb - 2n) scale
    (the ttnn chain cost ~6 [R, O] DRAM passes per digit). Needs ea + eb - 2n > -126."""
    dev = S.device()
    R, O = int(S.shape[-2]), int(S.shape[-1])
    RT, OT = R // 32, O // 32
    assert int(S.shape[0]) == q * n and int(ea.shape[0]) == q * RT and int(eb.shape[0]) == q * OT
    hi = ttnn.allocate_tensor_on_device(ttnn.Shape([q * R, O]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    lo = ttnn.allocate_tensor_on_device(ttnn.Shape([q * R, O]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    units = q * RT * OT
    g = dev.compute_with_storage_grid_size()
    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, units, 0)

    def cb(i, dt, page, depth):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

    cbs = [cb(0, ttnn.float32, 4096, 2 * n), cb(2, ttnn.float32, 4096, 2), cb(3, ttnn.int32, 128, 2),
           cb(16, ttnn.float32, 4096, 2), cb(17, ttnn.float32, 4096, 2)]
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [first, per]
                    first += per
    assert first == units
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=str(CDIR / "reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=acc(S) + acc(ea) + acc(eb) + [n, RT, OT], runtime_args=rt,
                                   common_runtime_args=[S.buffer_address(), ea.buffer_address(), eb.buffer_address()],
                                   config=(ttnn.ReaderConfigDescriptor() if hasattr(ttnn, 'ReaderConfigDescriptor') else None))
    writer = ttnn.KernelDescriptor(kernel_source=str(CDIR / "writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=acc(hi) + acc(lo), runtime_args=rt,
                                   common_runtime_args=[hi.buffer_address(), lo.buffer_address()],
                                   config=(ttnn.WriterConfigDescriptor() if hasattr(ttnn, 'WriterConfigDescriptor') else None))
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (0, 2):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=str(CDIR / "compute.cpp"), source_type=path, core_ranges=grid,
                                    compile_time_args=[n], runtime_args=rt, config=cfg)
    ttnn.generic_op([S, ea, eb, hi, lo], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return hi, lo


XDIR = kernel_dir("oz_cut")


def oz_cut(X, ea, n, grp=2):
    """X fp32 TILE [R, K] (padded), ea int32 RM [R/32, 32] row exponents (|X[r]| <= 2^ea[r]). Returns bf16 TILE
    [n, R, K] base-4 digits in [-2, 2] with X 2^-ea = sum_i d_i 2^-(2i+1) + residual (< 2^-(2n+1)), in one pass
    (the ttnn chain was ~4 [R, K] DRAM passes per digit)."""
    dev = X.device()
    R, K = int(X.shape[-2]), int(X.shape[-1])
    RT, KT = R // 32, K // 32
    D = ttnn.allocate_tensor_on_device(ttnn.Shape([n, R, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    units = RT * KT
    g = dev.compute_with_storage_grid_size()
    pkey = (int(g.x), int(g.y), RT, KT, n, grp)
    plan = _OZ_CUT_PLAN_CACHE.get(pkey)
    if plan is None:
        grid, rt = _build_grid_rt(g, units)
        cbs = [_make_cb(grid, 0, ttnn.float32, 4096, 2), _make_cb(grid, 1, ttnn.float32, 4096, 2),
               _make_cb(grid, 2, ttnn.int32, 128, 1), _make_cb(grid, 16, ttnn.bfloat16, 2048, 12)]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(X) + acc(ea) + [KT]
        w_ct = acc(D) + [n, units]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 1):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        compute = ttnn.KernelDescriptor(kernel_source=str(XDIR / "compute.cpp"), source_type=_FPATH, core_ranges=grid,
                                        compile_time_args=[n, grp], runtime_args=rt, config=cfg)
        plan = (grid, rt, cbs, r_ct, w_ct, compute, str(XDIR / "reader.cpp"), str(XDIR / "writer.cpp"))
        _OZ_CUT_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, compute, r_src, w_src = plan
    reader = ttnn.KernelDescriptor(kernel_source=r_src, source_type=_FPATH, core_ranges=grid,
                                   compile_time_args=r_ct, runtime_args=rt,
                                   common_runtime_args=[X.buffer_address(), ea.buffer_address()],
                                   config=_READER_CFG)
    writer = ttnn.KernelDescriptor(kernel_source=w_src, source_type=_FPATH, core_ranges=grid,
                                   compile_time_args=w_ct, runtime_args=rt,
                                   common_runtime_args=[D.buffer_address()], config=_WRITER_CFG)
    ttnn.generic_op([X, ea, D], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return D


KCDIR = kernel_dir("cand")


CAND_CAP_INIT = int(os.environ.get("TT_RELION_CAND_CAP_INIT", "512"))
_CAND_PLAN_CACHE: dict[tuple, tuple] = {}
_RMIN_PLAN_CACHE: dict[tuple, tuple] = {}


def _cand_enqueue(D, thr, rows, cols, cap):
    """Enqueue dual-RISC-V candidate compaction of D on chip without blocking; returns (OUT, CNT, nslots, cap_half)."""
    cap_half = max(256, cap // 2)
    assert cap_half % 256 == 0
    dev = D.device()
    R, O = int(D.padded_shape[-2]), int(D.padded_shape[-1])
    RT, OT = R // 32, O // 32
    units = RT * OT
    g = dev.compute_with_storage_grid_size()
    pkey = (int(g.x), int(g.y), units)
    plan = _CAND_PLAN_CACHE.get(pkey)
    if plan is None:
        ncores, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, units, 0)
        nslots = 2 * ncores
        cbs = [_make_cb(grid, 0, ttnn.float32, 4096, 2), _make_cb(grid, 1, ttnn.float32, 128, 1),
               _make_cb(grid, 2, ttnn.uint32, 2048, 1), _make_cb(grid, 3, ttnn.uint32, 64, 1),
               _make_cb(grid, 4, ttnn.float32, 4096, 2), _make_cb(grid, 5, ttnn.float32, 128, 1),
               _make_cb(grid, 6, ttnn.uint32, 2048, 1), _make_cb(grid, 7, ttnn.uint32, 64, 1)]
        rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = core = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        nu_r = (per + 1) // 2
                        nu_w = per - nu_r
                        rt_r[cx][cy] = [first, nu_r, 2 * core]
                        rt_w[cx][cy] = [first + nu_r, nu_w, 2 * core + 1]
                        first += per
                        core += 1
        assert first == units and core == ncores
        plan = (nslots, grid, cbs, rt_r, rt_w, str(KCDIR / "reader.cpp"))
        _CAND_PLAN_CACHE[pkey] = plan
    nslots, grid, cbs, rt_r, rt_w, src = plan
    OUT = ttnn.allocate_tensor_on_device(ttnn.Shape([nslots, 2 * cap_half]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    CNT = ttnn.allocate_tensor_on_device(ttnn.Shape([nslots, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    ct_base = acc(D) + acc(thr) + acc(OUT) + acc(CNT)
    cargs = [D.buffer_address(), thr.buffer_address(), OUT.buffer_address(), CNT.buffer_address(), OT, cap_half, cols, rows]
    kr = ttnn.KernelDescriptor(kernel_source=src, source_type=_FPATH, core_ranges=grid,
                               compile_time_args=ct_base + [0], runtime_args=rt_r,
                               common_runtime_args=cargs, config=_READER_CFG)
    kw = ttnn.KernelDescriptor(kernel_source=src, source_type=_FPATH, core_ranges=grid,
                               compile_time_args=ct_base + [4], runtime_args=rt_w,
                               common_runtime_args=cargs, config=_WRITER_CFG)
    ttnn.generic_op([D, thr, OUT, CNT], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return OUT, CNT, nslots, cap_half


def _cand_unpack_host(o, cnt):
    import numpy as np
    from .fast_ops import cand_unpack_raw_fast
    res = cand_unpack_raw_fast(o, cnt)
    if res is not None:
        return res
    ou, of = o.view(np.uint32), o.view(np.float32)
    nz = np.flatnonzero(cnt)
    idx = np.concatenate([ou[j, 0:2 * cnt[j]:2] for j in nz]).astype(np.int64)
    val = np.concatenate([of[j, 1:2 * cnt[j]:2] for j in nz])
    return idx, val


def _cand_slice_out(OUT, nslots, cap_half, m):
    """Return a power-of-2 bucketed slice of OUT [nslots, 2*cap_half] uint32 when m is well below cap_half."""
    if nslots * 2 * cap_half * 4 <= 524288:
        return OUT
    raw = 2 * m
    if raw >= cap_half:
        return OUT
    cols_need = 64
    while cols_need < raw:
        cols_need <<= 1
    if cols_need <= cap_half:
        OUT_s = ttnn.slice(OUT, [0, 0], [nslots, cols_need])
        ttnn.deallocate(OUT)
        return OUT_s
    return OUT


KMDIR = kernel_dir("row_min")


def row_min_enqueue(D, cols, nb_max=None):
    """Enqueue exact IEEE-754 float32 row minimum of D (fp32 TILE [RT*32, OT*32]) over [0, cols) without blocking.

    Returns (OUT, RT, NB) where OUT is fp32 RM [RT * NB, 32] on device.
    """
    dev = D.device()
    R, O = int(D.padded_shape[-2]), int(D.padded_shape[-1])
    RT, OT = R // 32, O // 32
    g = dev.compute_with_storage_grid_size()
    if nb_max is None:
        nb_max = max(8, (2 * int(g.x) * int(g.y)) // max(RT, 1))
    NB = min(OT, nb_max)
    units = RT * NB
    pkey = (int(g.x), int(g.y), units)
    plan = _RMIN_PLAN_CACHE.get(pkey)
    if plan is None:
        _ncores, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, units, 0)
        cbs = [_make_cb(grid, 0, ttnn.float32, 4096, 2), _make_cb(grid, 1, ttnn.float32, 128, 1),
               _make_cb(grid, 2, ttnn.float32, 4096, 2), _make_cb(grid, 3, ttnn.float32, 128, 1)]
        rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, w1), (cg2, w2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        nu_r = (per + 1) // 2
                        nu_w = per - nu_r
                        rt_r[cx][cy] = [first, nu_r]
                        rt_w[cx][cy] = [first + nu_r, nu_w]
                        first += per
        assert first == units
        plan = (grid, cbs, rt_r, rt_w, str(KMDIR / "reader.cpp"))
        _RMIN_PLAN_CACHE[pkey] = plan
    grid, cbs, rt_r, rt_w, src = plan
    OUT = ttnn.allocate_tensor_on_device(ttnn.Shape([units, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev,
                                         ttnn.DRAM_MEMORY_CONFIG)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    ct_base = acc(D) + acc(OUT)
    cargs = [D.buffer_address(), OUT.buffer_address(), OT, cols, NB]
    kr = ttnn.KernelDescriptor(kernel_source=src, source_type=_FPATH, core_ranges=grid,
                               compile_time_args=ct_base + [0], runtime_args=rt_r,
                               common_runtime_args=cargs, config=_READER_CFG)
    kw = ttnn.KernelDescriptor(kernel_source=src, source_type=_FPATH, core_ranges=grid,
                               compile_time_args=ct_base + [2], runtime_args=rt_w,
                               common_runtime_args=cargs, config=_WRITER_CFG)
    ttnn.generic_op([D, OUT], ttnn.ProgramDescriptor(kernels=[kr, kw], semaphores=[], cbs=cbs))
    return OUT, RT, NB


def row_min_finish(items, dr):
    """Read back enqueued row_min outputs [(OUT, RT, NB), ...] and return exact fp64 minima for rows `dr`."""
    import numpy as np
    rmin = None
    for OUT, RT, NB in items:
        arr = ttnn.to_torch(OUT).numpy().reshape(RT, NB, 32).min(axis=1).reshape(-1)[dr].astype(np.float64)
        ttnn.deallocate(OUT)
        rmin = arr if rmin is None else np.minimum(rmin, arr)
    return rmin


def _cand_finish(D, thr, rows, cols, OUT, CNT, nslots, cap_half, max_cap=1 << 17, sub=None):
    import time

    import numpy as np
    sub, ts = sub or (lambda name, t0: t0), time.time()
    cnt = ttnn.to_torch(CNT).numpy().astype(np.int64)[:, 0]
    ts = sub("rd_cnt_s", ts)
    m = int(cnt.max())
    if m > cap_half:
        need = int(cap_half)
        while need < m:
            need <<= 1
        ttnn.deallocate(OUT); ttnn.deallocate(CNT)
        if need > max_cap or 2 * nslots * need >= rows * cols:
            return None
        return cand_compact(D, thr, rows, cols, 2 * need, max_cap, sub)
    ttnn.deallocate(CNT)
    if m == 0:
        ttnn.deallocate(OUT)
        sub("rd_out_s", ts)
        return np.empty(0, np.int64), np.empty(0, np.float32)
    if 2 * nslots * m * 2 >= rows * cols or int(cnt.sum()) * 6 >= rows * cols:
        ttnn.deallocate(OUT)
        return None
    OUT = _cand_slice_out(OUT, nslots, cap_half, m)
    o = ttnn.to_torch(OUT).numpy()
    ttnn.deallocate(OUT)
    idx, val = _cand_unpack_host(o, cnt)
    sub("rd_out_s", ts)
    return idx, val


def cand_compact(D, thr, rows, cols, cap=None, max_cap=1 << 17, sub=None):
    """Candidate compaction of d2 on chip (dual-RISC-V). D fp32 TILE [R, O] (R, O multiples of 32), thr fp32 RM
    [R/32, 32] per-row thresholds. Every element D[r, c] < thr[r] with r < rows, c < cols is emitted as
    (r * cols + c, value) exactly. Returns (idx int64, val float32), or None if overflow exceeds dense cost."""
    import time
    if cap is None:
        cap = CAND_CAP_INIT
    sub, ts = sub or (lambda name, t0: t0), time.time()
    OUT, CNT, nslots, cap_half = _cand_enqueue(D, thr, rows, cols, cap)
    sub("rd_scan_s", ts)
    return _cand_finish(D, thr, rows, cols, OUT, CNT, nslots, cap_half, max_cap, sub)


def cand_compact_many(chunks, thr, rows, cap=None, max_cap=1 << 17, sub=None, wait=None):
    """Enqueue dual-RISC-V cand_compact for all (D, o0, O) chunks back-to-back, then read back."""
    import time

    import numpy as np
    if cap is None:
        cap = CAND_CAP_INIT
    sub, ts = sub or (lambda name, t0: t0), time.time()
    inflight = []
    for D, o0, O in chunks:
        inflight.append((D, o0, O, *_cand_enqueue(D, thr, rows, O, cap)))
    sub("rd_scan_s", ts)
    if wait is not None:
        wait(ts)
    # Read all CNT tensors first, then enqueue tight slices + retries back-to-back before OUT readbacks.
    ts = time.time()
    cnts = []
    for D, o0, O, OUT, CNT, nslots, cap_half in inflight:
        cnt = ttnn.to_torch(CNT).numpy().astype(np.int64)[:, 0]
        ttnn.deallocate(CNT)
        cnts.append(cnt)
    ts = sub("rd_cnt_s", ts)
    staged = []
    for (D, o0, O, OUT, _CNT, nslots, cap_half), cnt in zip(inflight, cnts):
        m = int(cnt.max())
        if m == 0:
            ttnn.deallocate(OUT)
            staged.append((D, o0, O, "empty", None, None))
        elif m > cap_half:
            need = int(cap_half)
            while need < m:
                need <<= 1
            ttnn.deallocate(OUT)
            if need > max_cap or 2 * nslots * need >= rows * O:
                staged.append((D, o0, O, "dense", None, None))
            else:
                r_out, r_cnt, r_nslots, r_ch = _cand_enqueue(D, thr, rows, O, 2 * need)
                staged.append((D, o0, O, "retry", (r_out, r_cnt, r_nslots, r_ch), None))
        elif 2 * nslots * m * 2 >= rows * O or int(cnt.sum()) * 6 >= rows * O:
            ttnn.deallocate(OUT)
            staged.append((D, o0, O, "dense", None, None))
        else:
            OUT_s = _cand_slice_out(OUT, nslots, cap_half, m)
            staged.append((D, o0, O, "ready", OUT_s, cnt))
    ready_idx = [i for i, item in enumerate(staged) if item[3] == "ready"]
    async_d2h = {}
    if len(ready_idx) >= 2:
        dev = staged[ready_idx[0]][4].device()
        try:
            from .resident import has_multi_cq
            if has_multi_cq(dev):
                ev0 = ttnn.record_event(dev, 0)
                ttnn.wait_for_event(1, ev0)
                for i in ready_idx:
                    payload = staged[i][4]
                    h = payload.cpu(blocking=False, cq_id=1)
                    ev1 = ttnn.record_event(dev, 1)
                    async_d2h[i] = (h, ev1, payload)
        except Exception:
            async_d2h.clear()
    out = []
    for i, (D, o0, O, kind, payload, cnt) in enumerate(staged):
        if kind == "empty":
            out.append((D, o0, O, (np.empty(0, np.int64), np.empty(0, np.float32))))
        elif kind == "dense":
            out.append((D, o0, O, None))
        elif kind == "retry":
            r_out, r_cnt, r_nslots, r_ch = payload
            out.append((D, o0, O, _cand_finish(D, thr, rows, O, r_out, r_cnt, r_nslots, r_ch, max_cap, sub)))
        else:
            if i in async_d2h:
                h, ev1, dev_t = async_d2h[i]
                ttnn.event_synchronize(ev1)
                o = ttnn.to_torch(h).numpy()
                ttnn.deallocate(dev_t)
            else:
                o = ttnn.to_torch(payload).numpy()
                ttnn.deallocate(payload)
            out.append((D, o0, O, _cand_unpack_host(o, cnt)))
    sub("rd_out_s", ts)
    return out
