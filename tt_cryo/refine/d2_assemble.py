"""Fused d2 assembly and shift-combine kernels for Resident.d2().

d2_assemble replaces the ~34 elementwise ttnn ops in Resident.d2()
(TwoSum(0.5*Nh, nxh) + 0.5*Nl + nxl + optional TwoSum(prior) + _rep + TwoSum(sh, -Ch) + lo - Cl)
with a single Tensix generic_op, optionally writes row-compacted ROW_MAJOR float32 output
directly for zero-untilize dense D2H readback, and optionally applies bit-exact IEEE-754 *2.0
scaling on-device when prior is None.

shift_combine replaces _rep(tU), _rep(tV), mul(c, tU), mul(s, tV), add(cu, sv), and pad(A, Kp)
with a single Tensix generic_op reading tU/tV modulo nb directly from DRAM.
"""
from __future__ import annotations

from pathlib import Path

import ttnn
from tt_cryo.primitives import core_split

KDIR = Path(__file__).resolve().parent / "kernels" / "d2_assemble"
SCDIR = Path(__file__).resolve().parent / "kernels" / "shift_combine"
STCDIR = Path(__file__).resolve().parent / "kernels" / "shift_turn_combine"
STCRDIR = Path(__file__).resolve().parent / "kernels" / "shift_turn_combine_reim"

_D2_PLAN_CACHE: dict[tuple, tuple] = {}
_SC_PLAN_CACHE: dict[tuple, tuple] = {}
_STC_PLAN_CACHE: dict[tuple, tuple] = {}
_STCR_PLAN_CACHE: dict[tuple, tuple] = {}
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


def d2_assemble(Ch, Cl, Nh, Nl, t_nxh, t_nxl, t_ph=None, t_pl=None, row_map_t=None, R_out=0, scale2=False):
    """Fused d2 assembly: returns fp32 TILE [rows, Op] (when row_map_t is None)
    or row-compacted fp32 ROW_MAJOR [R_out, Op] (when row_map_t is provided)."""
    dev = Ch.device()
    rows, Op = int(Ch.shape[0]), int(Ch.shape[1])
    nb = int(Nh.shape[0])
    assert rows % nb == 0 and nb % 32 == 0 and Op % 32 == 0
    RT, OT, NBT = rows // 32, Op // 32, nb // 32
    T = RT // NBT
    has_prior = 1 if (t_ph is not None and t_pl is not None) else 0
    out_rm = 1 if (row_map_t is not None and R_out > 0) else 0
    scale2_i = 1 if scale2 else 0

    g = dev.compute_with_storage_grid_size()
    ncores = int(g.x) * int(g.y)
    tb = T
    while tb > 1 and NBT * OT * (-(-T // tb)) < ncores:
        tb = (tb + 1) // 2
    ntg = -(-T // tb)
    units = NBT * OT * ntg

    if out_rm:
        D = ttnn.allocate_tensor_on_device(
            ttnn.Shape([int(R_out), Op]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
    else:
        D = ttnn.allocate_tensor_on_device(
            ttnn.Shape([rows, Op]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )

    ph_t = t_ph if has_prior else t_nxh
    pl_t = t_pl if has_prior else t_nxl
    rmap_t = row_map_t if out_rm else t_nxh

    pkey = (int(g.x), int(g.y), units, out_rm, scale2_i)
    plan = _D2_PLAN_CACHE.get(pkey)
    if plan is None:
        grid, rt = _build_grid_rt(g, units)
        cbs = [
            _make_cb(grid, 0, ttnn.float32, 4096, 2),
            _make_cb(grid, 1, ttnn.float32, 4096, 2),
            _make_cb(grid, 2, ttnn.float32, 4096, 2),
            _make_cb(grid, 3, ttnn.float32, 4096, 2),
            _make_cb(grid, 4, ttnn.float32, 4096, 2),
            _make_cb(grid, 5, ttnn.float32, 4096, 2),
            _make_cb(grid, 6, ttnn.float32, 4096, 2),
            _make_cb(grid, 7, ttnn.float32, 4096, 2),
            _make_cb(grid, 8, ttnn.float32, 4096, 1),
            _make_cb(grid, 9, ttnn.float32, 4096, 1),
            _make_cb(grid, 16, ttnn.float32, 4096, 2),
            _make_cb(grid, 24, ttnn.float32, 4096, 1),
            _make_cb(grid, 25, ttnn.float32, 4096, 1),
        ]
        if out_rm:
            cbs.append(_make_cb(grid, 26, ttnn.int32, 128, 1))
            cbs.append(_make_cb(grid, 27, ttnn.float32, 4096, 1))
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(Ch) + acc(Cl) + acc(Nh) + acc(Nl) + acc(t_nxh) + acc(t_nxl) + acc(ph_t) + acc(pl_t)
        w_ct = acc(D) + acc(rmap_t) + [out_rm, scale2_i]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 25):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        plan = (grid, rt, cbs, r_ct, w_ct, cfg, str(KDIR / "reader.cpp"), str(KDIR / "writer.cpp"), str(KDIR / "compute.cpp"))
        _D2_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, cfg, r_src, w_src, c_src = plan

    r_cr = [Ch.buffer_address(), Cl.buffer_address(), Nh.buffer_address(), Nl.buffer_address(),
            t_nxh.buffer_address(), t_nxl.buffer_address(), ph_t.buffer_address(), pl_t.buffer_address(),
            RT, OT, NBT, tb, has_prior]
    reader = ttnn.KernelDescriptor(
        kernel_source=r_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rt, common_runtime_args=r_cr, config=_READER_CFG,
    )
    w_cr = [D.buffer_address(), rmap_t.buffer_address(), RT, OT, NBT, tb, Op * 4]
    writer = ttnn.KernelDescriptor(
        kernel_source=w_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=rt, common_runtime_args=w_cr, config=_WRITER_CFG,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=c_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=[], runtime_args=rt, common_runtime_args=[RT, NBT, tb, has_prior], config=cfg,
    )

    io = [Ch, Cl, Nh, Nl, t_nxh, t_nxl, ph_t, pl_t, rmap_t, D]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return D


def shift_combine(c, s, tU, tV, Kp=None):
    """Fused A[r, k] = c[r, k] * tU[r % nb, k] + s[r, k] * tV[r % nb, k], zero-padded to [rows, Kp]."""
    dev = c.device()
    rows, K = int(c.shape[0]), int(c.shape[1])
    nb = int(tU.shape[0])
    Kp = K if Kp is None else int(Kp)
    assert rows % nb == 0 and nb % 32 == 0 and K % 32 == 0 and Kp % 32 == 0 and Kp >= K
    RT, KT, KPT, NBT = rows // 32, K // 32, Kp // 32, nb // 32
    units = RT * KPT

    A = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, Kp]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    g = dev.compute_with_storage_grid_size()
    pkey = (int(g.x), int(g.y), units)
    plan = _SC_PLAN_CACHE.get(pkey)
    if plan is None:
        grid, rt = _build_grid_rt(g, units)
        cbs = [
            _make_cb(grid, 0, ttnn.float32, 4096, 2),
            _make_cb(grid, 1, ttnn.float32, 4096, 2),
            _make_cb(grid, 2, ttnn.float32, 4096, 2),
            _make_cb(grid, 3, ttnn.float32, 4096, 2),
            _make_cb(grid, 16, ttnn.float32, 4096, 2),
        ]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(c) + acc(s) + acc(tU) + acc(tV)
        w_ct = acc(A)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 1, 2, 3):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        plan = (grid, rt, cbs, r_ct, w_ct, cfg, str(SCDIR / "reader.cpp"), str(SCDIR / "writer.cpp"), str(SCDIR / "compute.cpp"))
        _SC_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, cfg, r_src, w_src, c_src = plan

    reader = ttnn.KernelDescriptor(
        kernel_source=r_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rt,
        common_runtime_args=[c.buffer_address(), s.buffer_address(), tU.buffer_address(), tV.buffer_address(), KT, KPT, NBT],
        config=_READER_CFG,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=w_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=rt, common_runtime_args=[A.buffer_address()],
        config=_WRITER_CFG,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=c_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=[], runtime_args=rt, common_runtime_args=[KT, KPT], config=cfg,
    )

    ttnn.generic_op([c, s, tU, tV, A], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return A


def shift_turn_combine(t_x_bcast, t_y_bcast, tU, tV, t_params, rows: int, Kp: int | None = None):
    """Fused exact-in-turns phase shift + combine into zero-padded [rows, Kp] fp32 TILE tensor.

    Replaces the 14 ttnn ops of Resident._turn() + shift_combine() with a single generic_op:
      t_x_bcast, t_y_bcast: [32, K] fp32 TILE (all 32 rows equal to x[k], y[k])
      tU, tV:               [nb, K] fp32 TILE
      t_params:             [RT, 128] fp32 ROW_MAJOR (per row-tile rt: a[32], b[32], da[32], db[32])
    """
    dev = tU.device()
    nb, K = int(tU.shape[0]), int(tU.shape[1])
    Kp = K if Kp is None else int(Kp)
    assert rows % nb == 0 and nb % 32 == 0 and K % 32 == 0 and Kp % 32 == 0 and Kp >= K
    RT, KT, KPT, NBT = rows // 32, K // 32, Kp // 32, nb // 32
    assert int(t_params.shape[0]) == RT and int(t_params.shape[1]) == 128

    g = dev.compute_with_storage_grid_size()
    ncores = int(g.x) * int(g.y)
    # Pick largest rt_blk <= 16 (<= 256 KB cb_par) that keeps all cores saturated across (rg, kt) units.
    rt_blk = min(16, RT)
    while rt_blk > 1 and ((-(-RT // rt_blk)) * KPT < ncores * 2):
        rt_blk = (rt_blk + 1) // 2
    nrg = -(-RT // rt_blk)
    units = nrg * KPT

    A = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, Kp]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    pkey = (int(g.x), int(g.y), units, rt_blk)
    plan = _STC_PLAN_CACHE.get(pkey)
    if plan is None:
        grid, rt = _build_grid_rt(g, units)
        cbs = [
            _make_cb(grid, 0, ttnn.float32, 4096, 4),
            _make_cb(grid, 1, ttnn.float32, 4096, 4),
            _make_cb(grid, 2, ttnn.float32, 4096, 4 * rt_blk),
            _make_cb(grid, 3, ttnn.float32, 512, rt_blk),
            _make_cb(grid, 16, ttnn.float32, 4096, 4),
            _make_cb(grid, 17, ttnn.float32, 4096, 1),
        ]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(t_x_bcast) + acc(t_y_bcast) + acc(tU) + acc(tV) + acc(t_params)
        w_ct = acc(A)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 1, 2):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        plan = (grid, rt, cbs, r_ct, w_ct, cfg, str(STCDIR / "reader.cpp"), str(STCDIR / "writer.cpp"), str(STCDIR / "compute.cpp"))
        _STC_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, cfg, r_src, w_src, c_src = plan

    reader = ttnn.KernelDescriptor(
        kernel_source=r_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rt,
        common_runtime_args=[
            t_x_bcast.buffer_address(), t_y_bcast.buffer_address(),
            tU.buffer_address(), tV.buffer_address(), t_params.buffer_address(),
            RT, KT, KPT, NBT, rt_blk,
        ],
        config=_READER_CFG,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=w_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=rt,
        common_runtime_args=[A.buffer_address(), RT, KPT, rt_blk, KT],
        config=_WRITER_CFG,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=c_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=[], runtime_args=rt,
        common_runtime_args=[RT, KT, KPT, NBT, rt_blk],
        config=cfg,
    )

    ttnn.generic_op([t_x_bcast, t_y_bcast, tU, tV, t_params, A], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return A


def shift_turn_combine_reim(t_x_half, t_y_half, tU, t_params, rows: int, W: int, t_s=None, Kp: int | None = None):
    """Fused exact-in-turns shift + combine reading ONLY U [nb, K] (no V upload!) and computing cos/sin ONCE per (re, im) pair.

    t_x_half, t_y_half: [32, K/2] fp32 TILE (all 32 rows equal to x[p], y[p] in NC*W layout)
    tU:                 [nb, K] fp32 TILE (per chunk of W: wr[0..W), wi[W..2W))
    t_params:           [RT, 128] fp32 ROW_MAJOR (per row-tile rt: a[32], b[32], da[32], db[32])
    t_s (optional):     [KT, 32] fp32 ROW_MAJOR column-balance scale vector s[K]
    """
    dev = tU.device()
    nb, K = int(tU.shape[0]), int(tU.shape[1])
    Kp = K if Kp is None else int(Kp)
    assert rows % nb == 0 and nb % 32 == 0 and K % 64 == 0 and Kp % 32 == 0 and Kp >= K and W % 32 == 0
    RT, KT, KPT, WT, NBT = rows // 32, K // 32, Kp // 32, W // 32, nb // 32
    KT_HALF = KT // 2
    Q_TOT = KT_HALF + (KPT - KT)
    has_s = 1 if t_s is not None else 0
    s_t = t_s if has_s else t_params

    g = dev.compute_with_storage_grid_size()
    ncores = int(g.x) * int(g.y)
    rt_blk = min(16, RT)
    while rt_blk > 1 and ((-(-RT // rt_blk)) * Q_TOT < ncores * 2):
        rt_blk = (rt_blk + 1) // 2
    nrg = -(-RT // rt_blk)
    units = nrg * Q_TOT

    A = ttnn.allocate_tensor_on_device(
        ttnn.Shape([rows, Kp]), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )

    pkey = (int(g.x), int(g.y), units, rt_blk, has_s)
    plan = _STCR_PLAN_CACHE.get(pkey)
    if plan is None:
        grid, rt = _build_grid_rt(g, units)
        cbs = [
            _make_cb(grid, 0, ttnn.float32, 4096, 4),
            _make_cb(grid, 1, ttnn.float32, 4096, 4),
            _make_cb(grid, 2, ttnn.float32, 4096, 4 * rt_blk),
            _make_cb(grid, 3, ttnn.float32, 512, rt_blk),
            _make_cb(grid, 4, ttnn.float32, 4096, 4),
            _make_cb(grid, 5, ttnn.float32, 256, 1),
            _make_cb(grid, 16, ttnn.float32, 4096, 4),
            _make_cb(grid, 17, ttnn.float32, 4096, 1),
            _make_cb(grid, 24, ttnn.float32, 4096, 2),
        ]
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        r_ct = acc(t_x_half) + acc(t_y_half) + acc(tU) + acc(t_params) + acc(s_t)
        w_ct = acc(A)
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 1, 2, 4, 24):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        plan = (grid, rt, cbs, r_ct, w_ct, cfg, str(STCRDIR / "reader.cpp"), str(STCRDIR / "writer.cpp"), str(STCRDIR / "compute.cpp"))
        _STCR_PLAN_CACHE[pkey] = plan
    grid, rt, cbs, r_ct, w_ct, cfg, r_src, w_src, c_src = plan

    reader = ttnn.KernelDescriptor(
        kernel_source=r_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rt,
        common_runtime_args=[
            t_x_half.buffer_address(), t_y_half.buffer_address(),
            tU.buffer_address(), t_params.buffer_address(), s_t.buffer_address(),
            RT, KT, KPT, WT, NBT, rt_blk, has_s,
        ],
        config=_READER_CFG,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=w_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=rt,
        common_runtime_args=[A.buffer_address(), RT, KT, KPT, WT, rt_blk],
        config=_WRITER_CFG,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=c_src, source_type=_FPATH, core_ranges=grid,
        compile_time_args=[], runtime_args=rt,
        common_runtime_args=[RT, KT, KPT, NBT, rt_blk, has_s],
        config=cfg,
    )

    ttnn.generic_op([t_x_half, t_y_half, tU, t_params, s_t, A], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return A
