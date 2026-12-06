"""Fused d2 assembly kernel: replaces the ~34 elementwise ttnn ops in Resident.d2()
(TwoSum(0.5*Nh, nxh) + 0.5*Nl + nxl + optional TwoSum(prior) + _rep + TwoSum(sh, -Ch) + lo - Cl)
with a single Tensix generic_op, and optionally writes row-compacted ROW_MAJOR float32 output
directly for zero-untilize dense D2H readback.

Shape parameters (RT, OT, NBT, TB, HAS_PRIOR, OP_BYTES) are passed as common runtime args and
kernel sources live on disk (FILE_PATH) so tt-metal caches compiled binaries persistently."""
from __future__ import annotations

from pathlib import Path

import ttnn
from tt_microscopy.primitives import core_split

KDIR = Path(__file__).resolve().parent / "kernels" / "d2_assemble"


def d2_assemble(Ch, Cl, Nh, Nl, t_nxh, t_nxl, t_ph=None, t_pl=None, row_map_t=None, R_out=0):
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

    _, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, units, 0)

    def cb(i, dt, page, depth):
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)
        return ttnn.CBDescriptor(total_size=depth * page, core_ranges=grid, format_descriptors=[fmt])

    cbs = [
        cb(0, ttnn.float32, 4096, 2),
        cb(1, ttnn.float32, 4096, 2),
        cb(2, ttnn.float32, 4096, 2),
        cb(3, ttnn.float32, 4096, 2),
        cb(4, ttnn.float32, 4096, 2),
        cb(5, ttnn.float32, 4096, 2),
        cb(6, ttnn.float32, 4096, 2),
        cb(7, ttnn.float32, 4096, 2),
        cb(8, ttnn.float32, 4096, 1),
        cb(9, ttnn.float32, 4096, 1),
        cb(16, ttnn.float32, 4096, 2),
        cb(24, ttnn.float32, 4096, 1),
        cb(25, ttnn.float32, 4096, 1),
    ]
    if out_rm:
        cbs.append(cb(26, ttnn.int32, 128, 1))
        cbs.append(cb(27, ttnn.float32, 4096, 1))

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
    fpath = ttnn.KernelDescriptor.SourceType.FILE_PATH

    r_ct = acc(Ch) + acc(Cl) + acc(Nh) + acc(Nl) + acc(t_nxh) + acc(t_nxl) + acc(ph_t) + acc(pl_t)
    r_cr = [Ch.buffer_address(), Cl.buffer_address(), Nh.buffer_address(), Nl.buffer_address(),
            t_nxh.buffer_address(), t_nxl.buffer_address(), ph_t.buffer_address(), pl_t.buffer_address(),
            RT, OT, NBT, tb, has_prior]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "reader.cpp"), source_type=fpath, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rt, common_runtime_args=r_cr,
        config=ttnn.ReaderConfigDescriptor(),
    )

    w_ct = acc(D) + acc(rmap_t) + [out_rm]
    w_cr = [D.buffer_address(), rmap_t.buffer_address(), RT, OT, NBT, tb, Op * 4]
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "writer.cpp"), source_type=fpath, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=rt, common_runtime_args=w_cr,
        config=ttnn.WriterConfigDescriptor(),
    )

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 25):
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "compute.cpp"), source_type=fpath, core_ranges=grid,
        compile_time_args=[], runtime_args=rt, common_runtime_args=[RT, NBT, tb, has_prior], config=cfg,
    )

    io = [Ch, Cl, Nh, Nl, t_nxh, t_nxl, ph_t, pl_t, rmap_t, D]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return D
