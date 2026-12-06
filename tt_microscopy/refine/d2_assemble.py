"""Fused d2 assembly kernel: replaces the ~34 elementwise ttnn ops in Resident.d2()
(TwoSum(0.5*Nh, nxh) + 0.5*Nl + nxl + optional TwoSum(prior) + _rep + TwoSum(sh, -Ch) + lo - Cl)
with a single Tensix generic_op, and optionally writes row-compacted ROW_MAJOR float32 output
directly for zero-untilize dense D2H readback.

Shape parameters (RT, OT, NBT, TB, OP_BYTES) are passed as common runtime args so the kernel
compiles at most once per (HAS_PRIOR, OUT_RM) mode regardless of batch shape."""
from __future__ import annotations

import ttnn
from tt_microscopy.primitives import core_split

_READER_SRC = r"""#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void bcast_col0_to_tile(volatile uint32_t* dst, const volatile uint32_t* src) {
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t v = src[r * 16];
        uint32_t base0 = r * 16;
        uint32_t base1 = 256 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            dst[base0 + c] = v;
            dst[base1 + c] = v;
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t v = src[512 + r * 16];
        uint32_t base2 = 512 + r * 16;
        uint32_t base3 = 768 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            dst[base2 + c] = v;
            dst[base3 + c] = v;
        }
    }
}

static inline void bcast_row0_to_tile(volatile uint32_t* dst, const volatile uint32_t* src) {
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t base0 = r * 16;
        uint32_t base1 = 256 + r * 16;
        uint32_t base2 = 512 + r * 16;
        uint32_t base3 = 768 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            uint32_t v0 = src[c];
            uint32_t v1 = src[256 + c];
            dst[base0 + c] = v0;
            dst[base2 + c] = v0;
            dst[base1 + c] = v1;
            dst[base3 + c] = v1;
        }
    }
}

void kernel_main() {
    constexpr auto ch_args = TensorAccessorArgs<0>();
    constexpr auto cl_args = TensorAccessorArgs<ch_args.next_compile_time_args_offset()>();
    constexpr auto nh_args = TensorAccessorArgs<cl_args.next_compile_time_args_offset()>();
    constexpr auto nl_args = TensorAccessorArgs<nh_args.next_compile_time_args_offset()>();
    constexpr auto nxh_args = TensorAccessorArgs<nl_args.next_compile_time_args_offset()>();
    constexpr auto nxl_args = TensorAccessorArgs<nxh_args.next_compile_time_args_offset()>();
    constexpr auto ph_args = TensorAccessorArgs<nxl_args.next_compile_time_args_offset()>();
    constexpr auto pl_args = TensorAccessorArgs<ph_args.next_compile_time_args_offset()>();
    constexpr uint32_t A0 = pl_args.next_compile_time_args_offset();
    constexpr uint32_t HAS_PRIOR = get_compile_time_arg_val(A0);

    const uint32_t ch_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t nh_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t nl_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t nxh_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t nxl_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t ph_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t pl_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t RT = get_common_arg_val<uint32_t>(8);
    const uint32_t OT = get_common_arg_val<uint32_t>(9);
    const uint32_t NBT = get_common_arg_val<uint32_t>(10);
    const uint32_t TB = get_common_arg_val<uint32_t>(11);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    constexpr uint32_t TILE_BYTES = 4096;
    const auto ch_gen = TensorAccessor(ch_args, ch_addr, TILE_BYTES);
    const auto cl_gen = TensorAccessor(cl_args, cl_addr, TILE_BYTES);
    const auto nh_gen = TensorAccessor(nh_args, nh_addr, TILE_BYTES);
    const auto nl_gen = TensorAccessor(nl_args, nl_addr, TILE_BYTES);
    const auto nxh_gen = TensorAccessor(nxh_args, nxh_addr, TILE_BYTES);
    const auto nxl_gen = TensorAccessor(nxl_args, nxl_addr, TILE_BYTES);
    const auto ph_gen = TensorAccessor(ph_args, ph_addr, TILE_BYTES);
    const auto pl_gen = TensorAccessor(pl_args, pl_addr, TILE_BYTES);

    cb_reserve_back(8, 1);
    volatile uint32_t* hp = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
    for (uint32_t i = 0; i < 1024; ++i) hp[i] = 0x3f000000u;
    cb_push_back(8, 1);

    cb_reserve_back(9, 1);
    uint32_t scratch_addr = get_write_ptr(9);
    volatile uint32_t* scratch = reinterpret_cast<volatile uint32_t*>(scratch_addr);

    const uint32_t T = RT / NBT;
    const uint32_t NTG = (T + TB - 1) / TB;

    for (uint32_t u = first; u < first + count; ++u) {
        uint32_t tg = u % NTG;
        uint32_t rem = u / NTG;
        uint32_t ot = rem % OT;
        uint32_t nbt = rem / OT;
        uint32_t t0 = tg * TB;
        uint32_t t1 = t0 + TB;
        if (t1 > T) t1 = T;

        cb_reserve_back(2, 1);
        cb_reserve_back(3, 1);
        uint32_t nh_id = nbt * OT + ot;
        noc_async_read_tile(nh_id, nh_gen, get_write_ptr(2));
        noc_async_read_tile(nh_id, nl_gen, get_write_ptr(3));

        cb_reserve_back(4, 1);
        noc_async_read_tile(nbt, nxh_gen, scratch_addr);
        noc_async_read_barrier();
        bcast_col0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(4)), scratch);
        cb_push_back(2, 1);
        cb_push_back(3, 1);
        cb_push_back(4, 1);

        cb_reserve_back(5, 1);
        noc_async_read_tile(nbt, nxl_gen, scratch_addr);
        noc_async_read_barrier();
        bcast_col0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(5)), scratch);
        cb_push_back(5, 1);

        if constexpr (HAS_PRIOR) {
            cb_reserve_back(6, 1);
            noc_async_read_tile(ot, ph_gen, scratch_addr);
            noc_async_read_barrier();
            bcast_row0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(6)), scratch);
            cb_push_back(6, 1);

            cb_reserve_back(7, 1);
            noc_async_read_tile(ot, pl_gen, scratch_addr);
            noc_async_read_barrier();
            bcast_row0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(7)), scratch);
            cb_push_back(7, 1);
        }

        for (uint32_t t = t0; t < t1; ++t) {
            uint32_t rt = t * NBT + nbt;
            uint32_t cid = rt * OT + ot;
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            noc_async_read_tile(cid, ch_gen, get_write_ptr(0));
            noc_async_read_tile(cid, cl_gen, get_write_ptr(1));
            noc_async_read_barrier();
            cb_push_back(0, 1);
            cb_push_back(1, 1);
        }
    }
}
"""

_COMPUTE_SRC = r"""#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

static inline void sfpu_twosum_4reg() {
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);
    sub_binary_tile_init();
    sub_binary_tile(2, 0, 3);
    sub_binary_tile(1, 3, 1);
    sub_binary_tile(2, 3, 3);
    sub_binary_tile(0, 3, 0);
    add_binary_tile_init();
    add_binary_tile(0, 1, 3);
}

void kernel_main() {
    constexpr uint32_t HAS_PRIOR = get_compile_time_arg_val(0);

    const uint32_t RT = get_common_arg_val<uint32_t>(0);
    const uint32_t NBT = get_common_arg_val<uint32_t>(1);
    const uint32_t TB = get_common_arg_val<uint32_t>(2);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const uint32_t T = RT / NBT;
    const uint32_t NTG = (T + TB - 1) / TB;

    init_sfpu(0, 16);
    cb_wait_front(8, 1);

    for (uint32_t u = first; u < first + count; ++u) {
        uint32_t tg = u % NTG;
        uint32_t t0 = tg * TB;
        uint32_t t1 = t0 + TB;
        if (t1 > T) t1 = T;

        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
        cb_wait_front(4, 1);
        cb_wait_front(5, 1);

        tile_regs_acquire();
        copy_tile_init(2); copy_tile(2, 0, 0);
        copy_tile_init(8); copy_tile(8, 0, 1);
        mul_binary_tile_init(); mul_binary_tile(0, 1, 0);
        copy_tile_init(4); copy_tile(4, 0, 1);
        sfpu_twosum_4reg();

        copy_tile_init(3); copy_tile(3, 0, 0);
        copy_tile_init(8); copy_tile(8, 0, 1);
        mul_binary_tile_init(); mul_binary_tile(0, 1, 0);
        add_binary_tile_init(); add_binary_tile(3, 0, 3);
        copy_tile_init(5); copy_tile(5, 0, 0);
        add_binary_tile_init(); add_binary_tile(3, 0, 3);
        tile_regs_commit();

        cb_reserve_back(24, 1);
        cb_reserve_back(25, 1);
        tile_regs_wait();
        pack_tile(2, 24);
        pack_tile(3, 25);
        tile_regs_release();
        cb_push_back(24, 1);
        cb_push_back(25, 1);

        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_pop_front(4, 1);
        cb_pop_front(5, 1);

        if constexpr (HAS_PRIOR) {
            cb_wait_front(6, 1);
            cb_wait_front(7, 1);
            cb_wait_front(24, 1);
            cb_wait_front(25, 1);

            tile_regs_acquire();
            copy_tile_init(24); copy_tile(24, 0, 0);
            copy_tile_init(6);  copy_tile(6, 0, 1);
            sfpu_twosum_4reg();
            copy_tile_init(25); copy_tile(25, 0, 0);
            add_binary_tile_init(); add_binary_tile(0, 3, 3);
            copy_tile_init(7);  copy_tile(7, 0, 0);
            add_binary_tile_init(); add_binary_tile(3, 0, 3);
            tile_regs_commit();

            cb_pop_front(24, 1);
            cb_pop_front(25, 1);
            cb_pop_front(6, 1);
            cb_pop_front(7, 1);

            cb_reserve_back(24, 1);
            cb_reserve_back(25, 1);
            tile_regs_wait();
            pack_tile(2, 24);
            pack_tile(3, 25);
            tile_regs_release();
            cb_push_back(24, 1);
            cb_push_back(25, 1);
        }

        cb_wait_front(24, 1);
        cb_wait_front(25, 1);
        for (uint32_t t = t0; t < t1; ++t) {
            cb_wait_front(0, 1);
            cb_wait_front(1, 1);

            tile_regs_acquire();
            copy_tile_init(24); copy_tile(24, 0, 0);
            copy_tile_init(0);  copy_tile(0, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 2);
            sub_binary_tile(2, 0, 3);
            add_binary_tile_init();
            add_binary_tile(1, 3, 1);
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 3);
            sub_binary_tile(0, 3, 0);
            sub_binary_tile(0, 1, 3);

            copy_tile_init(25); copy_tile(25, 0, 0);
            add_binary_tile_init(); add_binary_tile(3, 0, 3);
            copy_tile_init(1);  copy_tile(1, 0, 0);
            sub_binary_tile_init(); sub_binary_tile(3, 0, 3);
            add_binary_tile_init(); add_binary_tile(2, 3, 0);
            tile_regs_commit();

            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);

            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
        }
        cb_pop_front(24, 1);
        cb_pop_front(25, 1);
    }
    cb_pop_front(8, 1);
}
"""

_WRITER_SRC = r"""#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto rmap_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t A0 = rmap_args.next_compile_time_args_offset();
    constexpr uint32_t OUT_RM = get_compile_time_arg_val(A0);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rmap_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t RT = get_common_arg_val<uint32_t>(2);
    const uint32_t OT = get_common_arg_val<uint32_t>(3);
    const uint32_t NBT = get_common_arg_val<uint32_t>(4);
    const uint32_t TB = get_common_arg_val<uint32_t>(5);
    const uint32_t OP_BYTES = get_common_arg_val<uint32_t>(6);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const uint32_t T = RT / NBT;
    const uint32_t NTG = (T + TB - 1) / TB;

    if constexpr (OUT_RM == 0) {
        const auto out_gen = TensorAccessor(out_args, out_addr, 4096);
        for (uint32_t u = first; u < first + count; ++u) {
            uint32_t tg = u % NTG;
            uint32_t rem = u / NTG;
            uint32_t ot = rem % OT;
            uint32_t nbt = rem / OT;
            uint32_t t0 = tg * TB;
            uint32_t t1 = t0 + TB;
            if (t1 > T) t1 = T;
            for (uint32_t t = t0; t < t1; ++t) {
                uint32_t rt = t * NBT + nbt;
                cb_wait_front(16, 1);
                noc_async_write_tile(rt * OT + ot, out_gen, get_read_ptr(16));
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
        }
    } else {
        const auto out_gen = TensorAccessor(out_args, out_addr, OP_BYTES);
        const auto rmap_gen = TensorAccessor(rmap_args, rmap_addr, 128);
        cb_reserve_back(26, 1);
        uint32_t rmap_l1 = get_write_ptr(26);
        volatile int32_t* rmap = reinterpret_cast<volatile int32_t*>(rmap_l1);
        cb_reserve_back(27, 1);
        uint32_t row_l1 = get_write_ptr(27);
        volatile uint32_t* row_buf = reinterpret_cast<volatile uint32_t*>(row_l1);

        for (uint32_t u = first; u < first + count; ++u) {
            uint32_t tg = u % NTG;
            uint32_t rem = u / NTG;
            uint32_t ot = rem % OT;
            uint32_t nbt = rem / OT;
            uint32_t t0 = tg * TB;
            uint32_t t1 = t0 + TB;
            if (t1 > T) t1 = T;
            uint32_t col_byte_off = ot * 128;

            for (uint32_t t = t0; t < t1; ++t) {
                uint32_t rt = t * NBT + nbt;
                noc_async_read_page(rt, rmap_gen, rmap_l1);
                cb_wait_front(16, 1);
                noc_async_read_barrier();
                const volatile uint32_t* tile = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(16));

                for (uint32_t lr = 0; lr < 32; ++lr) {
                    int32_t dst_r = rmap[lr];
                    if (dst_r < 0) continue;
                    uint32_t f_left = (lr < 16) ? (lr * 16) : (512 + (lr - 16) * 16);
                    uint32_t f_right = f_left + 256;
                    uint32_t dst_off = (lr & 1) ? 32 : 0;
                    volatile uint32_t* rb = row_buf + dst_off;
                    for (uint32_t c = 0; c < 16; ++c) rb[c] = tile[f_left + c];
                    for (uint32_t c = 0; c < 16; ++c) rb[16 + c] = tile[f_right + c];
                    uint64_t dst_noc = out_gen.get_noc_addr((uint32_t)dst_r, col_byte_off);
                    noc_async_write(row_l1 + dst_off * 4, dst_noc, 128);
                    noc_async_writes_flushed();
                }
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
        }
    }
}
"""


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
        cbs.append(cb(27, ttnn.float32, 256, 1))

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
    src = ttnn.KernelDescriptor.SourceType.SOURCE_CODE

    r_ct = (acc(Ch) + acc(Cl) + acc(Nh) + acc(Nl) + acc(t_nxh) + acc(t_nxl)
            + acc(ph_t) + acc(pl_t) + [has_prior])
    r_cr = [Ch.buffer_address(), Cl.buffer_address(), Nh.buffer_address(), Nl.buffer_address(),
            t_nxh.buffer_address(), t_nxl.buffer_address(), ph_t.buffer_address(), pl_t.buffer_address(),
            RT, OT, NBT, tb]
    reader = ttnn.KernelDescriptor(
        kernel_source=_READER_SRC, source_type=src, core_ranges=grid,
        compile_time_args=r_ct, runtime_args=rt, common_runtime_args=r_cr,
        config=ttnn.ReaderConfigDescriptor(),
    )

    w_ct = acc(D) + acc(rmap_t) + [out_rm]
    w_cr = [D.buffer_address(), rmap_t.buffer_address(), RT, OT, NBT, tb, Op * 4]
    writer = ttnn.KernelDescriptor(
        kernel_source=_WRITER_SRC, source_type=src, core_ranges=grid,
        compile_time_args=w_ct, runtime_args=rt, common_runtime_args=w_cr,
        config=ttnn.WriterConfigDescriptor(),
    )

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 25):
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=_COMPUTE_SRC, source_type=src, core_ranges=grid,
        compile_time_args=[has_prior], runtime_args=rt, common_runtime_args=[RT, NBT, tb], config=cfg,
    )

    io = [Ch, Cl, Nh, Nl, t_nxh, t_nxl, ph_t, pl_t, rmap_t, D]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
    return D
