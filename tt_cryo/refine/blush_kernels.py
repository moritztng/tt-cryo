"""Custom TT-Metal kernels for high-throughput Blush 3D U-Net on Blackhole."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Stage 2: 3D im2col -> TILE_LAYOUT (for s in {2, 4}) + 1-pass InstanceNorm+SiLU (for s in {2, 4, 8})
# ---------------------------------------------------------------------------

_IM2COL_3D_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    const uint32_t in_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t s          = get_common_arg_val<uint32_t>(1);
    const uint32_t shift      = get_common_arg_val<uint32_t>(2);
    const uint32_t ct_cnt     = get_common_arg_val<uint32_t>(3);
    const uint32_t row_bytes  = get_common_arg_val<uint32_t>(4);
    const uint32_t nvox       = get_common_arg_val<uint32_t>(5);
    const uint32_t mt_per_blk = get_common_arg_val<uint32_t>(6);
    const uint32_t u_start    = get_arg_val<uint32_t>(0);
    const uint32_t u_count    = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_rm = 0;
    const auto s_in = TensorAccessor(in_args, in_addr, row_bytes);
    const uint32_t mask = s - 1;
    const uint32_t sh2 = shift + shift;
    const uint32_t sh3 = sh2 + shift;
    const uint32_t row_u32 = row_bytes >> 2;

    for (uint32_t i = 0; i < u_count; ++i) {
        const uint32_t u = u_start + i;
        const uint32_t mt = u / 27;
        const uint32_t kp = u - mt * 27;
        const int32_t kd = (int32_t)(kp / 9) - 1;
        const uint32_t rem9 = kp - (uint32_t)(kd + 1) * 9;
        const int32_t kh = (int32_t)(rem9 / 3) - 1;
        const int32_t kw = (int32_t)(rem9 - (uint32_t)(kh + 1) * 3) - 1;

        const uint32_t bi = mt / mt_per_blk;
        const uint32_t v_base = (mt - bi * mt_per_blk) << 5;
        const uint32_t bi_base = bi << sh3;

        cb_reserve_back(cb_rm, ct_cnt);
        const uint32_t dst_base = get_write_ptr(cb_rm);

        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t dst_row = dst_base + r * row_bytes;
            const uint32_t v = v_base + r;
            if (v >= nvox) {
                uint32_t* p = reinterpret_cast<uint32_t*>(dst_row);
                for (uint32_t j = 0; j < row_u32; ++j) p[j] = 0;
                continue;
            }
            const int32_t d = (int32_t)(v >> sh2) + kd;
            const int32_t h = (int32_t)((v >> shift) & mask) + kh;
            const int32_t w = (int32_t)(v & mask) + kw;
            if ((uint32_t)d < s && (uint32_t)h < s && (uint32_t)w < s) {
                const uint32_t pid = bi_base | ((uint32_t)d << sh2) | ((uint32_t)h << shift) | (uint32_t)w;
                noc_async_read_page(pid, s_in, dst_row);
            } else {
                uint32_t* p = reinterpret_cast<uint32_t*>(dst_row);
                for (uint32_t j = 0; j < row_u32; ++j) p[j] = 0;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_rm, ct_cnt);
    }
}
"""

_IM2COL_3D_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"

void kernel_main() {
    const uint32_t ct_cnt  = get_common_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_rm = 0, cb_tile = 16;

    compute_kernel_hw_startup(cb_rm, cb_tile);
    tilize_init(cb_rm, ct_cnt, cb_tile);
    for (uint32_t i = 0; i < u_count; ++i) {
        cb_wait_front(cb_rm, ct_cnt);
        cb_reserve_back(cb_tile, ct_cnt);
        tilize_block(cb_rm, ct_cnt, cb_tile);
        cb_pop_front(cb_rm, ct_cnt);
        cb_push_back(cb_tile, ct_cnt);
    }
    tilize_uninit(cb_rm, cb_tile);
}
"""

_IM2COL_3D_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ct_cnt   = get_common_arg_val<uint32_t>(1);
    const uint32_t u_start  = get_arg_val<uint32_t>(0);
    const uint32_t u_count  = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_tile = 16;
    const uint32_t tb = get_tile_size(cb_tile);
    const auto s_out = TensorAccessor(out_args, out_addr, tb);
    const uint32_t kt = 27 * ct_cnt;

    for (uint32_t i = 0; i < u_count; ++i) {
        const uint32_t u = u_start + i;
        const uint32_t mt = u / 27;
        const uint32_t kp = u - mt * 27;
        const uint32_t base_tile = mt * kt + kp * ct_cnt;
        cb_wait_front(cb_tile, ct_cnt);
        const uint32_t rd = get_read_ptr(cb_tile);
        for (uint32_t ct = 0; ct < ct_cnt; ++ct) {
            noc_async_write_tile(base_tile + ct, s_out, rd + ct * tb);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_tile, ct_cnt);
    }
}
"""

_INORM_SMALL_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const uint32_t y_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr     = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t ct_cnt     = get_common_arg_val<uint32_t>(3);
    const uint32_t t_per_blk  = get_common_arg_val<uint32_t>(4);
    const uint32_t inv_n_bits = get_common_arg_val<uint32_t>(5);
    const uint32_t eps_bits   = get_common_arg_val<uint32_t>(6);
    const uint32_t grp_start  = get_arg_val<uint32_t>(0);
    const uint32_t grp_count  = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_y = 0, cb_ones = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5, cb_zero = 6;
    const uint32_t tb_bf = get_tile_size(cb_y);
    const uint32_t tb_f32 = get_tile_size(cb_g);
    const auto sy = TensorAccessor(y_args, y_addr, tb_bf);
    const auto sg = TensorAccessor(g_args, g_addr, tb_f32);
    const auto sb = TensorAccessor(b_args, b_addr, tb_f32);

    cb_reserve_back(cb_ones, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0x3F803F80u; }
    cb_push_back(cb_ones, 1);

    cb_reserve_back(cb_zero, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_zero)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0u; }
    cb_push_back(cb_zero, 1);

    cb_reserve_back(cb_invn, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_invn)); for (uint32_t i = 0; i < 1024; ++i) p[i] = inv_n_bits; }
    cb_push_back(cb_invn, 1);

    cb_reserve_back(cb_eps, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_eps)); for (uint32_t i = 0; i < 1024; ++i) p[i] = eps_bits; }
    cb_push_back(cb_eps, 1);

    for (uint32_t i = 0; i < grp_count; ++i) {
        const uint32_t grp = grp_start + i;
        const uint32_t bi = grp / ct_cnt;
        const uint32_t ct = grp - bi * ct_cnt;

        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_b, 1);
        noc_async_read_tile(ct, sg, get_write_ptr(cb_g));
        noc_async_read_tile(ct, sb, get_write_ptr(cb_b));

        cb_reserve_back(cb_y, t_per_blk);
        const uint32_t y_dst = get_write_ptr(cb_y);
        const uint32_t base_mt = bi * t_per_blk;
        for (uint32_t t = 0; t < t_per_blk; ++t) {
            noc_async_read_tile((base_mt + t) * ct_cnt + ct, sy, y_dst + t * tb_bf);
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, 1);
        cb_push_back(cb_b, 1);
        cb_push_back(cb_y, t_per_blk);
    }
}
"""

_INORM_SMALL_COMPUTE_RM_SRC = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/untilize.h"

void kernel_main() {
    const uint32_t t_per_blk = get_common_arg_val<uint32_t>(0);
    const uint32_t grp_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_y = 0, cb_ones = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5, cb_zero = 6;
    constexpr uint32_t cb_y2 = 7, cb_scale = 8, cb_ebias = 9, cb_bf = 10, cb_act = 11, cb_rm = 16;

    compute_kernel_hw_startup(cb_y, cb_act);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_invn, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t gi = 0; gi < grp_count; ++gi) {
        cb_wait_front(cb_g, 1);
        cb_wait_front(cb_b, 1);
        cb_wait_front(cb_y, t_per_blk);

        // 1. y^2 -> cb_y2 (fp32)
        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_y2);
        mul_tiles_init(cb_y, cb_y);
        cb_reserve_back(cb_y2, t_per_blk);
        uint32_t done = 0;
        while (done < t_per_blk) {
            const uint32_t blk = (t_per_blk - done) < 4 ? (t_per_blk - done) : 4;
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) mul_tiles(cb_y, cb_y, done + i, done + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_y2);
            tile_regs_release();
            done += blk;
        }
        cb_push_back(cb_y2, t_per_blk);
        cb_wait_front(cb_y2, t_per_blk);

        // 2. Reduce sum(y), sum(y^2) in fp32
        tile_regs_acquire();
        reconfig_data_format(cb_y, cb_ones);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y, cb_ones, cb_scale);
        for (uint32_t t = 0; t < t_per_blk; ++t) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y, cb_ones, t, 0, 0);
        reduce_uninit<true>();

        reconfig_data_format(cb_y2, cb_ones);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2, cb_ones, cb_scale);
        for (uint32_t t = 0; t < t_per_blk; ++t) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2, cb_ones, t, 0, 1);
        reduce_uninit<true>();
        cb_pop_front(cb_y2, t_per_blk);

        // 3. Finalize scale, ebias in fp32 SFPU
        reconfig_data_format_srca(cb_invn);
        copy_tile_to_dst_init_short(cb_invn);
        copy_tile(cb_invn, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        mul_binary_tile(0, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        copy_tile(cb_eps, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        rsqrt_tile_init();
        rsqrt_tile(1);
        copy_tile(cb_g, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        mul_binary_tile(0, 1, 2);
        copy_tile(cb_b, 0, 3);
        sub_binary_tile_init();
        sub_binary_tile(3, 2, 2);

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scale);
        cb_reserve_back(cb_scale, 1);
        cb_reserve_back(cb_ebias, 1);
        pack_tile(1, cb_scale);
        pack_tile(2, cb_ebias);
        tile_regs_release();
        cb_push_back(cb_scale, 1);
        cb_push_back(cb_ebias, 1);
        cb_pop_front(cb_g, 1);
        cb_pop_front(cb_b, 1);

        // 4. Broadcast ebias -> cb_bf, compute all t_per_blk aff_silu tiles into cb_act, then single untilize loop
        cb_wait_front(cb_scale, 1);
        cb_wait_front(cb_ebias, 1);
        reconfig_data_format(cb_zero, cb_ebias);
        pack_reconfig_data_format(cb_bf);
        cb_reserve_back(cb_bf, 1);
        tile_regs_acquire();
        add_bcast_rows_init_short(cb_zero, cb_ebias);
        add_tiles_bcast_rows(cb_zero, cb_ebias, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_bf);
        tile_regs_release();
        cb_push_back(cb_bf, 1);
        cb_wait_front(cb_bf, 1);

        reconfig_data_format(cb_y, cb_scale);
        pack_reconfig_data_format(cb_act);
        cb_reserve_back(cb_act, t_per_blk);
        done = 0;
        while (done < t_per_blk) {
            const uint32_t blk = (t_per_blk - done) < 4 ? (t_per_blk - done) : 4;
            tile_regs_acquire();
            mul_bcast_rows_init_short(cb_y, cb_scale);
            for (uint32_t i = 0; i < blk; ++i) mul_tiles_bcast_rows(cb_y, cb_scale, done + i, 0, i);
            add_tiles_init(cb_zero, cb_bf, true);
            for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_zero, cb_bf, 0, 0, i);
            silu_tile_init();
            for (uint32_t i = 0; i < blk; ++i) silu_tile(i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_act);
            tile_regs_release();
            done += blk;
        }
        cb_push_back(cb_act, t_per_blk);
        cb_wait_front(cb_act, t_per_blk);

        reconfig_data_format_srca(cb_act);
        pack_reconfig_data_format(cb_rm);
        untilize_init(cb_act);
        for (uint32_t t = 0; t < t_per_blk; ++t) {
            cb_reserve_back(cb_rm, 1);
            untilize_block(cb_act, 1, cb_rm);
            cb_pop_front(cb_act, 1);
            cb_push_back(cb_rm, 1);
        }
        untilize_uninit(cb_act);

        cb_pop_front(cb_y, t_per_blk);
        cb_pop_front(cb_bf, 1);
        cb_pop_front(cb_scale, 1);
        cb_pop_front(cb_ebias, 1);
    }

    cb_pop_front(cb_ones, 1);
    cb_pop_front(cb_zero, 1);
    cb_pop_front(cb_invn, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_INORM_SMALL_COMPUTE_TILE_SRC = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"

void kernel_main() {
    const uint32_t t_per_blk = get_common_arg_val<uint32_t>(0);
    const uint32_t grp_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_y = 0, cb_ones = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5, cb_zero = 6;
    constexpr uint32_t cb_y2 = 7, cb_scale = 8, cb_ebias = 9, cb_bf = 10, cb_out = 16;

    compute_kernel_hw_startup(cb_y, cb_out);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_invn, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t gi = 0; gi < grp_count; ++gi) {
        cb_wait_front(cb_g, 1);
        cb_wait_front(cb_b, 1);
        cb_wait_front(cb_y, t_per_blk);

        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_y2);
        mul_tiles_init(cb_y, cb_y);
        cb_reserve_back(cb_y2, t_per_blk);
        uint32_t done = 0;
        while (done < t_per_blk) {
            const uint32_t blk = (t_per_blk - done) < 4 ? (t_per_blk - done) : 4;
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) mul_tiles(cb_y, cb_y, done + i, done + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_y2);
            tile_regs_release();
            done += blk;
        }
        cb_push_back(cb_y2, t_per_blk);
        cb_wait_front(cb_y2, t_per_blk);

        tile_regs_acquire();
        reconfig_data_format(cb_y, cb_ones);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y, cb_ones, cb_scale);
        for (uint32_t t = 0; t < t_per_blk; ++t) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y, cb_ones, t, 0, 0);
        reduce_uninit<true>();

        reconfig_data_format(cb_y2, cb_ones);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2, cb_ones, cb_scale);
        for (uint32_t t = 0; t < t_per_blk; ++t) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2, cb_ones, t, 0, 1);
        reduce_uninit<true>();
        cb_pop_front(cb_y2, t_per_blk);

        reconfig_data_format_srca(cb_invn);
        copy_tile_to_dst_init_short(cb_invn);
        copy_tile(cb_invn, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        mul_binary_tile(1, 2, 1);
        mul_binary_tile(0, 0, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 1);
        copy_tile(cb_eps, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        rsqrt_tile_init();
        rsqrt_tile(1);
        copy_tile(cb_g, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        mul_binary_tile(0, 1, 2);
        copy_tile(cb_b, 0, 3);
        sub_binary_tile_init();
        sub_binary_tile(3, 2, 2);

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_scale);
        cb_reserve_back(cb_scale, 1);
        cb_reserve_back(cb_ebias, 1);
        pack_tile(1, cb_scale);
        pack_tile(2, cb_ebias);
        tile_regs_release();
        cb_push_back(cb_scale, 1);
        cb_push_back(cb_ebias, 1);
        cb_pop_front(cb_g, 1);
        cb_pop_front(cb_b, 1);

        cb_wait_front(cb_scale, 1);
        cb_wait_front(cb_ebias, 1);
        reconfig_data_format(cb_zero, cb_ebias);
        pack_reconfig_data_format(cb_bf);
        cb_reserve_back(cb_bf, 1);
        tile_regs_acquire();
        add_bcast_rows_init_short(cb_zero, cb_ebias);
        add_tiles_bcast_rows(cb_zero, cb_ebias, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_bf);
        tile_regs_release();
        cb_push_back(cb_bf, 1);
        cb_wait_front(cb_bf, 1);

        reconfig_data_format(cb_y, cb_scale);
        pack_reconfig_data_format(cb_out);
        done = 0;
        while (done < t_per_blk) {
            const uint32_t blk = (t_per_blk - done) < 4 ? (t_per_blk - done) : 4;
            cb_reserve_back(cb_out, blk);
            tile_regs_acquire();
            mul_bcast_rows_init_short(cb_y, cb_scale);
            for (uint32_t i = 0; i < blk; ++i) mul_tiles_bcast_rows(cb_y, cb_scale, done + i, 0, i);
            add_tiles_init(cb_zero, cb_bf, true);
            for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_zero, cb_bf, 0, 0, i);
            silu_tile_init();
            for (uint32_t i = 0; i < blk; ++i) silu_tile(i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, blk);
            done += blk;
        }

        cb_pop_front(cb_y, t_per_blk);
        cb_pop_front(cb_bf, 1);
        cb_pop_front(cb_scale, 1);
        cb_pop_front(cb_ebias, 1);
    }

    cb_pop_front(cb_ones, 1);
    cb_pop_front(cb_zero, 1);
    cb_pop_front(cb_invn, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_INORM_SMALL_WRITER_RM_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t ct_cnt    = get_common_arg_val<uint32_t>(1);
    const uint32_t t_per_blk = get_common_arg_val<uint32_t>(2);
    const uint32_t nvox      = get_common_arg_val<uint32_t>(3);
    const uint32_t row_bytes = get_common_arg_val<uint32_t>(4);
    const uint32_t grp_start = get_arg_val<uint32_t>(0);
    const uint32_t grp_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_rm = 16;
    const auto s_out = TensorAccessor(out_args, out_addr, row_bytes);
    const uint32_t valid_rows = nvox < 32 ? nvox : 32;

    for (uint32_t gi = 0; gi < grp_count; ++gi) {
        const uint32_t grp = grp_start + gi;
        const uint32_t bi = grp / ct_cnt;
        const uint32_t ct = grp - bi * ct_cnt;
        const uint32_t col_off = ct << 6;
        const uint32_t row_bi = bi * nvox;

        for (uint32_t t = 0; t < t_per_blk; ++t) {
            cb_wait_front(cb_rm, 1);
            const uint32_t rd = get_read_ptr(cb_rm);
            const uint32_t row_base = row_bi + (t << 5);
            for (uint32_t r = 0; r < valid_rows; ++r) {
                noc_async_write(rd + (r << 6), s_out.get_noc_addr(row_base + r, col_off), 64);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_rm, 1);
        }
    }
}
"""

_INORM_SMALL_WRITER_TILE_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t ct_cnt    = get_common_arg_val<uint32_t>(1);
    const uint32_t t_per_blk = get_common_arg_val<uint32_t>(2);
    const uint32_t grp_start = get_arg_val<uint32_t>(0);
    const uint32_t grp_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = 16;
    const uint32_t tb = get_tile_size(cb_out);
    const auto s_out = TensorAccessor(out_args, out_addr, tb);

    for (uint32_t gi = 0; gi < grp_count; ++gi) {
        const uint32_t grp = grp_start + gi;
        const uint32_t bi = grp / ct_cnt;
        const uint32_t ct = grp - bi * ct_cnt;
        const uint32_t base_mt = bi * t_per_blk;
        uint32_t done = 0;
        while (done < t_per_blk) {
            const uint32_t blk = (t_per_blk - done) < 4 ? (t_per_blk - done) : 4;
            cb_wait_front(cb_out, blk);
            const uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_write_tile((base_mt + done + i) * ct_cnt + ct, s_out, rd + i * tb);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, blk);
            done += blk;
        }
    }
}
"""

# ---------------------------------------------------------------------------
# Stage 3: Batched DSA+Stats (standard 3*cout AND packed16 64-ch) + G-core parallel StatsFin + Batched AffSiLU
# ---------------------------------------------------------------------------

# Each core handles a contiguous slice of row-tiles [row_start .. row_start + num_rows - 1]
# for a SINGLE (bi, ct) group `g = bi * CT + ct`, writing partial sums into row `k_in_grp` of tile `g`!
_DSA_STATS_BAT_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    const uint32_t in_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t S        = get_common_arg_val<uint32_t>(1);
    const uint32_t TR       = get_common_arg_val<uint32_t>(2); // s*s / 32
    const uint32_t CT       = get_common_arg_val<uint32_t>(3); // cout / 32
    const uint32_t bi       = get_arg_val<uint32_t>(0);
    const uint32_t ct       = get_arg_val<uint32_t>(1);
    const uint32_t r_start  = get_arg_val<uint32_t>(2); // local row-tile index in [0 .. S*TR - 1]
    const uint32_t num_rows = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3, cb_ones = 4;
    const uint32_t tb = get_tile_size(cb_mid);
    const auto s_in = TensorAccessor(in_args, in_addr, tb);
    const uint32_t CT3 = 3 * CT;
    const uint32_t blk_row_base = bi * (S * TR);

    cb_reserve_back(cb_zero, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_zero)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0u; }
    cb_push_back(cb_zero, 1);

    cb_reserve_back(cb_ones, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0x3F803F80u; }
    cb_push_back(cb_ones, 1);

    uint32_t rem = num_rows;
    uint32_t r_cur = r_start;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_reserve_back(cb_mid, blk);
        cb_reserve_back(cb_m1, blk);
        cb_reserve_back(cb_p1, blk);
        const uint32_t p_mid = get_write_ptr(cb_mid);
        const uint32_t p_m1  = get_write_ptr(cb_m1);
        const uint32_t p_p1  = get_write_ptr(cb_p1);

        for (uint32_t i = 0; i < blk; ++i) {
            const uint32_t r = r_cur + i;
            const uint32_t d = r / TR;
            const uint32_t grow = blk_row_base + r;
            noc_async_read_tile(grow * CT3 + CT + ct, s_in, p_mid + i * tb);
            if (d > 0) noc_async_read_tile((grow - TR) * CT3 + ct, s_in, p_m1 + i * tb);
            if (d + 1 < S) noc_async_read_tile((grow + TR) * CT3 + 2 * CT + ct, s_in, p_p1 + i * tb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_mid, blk);
        cb_push_back(cb_m1, blk);
        cb_push_back(cb_p1, blk);
        r_cur += blk;
        rem -= blk;
    }
}
"""

# Packed-16 variant for s=32 up[3] (out_ch=16 packed into 64 ch: 0..15=c0, 16..31=p1, 32..47=m1, 48..63=0).
# Outputs standard 32-ch tiles with cols 16..31 = 0 so it plugs straight into _DSA_STATS_BAT_COMPUTE + _STATS_FIN_BAT!
_DSA_STATS_P16_BAT_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    const uint32_t in_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t S          = get_common_arg_val<uint32_t>(1);
    const uint32_t TR         = get_common_arg_val<uint32_t>(2);
    const uint32_t out_ch_off = get_common_arg_val<uint32_t>(3); // 0 -> faces 0,2; 16 -> faces 1,3
    const uint32_t bi         = get_arg_val<uint32_t>(0);
    const uint32_t r_start    = get_arg_val<uint32_t>(2);
    const uint32_t num_rows   = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3, cb_ones = 4;
    constexpr uint32_t FACE = 512, TILE = 2048;
    const auto s_in = TensorAccessor(in_args, in_addr, TILE);
    const uint32_t blk_row_base = bi * (S * TR);
    const uint32_t dst_f0 = (out_ch_off == 16) ? FACE : 0;
    const uint32_t dst_f2 = dst_f0 + 2 * FACE;
    const uint32_t z_f0   = (out_ch_off == 16) ? 0 : FACE;
    const uint32_t z_f2   = z_f0 + 2 * FACE;

    cb_reserve_back(cb_zero, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_zero)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0u; }
    cb_push_back(cb_zero, 1);

    cb_reserve_back(cb_ones, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0x3F803F80u; }
    cb_push_back(cb_ones, 1);

    auto zero_other = [&](uint32_t base) {
        uint32_t* p1 = reinterpret_cast<uint32_t*>(base + z_f0);
        uint32_t* p3 = reinterpret_cast<uint32_t*>(base + z_f2);
        for (uint32_t j = 0; j < 128; ++j) { p1[j] = 0; p3[j] = 0; }
    };

    uint32_t rem = num_rows;
    uint32_t r_cur = r_start;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_reserve_back(cb_mid, blk);
        cb_reserve_back(cb_m1, blk);
        cb_reserve_back(cb_p1, blk);
        const uint32_t p_mid = get_write_ptr(cb_mid);
        const uint32_t p_m1  = get_write_ptr(cb_m1);
        const uint32_t p_p1  = get_write_ptr(cb_p1);

        for (uint32_t i = 0; i < blk; ++i) {
            const uint32_t r = r_cur + i;
            const uint32_t d = r / TR;
            const uint32_t grow = blk_row_base + r;
            const uint32_t d_mid = p_mid + i * TILE;
            const uint32_t d_m1  = p_m1  + i * TILE;
            const uint32_t d_p1  = p_p1  + i * TILE;

            // col0 faces 0,2 = c0 (ch 0..15)
            noc_async_read(s_in.get_noc_addr(grow * 2, 0),        d_mid + dst_f0, FACE);
            noc_async_read(s_in.get_noc_addr(grow * 2, 2 * FACE), d_mid + dst_f2, FACE);
            zero_other(d_mid);

            // col1 faces 0,2 = m1 (ch 32..47)
            if (d > 0) {
                const uint32_t gm1 = (grow - TR) * 2 + 1;
                noc_async_read(s_in.get_noc_addr(gm1, 0),        d_m1 + dst_f0, FACE);
                noc_async_read(s_in.get_noc_addr(gm1, 2 * FACE), d_m1 + dst_f2, FACE);
                zero_other(d_m1);
            }
            // col0 faces 1,3 = p1 (ch 16..31)
            if (d + 1 < S) {
                const uint32_t gp1 = (grow + TR) * 2;
                noc_async_read(s_in.get_noc_addr(gp1, FACE),     d_p1 + dst_f0, FACE);
                noc_async_read(s_in.get_noc_addr(gp1, 3 * FACE), d_p1 + dst_f2, FACE);
                zero_other(d_p1);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_mid, blk);
        cb_push_back(cb_m1, blk);
        cb_push_back(cb_p1, blk);
        r_cur += blk;
        rem -= blk;
    }
}
"""

_DSA_STATS_BAT_COMPUTE_SRC = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"

void kernel_main() {
    const uint32_t S        = get_common_arg_val<uint32_t>(0);
    const uint32_t TR       = get_common_arg_val<uint32_t>(1);
    const uint32_t r_start  = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_mid = 0, cb_m1 = 1, cb_p1 = 2, cb_zero = 3, cb_ones = 4;
    constexpr uint32_t cb_y_loc = 5, cb_y2_loc = 6, cb_acc1 = 7, cb_acc2 = 8;
    constexpr uint32_t cb_out = 16, cb_s1 = 17, cb_s2 = 18;

    binary_op_init_common(cb_mid, cb_m1, cb_out);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_ones, 1);

    uint32_t rem = num_rows;
    uint32_t r_cur = r_start;
    uint32_t chunk_cnt = 0;
    while (rem > 0) {
        const uint32_t c_rows = rem < 16 ? rem : 16;
        uint32_t done = 0;
        reconfig_data_format(cb_mid, cb_m1);
        pack_reconfig_data_format(cb_out);
        while (done < c_rows) {
            const uint32_t blk = (c_rows - done) < 4 ? (c_rows - done) : 4;
            uint8_t has_m1[4], has_p1[4];
            bool all_both = true;
            for (uint32_t i = 0; i < blk; ++i) {
                const uint32_t d = (r_cur + i) / TR;
                has_m1[i] = (d > 0);
                has_p1[i] = (d + 1 < S);
                if (!has_m1[i] || !has_p1[i]) all_both = false;
            }

            cb_wait_front(cb_mid, blk);
            cb_wait_front(cb_m1, blk);
            cb_wait_front(cb_p1, blk);
            cb_reserve_back(cb_out, blk);
            cb_reserve_back(cb_y_loc, blk);
            cb_reserve_back(cb_y2_loc, blk);

            tile_regs_acquire();
            if (all_both) {
                add_tiles_init(cb_mid, cb_m1, false);
                for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_mid, cb_m1, i, i, i);
                add_tiles_init(cb_p1, cb_zero, true);
                for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_p1, cb_zero, i, 0, i);
            } else {
                for (uint32_t i = 0; i < blk; ++i) {
                    if (has_m1[i]) {
                        add_tiles_init(cb_mid, cb_m1, false);
                        add_tiles(cb_mid, cb_m1, i, i, i);
                    } else {
                        add_tiles_init(cb_mid, cb_zero, false);
                        add_tiles(cb_mid, cb_zero, i, 0, i);
                    }
                    if (has_p1[i]) {
                        add_tiles_init(cb_p1, cb_zero, true);
                        add_tiles(cb_p1, cb_zero, i, 0, i);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_out);
                pack_tile(i, cb_y_loc);
            }
            tile_regs_release();

            cb_pop_front(cb_mid, blk);
            cb_pop_front(cb_m1, blk);
            cb_pop_front(cb_p1, blk);
            cb_push_back(cb_out, blk);
            cb_push_back(cb_y_loc, blk);

            cb_wait_front(cb_y_loc, done + blk);
            tile_regs_acquire();
            mul_tiles_init(cb_y_loc, cb_y_loc);
            for (uint32_t i = 0; i < blk; ++i) mul_tiles(cb_y_loc, cb_y_loc, done + i, done + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_y2_loc);
            tile_regs_release();
            cb_push_back(cb_y2_loc, blk);

            done += blk;
            r_cur += blk;
        }

        // Reduce this 16-tile chunk into 1 fp32 tile each in cb_acc1 / cb_acc2
        cb_wait_front(cb_y_loc, c_rows);
        cb_wait_front(cb_y2_loc, c_rows);
        cb_reserve_back(cb_acc1, 1);
        cb_reserve_back(cb_acc2, 1);
        pack_reconfig_data_format(cb_acc1);

        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y_loc, cb_ones, cb_acc1);
        for (uint32_t t = 0; t < c_rows; ++t) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y_loc, cb_ones, t, 0, 0);
        reduce_uninit<true>();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2_loc, cb_ones, cb_acc2);
        for (uint32_t t = 0; t < c_rows; ++t) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_y2_loc, cb_ones, t, 0, 1);
        reduce_uninit<true>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_acc1);
        pack_tile(1, cb_acc2);
        tile_regs_release();

        cb_pop_front(cb_y_loc, c_rows);
        cb_pop_front(cb_y2_loc, c_rows);
        cb_push_back(cb_acc1, 1);
        cb_push_back(cb_acc2, 1);
        chunk_cnt++;
        rem -= c_rows;
    }

    // Final sum of chunk_cnt (<= 8) fp32 tiles -> cb_s1 / cb_s2
    cb_wait_front(cb_acc1, chunk_cnt);
    cb_wait_front(cb_acc2, chunk_cnt);
    cb_reserve_back(cb_s1, 1);
    cb_reserve_back(cb_s2, 1);
    reconfig_data_format(cb_acc1, cb_zero);
    pack_reconfig_data_format(cb_s1);

    tile_regs_acquire();
    add_tiles_init(cb_acc1, cb_zero, false);
    add_tiles(cb_acc1, cb_zero, 0, 0, 0);
    if (chunk_cnt > 1) {
        add_tiles_init(cb_acc1, cb_zero, true);
        for (uint32_t c = 1; c < chunk_cnt; ++c) add_tiles(cb_acc1, cb_zero, c, 0, 0);
    }
    add_tiles_init(cb_acc2, cb_zero, false);
    add_tiles(cb_acc2, cb_zero, 0, 0, 1);
    if (chunk_cnt > 1) {
        add_tiles_init(cb_acc2, cb_zero, true);
        for (uint32_t c = 1; c < chunk_cnt; ++c) add_tiles(cb_acc2, cb_zero, c, 0, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s1);
    pack_tile(1, cb_s2);
    tile_regs_release();

    cb_pop_front(cb_acc1, chunk_cnt);
    cb_pop_front(cb_acc2, chunk_cnt);
    cb_push_back(cb_s1, 1);
    cb_push_back(cb_s2, 1);
    cb_pop_front(cb_ones, 1);
    cb_pop_front(cb_zero, 1);
}
"""

_DSA_STATS_BAT_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto s1_args  = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto s2_args  = TensorAccessorArgs<s1_args.next_compile_time_args_offset()>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t s1_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t s2_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t rows_blk = get_common_arg_val<uint32_t>(3); // S * TR
    const uint32_t CT       = get_common_arg_val<uint32_t>(4);
    const uint32_t bi       = get_arg_val<uint32_t>(0);
    const uint32_t ct       = get_arg_val<uint32_t>(1);
    const uint32_t r_start  = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);
    const uint32_t k_in_grp = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_out = 16, cb_s1 = 17, cb_s2 = 18;
    const uint32_t pb = get_tile_size(cb_out);
    const uint32_t pbs = get_tile_size(cb_s1);
    const auto s_out = TensorAccessor(out_args, out_addr, pb);
    const auto s_s1  = TensorAccessor(s1_args,  s1_addr,  pbs);
    const auto s_s2  = TensorAccessor(s2_args,  s2_addr,  pbs);

    const uint32_t row_base = bi * rows_blk;
    uint32_t rem = num_rows;
    uint32_t r_cur = r_start;
    while (rem > 0) {
        const uint32_t blk = rem < 4 ? rem : 4;
        cb_wait_front(cb_out, blk);
        const uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_write_tile((row_base + r_cur + i) * CT + ct, s_out, rd + i * pb);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, blk);
        r_cur += blk;
        rem -= blk;
    }

    // Write row 0 (cols 0..15 and cols 16..31) into row k_in_grp of tile g = bi * CT + ct!
    const uint32_t g = bi * CT + ct;
    const uint32_t off_f0 = (k_in_grp < 16) ? (k_in_grp << 6) : (2048u + ((k_in_grp - 16u) << 6));
    const uint32_t off_f1 = off_f0 + 1024u;

    cb_wait_front(cb_s1, 1);
    const uint32_t rs1 = get_read_ptr(cb_s1);
    noc_async_write(rs1,        s_s1.get_noc_addr(g, off_f0), 64);
    noc_async_write(rs1 + 1024, s_s1.get_noc_addr(g, off_f1), 64);
    cb_wait_front(cb_s2, 1);
    const uint32_t rs2 = get_read_ptr(cb_s2);
    noc_async_write(rs2,        s_s2.get_noc_addr(g, off_f0), 64);
    noc_async_write(rs2 + 1024, s_s2.get_noc_addr(g, off_f1), 64);
    noc_async_write_barrier();
    cb_pop_front(cb_s1, 1);
    cb_pop_front(cb_s2, 1);
}
"""

# Parallel G-core stats finalize: 1 core per group g = bi * CT + ct; reduces ONLY 1 tile of ps1 & ps2!
_STATS_FIN_BAT_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto s1_args = TensorAccessorArgs<0>();
    constexpr auto s2_args = TensorAccessorArgs<s1_args.next_compile_time_args_offset()>();
    constexpr auto g_args  = TensorAccessorArgs<s2_args.next_compile_time_args_offset()>();
    constexpr auto b_args  = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const uint32_t s1_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t s2_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t b_addr     = get_common_arg_val<uint32_t>(3);
    const uint32_t CT         = get_common_arg_val<uint32_t>(4);
    const uint32_t inv_n_bits = get_common_arg_val<uint32_t>(5);
    const uint32_t eps_bits   = get_common_arg_val<uint32_t>(6);
    const uint32_t g_idx      = get_arg_val<uint32_t>(0);
    const uint32_t ct         = g_idx % CT;

    constexpr uint32_t cb_s1 = 0, cb_s2 = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5, cb_ones = 6;
    const auto ss1 = TensorAccessor(s1_args, s1_addr, 4096);
    const auto ss2 = TensorAccessor(s2_args, s2_addr, 4096);
    const auto sg  = TensorAccessor(g_args,  g_addr,  4096);
    const auto sb  = TensorAccessor(b_args,  b_addr,  4096);

    cb_reserve_back(cb_s1, 1);
    cb_reserve_back(cb_s2, 1);
    cb_reserve_back(cb_g, 1);
    cb_reserve_back(cb_b, 1);
    noc_async_read_tile(g_idx, ss1, get_write_ptr(cb_s1));
    noc_async_read_tile(g_idx, ss2, get_write_ptr(cb_s2));
    noc_async_read_tile(ct,    sg,  get_write_ptr(cb_g));
    noc_async_read_tile(ct,    sb,  get_write_ptr(cb_b));

    cb_reserve_back(cb_ones, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones)); for (uint32_t i = 0; i < 1024; ++i) p[i] = 0x3F800000u; }
    cb_push_back(cb_ones, 1);
    cb_reserve_back(cb_invn, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_invn)); for (uint32_t i = 0; i < 1024; ++i) p[i] = inv_n_bits; }
    cb_push_back(cb_invn, 1);
    cb_reserve_back(cb_eps, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_eps)); for (uint32_t i = 0; i < 1024; ++i) p[i] = eps_bits; }
    cb_push_back(cb_eps, 1);

    noc_async_read_barrier();
    cb_push_back(cb_s1, 1);
    cb_push_back(cb_s2, 1);
    cb_push_back(cb_g, 1);
    cb_push_back(cb_b, 1);
}
"""

_STATS_FIN_BAT_COMPUTE_SRC = r"""
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reduce.h"

void kernel_main() {
    constexpr uint32_t cb_s1 = 0, cb_s2 = 1, cb_g = 2, cb_b = 3, cb_invn = 4, cb_eps = 5, cb_ones = 6;
    constexpr uint32_t cb_sc = 16, cb_eb = 17;

    compute_kernel_hw_startup(cb_s1, cb_sc);
    cb_wait_front(cb_ones, 1);
    cb_wait_front(cb_invn, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_g, 1);
    cb_wait_front(cb_b, 1);
    cb_wait_front(cb_s1, 1);
    cb_wait_front(cb_s2, 1);

    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_s1, cb_ones, cb_sc);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_s1, cb_ones, 0, 0, 0);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(cb_s2, cb_ones, 0, 0, 1);
    reduce_uninit<true>();

    copy_tile_to_dst_init_short(cb_invn);
    copy_tile(cb_invn, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    mul_binary_tile(0, 0, 2);
    sub_binary_tile_init();
    sub_binary_tile(1, 2, 1);
    copy_tile(cb_eps, 0, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    rsqrt_tile_init();
    rsqrt_tile(1);
    copy_tile(cb_g, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    mul_binary_tile(0, 1, 2);
    copy_tile(cb_b, 0, 3);
    sub_binary_tile_init();
    sub_binary_tile(3, 2, 2);

    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sc);
    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eb, 1);
    pack_tile(1, cb_sc);
    pack_tile(2, cb_eb);
    tile_regs_release();

    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eb, 1);
    cb_pop_front(cb_s1, 1);
    cb_pop_front(cb_s2, 1);
    cb_pop_front(cb_g, 1);
    cb_pop_front(cb_b, 1);
    cb_pop_front(cb_invn, 1);
    cb_pop_front(cb_eps, 1);
    cb_pop_front(cb_ones, 1);
}
"""

_STATS_FIN_BAT_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto sc_args = TensorAccessorArgs<0>();
    constexpr auto eb_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t eb_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_idx   = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_sc = 16, cb_eb = 17;
    const auto ssc = TensorAccessor(sc_args, sc_addr, 2048);
    const auto seb = TensorAccessor(eb_args, eb_addr, 2048);

    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eb, 1);
    noc_async_write_tile(g_idx, ssc, get_read_ptr(cb_sc));
    noc_async_write_tile(g_idx, seb, get_read_ptr(cb_eb));
    noc_async_write_barrier();
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eb, 1);
}
"""

_AFF_SILU_BAT_READER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    constexpr auto s_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const uint32_t y_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t s_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t rows_blk = get_common_arg_val<uint32_t>(3);
    const uint32_t CT       = get_common_arg_val<uint32_t>(4);
    const uint32_t bi       = get_arg_val<uint32_t>(0);
    const uint32_t ct       = get_arg_val<uint32_t>(1);
    const uint32_t r_start  = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_y = 0, cb_s = 1, cb_b = 2, cb_zero = 3;
    const uint32_t pb = get_tile_size(cb_y);
    const auto sy = TensorAccessor(y_args, y_addr, pb);
    const auto ss = TensorAccessor(s_args, s_addr, pb);
    const auto sb = TensorAccessor(b_args, b_addr, pb);
    const uint32_t g = bi * CT + ct;

    cb_reserve_back(cb_zero, 1);
    { uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_zero)); for (uint32_t i = 0; i < 512; ++i) p[i] = 0u; }
    cb_push_back(cb_zero, 1);

    cb_reserve_back(cb_s, 1);
    cb_reserve_back(cb_b, 1);
    noc_async_read_tile(g, ss, get_write_ptr(cb_s));
    noc_async_read_tile(g, sb, get_write_ptr(cb_b));
    noc_async_read_barrier();
    cb_push_back(cb_s, 1);
    cb_push_back(cb_b, 1);

    const uint32_t row_base = bi * rows_blk;
    uint32_t rem = num_rows;
    uint32_t r_cur = r_start;
    while (rem > 0) {
        const uint32_t blk = rem < 8 ? rem : 8;
        cb_reserve_back(cb_y, blk);
        const uint32_t dst = get_write_ptr(cb_y);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_read_tile((row_base + r_cur + i) * CT + ct, sy, dst + i * pb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_y, blk);
        r_cur += blk;
        rem -= blk;
    }
}
"""

_AFF_SILU_BAT_COMPUTE_SRC = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_y = 0, cb_s = 1, cb_b = 2, cb_zero = 3, cb_bf = 4, cb_out = 16;

    binary_op_init_common(cb_y, cb_s, cb_out);
    cb_wait_front(cb_zero, 1);
    cb_wait_front(cb_s, 1);
    cb_wait_front(cb_b, 1);

    cb_reserve_back(cb_bf, 1);
    tile_regs_acquire();
    add_bcast_rows_init_short(cb_zero, cb_b);
    add_tiles_bcast_rows(cb_zero, cb_b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_bf);
    tile_regs_release();
    cb_push_back(cb_bf, 1);
    cb_wait_front(cb_bf, 1);

    uint32_t rem = num_rows;
    while (rem > 0) {
        const uint32_t blk = rem < 8 ? rem : 8;
        cb_wait_front(cb_y, blk);
        cb_reserve_back(cb_out, blk);
        tile_regs_acquire();
        mul_bcast_rows_init_short(cb_y, cb_s);
        for (uint32_t i = 0; i < blk; ++i) mul_tiles_bcast_rows(cb_y, cb_s, i, 0, i);
        add_tiles_init(cb_zero, cb_bf, true);
        for (uint32_t i = 0; i < blk; ++i) add_tiles(cb_zero, cb_bf, 0, 0, i);
        silu_tile_init();
        for (uint32_t i = 0; i < blk; ++i) silu_tile(i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < blk; ++i) pack_tile(i, cb_out);
        tile_regs_release();
        cb_pop_front(cb_y, blk);
        cb_push_back(cb_out, blk);
        rem -= blk;
    }
    cb_pop_front(cb_bf, 1);
    cb_pop_front(cb_s, 1);
    cb_pop_front(cb_b, 1);
    cb_pop_front(cb_zero, 1);
}
"""

_AFF_SILU_BAT_WRITER_SRC = r"""
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rows_blk = get_common_arg_val<uint32_t>(1);
    const uint32_t CT       = get_common_arg_val<uint32_t>(2);
    const uint32_t bi       = get_arg_val<uint32_t>(0);
    const uint32_t ct       = get_arg_val<uint32_t>(1);
    const uint32_t r_start  = get_arg_val<uint32_t>(2);
    const uint32_t num_rows = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_out = 16;
    const uint32_t pb = get_tile_size(cb_out);
    const auto s_out = TensorAccessor(out_args, out_addr, pb);

    const uint32_t row_base = bi * rows_blk;
    uint32_t rem = num_rows;
    uint32_t r_cur = r_start;
    while (rem > 0) {
        const uint32_t blk = rem < 8 ? rem : 8;
        cb_wait_front(cb_out, blk);
        const uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_write_tile((row_base + r_cur + i) * CT + ct, s_out, rd + i * pb);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, blk);
        r_cur += blk;
        rem -= blk;
    }
}
"""


def _write_kernel_file(name: str, src: str) -> str:
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    kdir = Path(os.path.expanduser("~")) / ".cache" / "tt-cryo" / "blush_kernels"
    kdir.mkdir(parents=True, exist_ok=True)
    path = kdir / f"{name}_{h}.cpp"
    if not path.exists():
        fd, tmp = tempfile.mkstemp(suffix=".cpp", dir=str(kdir))
        try:
            with os.fdopen(fd, "w") as f:
                f.write(src)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
    return str(path)


def ensure_stage23_kernels() -> dict[str, tuple[str, ...]]:
    """Materialize Stage 2/3 TT-Metal kernel sources on disk and return their paths."""
    return {
        "im2col": (
            _write_kernel_file("im2col3d_r", _IM2COL_3D_READER_SRC),
            _write_kernel_file("im2col3d_c", _IM2COL_3D_COMPUTE_SRC),
            _write_kernel_file("im2col3d_w", _IM2COL_3D_WRITER_SRC),
        ),
        "inorm_small_rm": (
            _write_kernel_file("inorm_sm_r", _INORM_SMALL_READER_SRC),
            _write_kernel_file("inorm_sm_crm", _INORM_SMALL_COMPUTE_RM_SRC),
            _write_kernel_file("inorm_sm_wrm", _INORM_SMALL_WRITER_RM_SRC),
        ),
        "inorm_small_tile": (
            _write_kernel_file("inorm_sm_r", _INORM_SMALL_READER_SRC),
            _write_kernel_file("inorm_sm_ct", _INORM_SMALL_COMPUTE_TILE_SRC),
            _write_kernel_file("inorm_sm_wt", _INORM_SMALL_WRITER_TILE_SRC),
        ),
        "dsa_stats_bat": (
            _write_kernel_file("dsa_bat_r", _DSA_STATS_BAT_READER_SRC),
            _write_kernel_file("dsa_bat_c", _DSA_STATS_BAT_COMPUTE_SRC),
            _write_kernel_file("dsa_bat_w", _DSA_STATS_BAT_WRITER_SRC),
        ),
        "dsa_stats_p16_bat": (
            _write_kernel_file("dsa_p16_bat_r", _DSA_STATS_P16_BAT_READER_SRC),
            _write_kernel_file("dsa_bat_c", _DSA_STATS_BAT_COMPUTE_SRC),
            _write_kernel_file("dsa_bat_w", _DSA_STATS_BAT_WRITER_SRC),
        ),
        "stats_fin_bat": (
            _write_kernel_file("sfin_bat_r", _STATS_FIN_BAT_READER_SRC),
            _write_kernel_file("sfin_bat_c", _STATS_FIN_BAT_COMPUTE_SRC),
            _write_kernel_file("sfin_bat_w", _STATS_FIN_BAT_WRITER_SRC),
        ),
        "aff_silu_bat": (
            _write_kernel_file("aff_bat_r", _AFF_SILU_BAT_READER_SRC),
            _write_kernel_file("aff_bat_c", _AFF_SILU_BAT_COMPUTE_SRC),
            _write_kernel_file("aff_bat_w", _AFF_SILU_BAT_WRITER_SRC),
        ),
    }
