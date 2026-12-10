// SPDX-FileCopyrightText: © 2026 Moritz / ai& Bio
// SPDX-License-Identifier: Apache-2.0
//
// Custom height-sharded 3x3 conv2d compute kernel for Blackhole.
// Supports split-reader (cb0/cb4), optional fused residual add:
//   FUSED_RES=0: none
//   FUSED_RES=1: aligned sharded TILE residual in cb5
//   FUSED_RES=2: aligned sharded RM residual in cb5 -> tilize to cb6
//   FUSED_RES=3: split-reader cropped RM residual in cb7/cb8 -> tilize to cb6
// optional fused ReLU, and direct ROW_MAJOR or TILE output to sharded L1 cb16.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"

void kernel_main() {
    constexpr uint32_t Kt         = get_compile_time_arg_val(0); // 2 or 4
    constexpr uint32_t Nt         = get_compile_time_arg_val(1); // 2 or 4
    constexpr uint32_t FUSED_RELU = get_compile_time_arg_val(2); // 0 or 1
    constexpr uint32_t FUSED_RES  = get_compile_time_arg_val(3); // 0, 1, 2, or 3
    constexpr uint32_t OUT_TILE   = get_compile_time_arg_val(4); // 0=ROW_MAJOR, 1=TILE
    constexpr uint32_t M_BLK      = get_compile_time_arg_val(5); // 4 (fp32) or 8 (bf16) DST tiles

    constexpr uint32_t cb_in_rm0   = 0;
    constexpr uint32_t cb_in_rm1   = 4;
    constexpr uint32_t cb_in_tile  = 1;
    constexpr uint32_t cb_w        = 2;
    constexpr uint32_t cb_b        = 3;
    constexpr uint32_t cb_res_in   = 5;
    constexpr uint32_t cb_res_tile = 6;
    constexpr uint32_t cb_res_rm0  = 7;
    constexpr uint32_t cb_res_rm1  = 8;
    constexpr uint32_t cb_out      = 16;

    constexpr uint32_t W_TILES  = 9 * Kt * Nt;
    constexpr uint32_t IN_TILES = 9 * Kt;

    const uint32_t n_blk = get_arg_val<uint32_t>(0);
    if (n_blk == 0) return;

    mm_init(cb_in_tile, cb_w, cb_in_tile);

    cb_wait_front(cb_w, W_TILES);
    cb_wait_front(cb_b, Nt);

    uint32_t blk = 0;
    while (blk < n_blk) {
        const uint32_t m_cur = (n_blk - blk) < M_BLK ? (n_blk - blk) : M_BLK;
        const uint32_t m_in_tiles = m_cur * IN_TILES;

        // 1. Fast tilize m_cur * 9 taps alternating cb_in_rm0 / cb_in_rm1
        reconfig_data_format_srca(cb_in_rm0);
        pack_reconfig_data_format(cb_in_tile);
        fast_tilize_init(cb_in_rm0, Kt, cb_in_tile);
        for (uint32_t m = 0; m < m_cur; ++m) {
            const uint32_t cb_src = ((blk + m) & 1u) ? cb_in_rm1 : cb_in_rm0;
            cb_wait_front(cb_src, IN_TILES);
            cb_reserve_back(cb_in_tile, IN_TILES);
            for (uint32_t tap = 0; tap < 9; ++tap) {
                fast_tilize_block(cb_src, Kt, cb_in_tile);
                cb_pop_front(cb_src, Kt);
                cb_push_back(cb_in_tile, Kt);
            }
        }
        fast_tilize_uninit(cb_in_rm0, cb_in_tile);

        if constexpr (FUSED_RES == 2) {
            fast_tilize_init(cb_res_in, Nt, cb_res_tile);
            cb_reserve_back(cb_res_tile, m_cur * Nt);
            for (uint32_t m = 0; m < m_cur; ++m) {
                fast_tilize_block(cb_res_in, Nt, cb_res_tile);
                cb_pop_front(cb_res_in, Nt);
                cb_push_back(cb_res_tile, Nt);
            }
            fast_tilize_uninit(cb_res_in, cb_res_tile);
        } else if constexpr (FUSED_RES == 3) {
            fast_tilize_init(cb_res_rm0, Nt, cb_res_tile);
            cb_reserve_back(cb_res_tile, m_cur * Nt);
            for (uint32_t m = 0; m < m_cur; ++m) {
                const uint32_t cb_rsrc = ((blk + m) & 1u) ? cb_res_rm1 : cb_res_rm0;
                cb_wait_front(cb_rsrc, Nt);
                fast_tilize_block(cb_rsrc, Nt, cb_res_tile);
                cb_pop_front(cb_rsrc, Nt);
                cb_push_back(cb_res_tile, Nt);
            }
            fast_tilize_uninit(cb_res_rm0, cb_res_tile);
        }

        // 2. Initialize DST with bias (+ optional residual), accumulate matmul_block
        tile_regs_acquire();
        if constexpr (FUSED_RES != 0) {
            constexpr uint32_t cb_rt = (FUSED_RES == 1) ? cb_res_in : cb_res_tile;
            reconfig_data_format(cb_b, cb_rt);
            add_tiles_init(cb_b, cb_rt);
            if constexpr (FUSED_RES >= 2) cb_wait_front(cb_res_tile, m_cur * Nt);
            for (uint32_t m = 0; m < m_cur; ++m) {
                const uint32_t r_off = (FUSED_RES == 1) ? ((blk + m) * Nt) : (m * Nt);
                for (uint32_t n = 0; n < Nt; ++n) {
                    add_tiles(cb_b, cb_rt, n, r_off + n, m * Nt + n);
                }
            }
            if constexpr (FUSED_RES >= 2) cb_pop_front(cb_res_tile, m_cur * Nt);
        } else {
            reconfig_data_format_srca(cb_b);
            copy_tile_to_dst_init_short(cb_b);
            for (uint32_t m = 0; m < m_cur; ++m) {
                for (uint32_t n = 0; n < Nt; ++n) {
                    copy_tile(cb_b, n, m * Nt + n);
                }
            }
        }

        reconfig_data_format(cb_w, cb_in_tile);
        mm_block_init_short(cb_in_tile, cb_w, 0, Nt, m_cur, IN_TILES);
        cb_wait_front(cb_in_tile, m_in_tiles);
        for (uint32_t k_all = 0; k_all < IN_TILES; ++k_all) {
            matmul_block(cb_in_tile, cb_w, k_all, k_all * Nt, 0, 0, Nt, m_cur, IN_TILES);
        }
        cb_pop_front(cb_in_tile, m_in_tiles);

        if constexpr (FUSED_RELU) {
            relu_tile_init();
            for (uint32_t d = 0; d < m_cur * Nt; ++d) {
                relu_tile(d);
            }
        }
        tile_regs_commit();

        // 3. Pack DST directly to output L1 shard (ROW_MAJOR or TILE)
        if constexpr (OUT_TILE == 1) {
            cb_reserve_back(cb_out, m_cur * Nt);
            tile_regs_wait();
            for (uint32_t d = 0; d < m_cur * Nt; ++d) {
                pack_tile(d, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, m_cur * Nt);
        } else {
            pack_reconfig_data_format(cb_out);
            pack_untilize_dest_init<Nt, Nt>(cb_out);
            cb_reserve_back(cb_out, m_cur * 32);
            tile_regs_wait();
            pack_untilize_dest<Nt, Nt>(cb_out, m_cur);
            tile_regs_release();
            cb_push_back(cb_out, m_cur * 32);
            pack_untilize_uninit(cb_in_tile);
        }

        blk += m_cur;
    }

    cb_pop_front(cb_w, W_TILES);
    cb_pop_front(cb_b, Nt);
}
