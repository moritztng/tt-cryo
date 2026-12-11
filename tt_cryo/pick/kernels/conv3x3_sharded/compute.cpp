// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Custom height-sharded 3x3 conv2d compute kernel for Blackhole.
// Batches T_BLK = M_BLK * K_SUB blocks of fast_tilize_block, then runs K_SUB
// overlapped matmul_block + pack_untilize_dest iterations with a single
// pack_untilize_dest_init/uninit so PACKER overlaps with UNPACK+MATH across DST halves.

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
    constexpr uint32_t M_BLK      = get_compile_time_arg_val(5); // 1, 2, or 4
    constexpr uint32_t K_SUB      = get_compile_time_arg_val(6); // matmul sub-iters per tilize batch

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
    constexpr uint32_t T_BLK    = M_BLK * K_SUB;

    const uint32_t n_blk = get_arg_val<uint32_t>(0);
    if (n_blk == 0) return;

    mm_init(cb_in_tile, cb_w, cb_in_tile);

    uint32_t blk = 0;
    while (blk < n_blk) {
        const uint32_t t_cur = (n_blk - blk) < T_BLK ? (n_blk - blk) : T_BLK;

        // 1. Batch-tilize t_cur blocks into cb_in_tile
        reconfig_data_format_srca(cb_in_rm0);
        fast_tilize_init(cb_in_rm0, Kt, cb_in_tile);
        for (uint32_t m = 0; m < t_cur; ++m) {
            const uint32_t cb_src = ((blk + m) & 1u) ? cb_in_rm0 : cb_in_rm1;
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
            cb_reserve_back(cb_res_tile, t_cur * Nt);
            for (uint32_t m = 0; m < t_cur; ++m) {
                fast_tilize_block(cb_res_in, Nt, cb_res_tile);
                cb_pop_front(cb_res_in, 32);
                cb_push_back(cb_res_tile, Nt);
            }
            fast_tilize_uninit(cb_res_in, cb_res_tile);
        } else if constexpr (FUSED_RES == 3) {
            fast_tilize_init(cb_res_rm0, Nt, cb_res_tile);
            cb_reserve_back(cb_res_tile, t_cur * Nt);
            for (uint32_t m = 0; m < t_cur; ++m) {
                const uint32_t cb_rsrc = ((blk + m) & 1u) ? cb_res_rm0 : cb_res_rm1;
                cb_wait_front(cb_rsrc, Nt);
                fast_tilize_block(cb_rsrc, Nt, cb_res_tile);
                cb_pop_front(cb_rsrc, Nt);
                cb_push_back(cb_res_tile, Nt);
            }
            fast_tilize_uninit(cb_res_rm0, cb_res_tile);
        }

        if (blk == 0) {
            cb_wait_front(cb_w, W_TILES);
            cb_wait_front(cb_b, Nt);
        }

        // 2. Run overlapped matmul + pack across all t_cur blocks in steps of M_BLK
        if constexpr (OUT_TILE == 0) {
            pack_untilize_dest_init<Nt, Nt>(cb_out);
        }

        uint32_t sub = 0;
        while (sub < t_cur) {
            const uint32_t m_cur = (t_cur - sub) < M_BLK ? (t_cur - sub) : M_BLK;
            const uint32_t m_in_tiles = m_cur * IN_TILES;

            tile_regs_acquire();
            if constexpr (FUSED_RES != 0) {
                constexpr uint32_t cb_rt = (FUSED_RES == 1) ? cb_res_in : cb_res_tile;
                reconfig_data_format(cb_b, cb_rt);
                add_tiles_init(cb_b, cb_rt);
                if constexpr (FUSED_RES >= 2) cb_wait_front(cb_res_tile, m_cur * Nt);
                for (uint32_t m = 0; m < m_cur; ++m) {
                    const uint32_t r_off = (FUSED_RES == 1) ? ((blk + sub + m) * Nt) : (m * Nt);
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

            if constexpr (OUT_TILE == 1) {
                cb_reserve_back(cb_out, m_cur * Nt);
                tile_regs_wait();
                for (uint32_t d = 0; d < m_cur * Nt; ++d) {
                    pack_tile(d, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, m_cur * Nt);
            } else {
                tile_regs_wait();
                for (uint32_t r = 0; r < m_cur; ++r) {
                    cb_reserve_back(cb_out, 32);
                    pack_untilize_dest<Nt, Nt>(cb_out, 1, 0, 16, 4, r * Nt);
                    cb_push_back(cb_out, 32);
                }
                tile_regs_release();
            }

            sub += m_cur;
        }

        if constexpr (OUT_TILE == 0) {
            pack_untilize_uninit(cb_in_tile);
        }

        blk += t_cur;
    }

    cb_pop_front(cb_w, W_TILES);
    cb_pop_front(cb_b, Nt);
}
