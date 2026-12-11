// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Compute kernel for fused 1x1 stride=2 projection + residual add + ReLU.
// Reads split-reader RM blocks (cb0/cb4, Kt=2), tilizes to cb1, loads residual r (cb5, Nt=4)
// into DST, accumulates matmul(cb1, cb2) onto DST, applies ReLU, and packs TILE to cb16.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t Kt    = get_compile_time_arg_val(0); // 2
    constexpr uint32_t Nt    = get_compile_time_arg_val(1); // 4
    constexpr uint32_t M_BLK = get_compile_time_arg_val(2); // 1 (fp32) or 2 (bf16)

    constexpr uint32_t cb_in_rm0  = 0;
    constexpr uint32_t cb_in_rm1  = 4;
    constexpr uint32_t cb_in_tile = 1;
    constexpr uint32_t cb_w       = 2;
    constexpr uint32_t cb_res     = 5;
    constexpr uint32_t cb_out     = 16;

    constexpr uint32_t W_TILES = Kt * Nt;

    const uint32_t n_blk = get_arg_val<uint32_t>(0);
    if (n_blk == 0) return;

    mm_init(cb_in_tile, cb_w, cb_out);
    cb_wait_front(cb_w, W_TILES);

    uint32_t blk = 0;
    while (blk < n_blk) {
        const uint32_t m_cur = (n_blk - blk) < M_BLK ? (n_blk - blk) : M_BLK;

        fast_tilize_init(cb_in_rm0, Kt, cb_in_tile);
        cb_reserve_back(cb_in_tile, m_cur * Kt);
        for (uint32_t m = 0; m < m_cur; ++m) {
            const uint32_t cb_src = ((blk + m) & 1u) ? cb_in_rm1 : cb_in_rm0;
            cb_wait_front(cb_src, Kt);
            fast_tilize_block(cb_src, Kt, cb_in_tile);
            cb_pop_front(cb_src, Kt);
            cb_push_back(cb_in_tile, Kt);
        }
        fast_tilize_uninit(cb_in_rm0, cb_in_tile);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_res);
        for (uint32_t m = 0; m < m_cur; ++m) {
            const uint32_t r_off = (blk + m) * Nt;
            for (uint32_t n = 0; n < Nt; ++n) {
                copy_tile(cb_res, r_off + n, m * Nt + n);
            }
        }

        mm_block_init_short(cb_in_tile, cb_w, 0, Nt, m_cur, Kt);
        cb_wait_front(cb_in_tile, m_cur * Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            matmul_block(cb_in_tile, cb_w, k, k * Nt, 0, 0, Nt, m_cur, Kt);
        }
        cb_pop_front(cb_in_tile, m_cur * Kt);

        relu_tile_init();
        for (uint32_t d = 0; d < m_cur * Nt; ++d) {
            relu_tile(d);
        }
        tile_regs_commit();

        cb_reserve_back(cb_out, m_cur * Nt);
        tile_regs_wait();
        for (uint32_t d = 0; d < m_cur * Nt; ++d) {
            pack_tile(d, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, m_cur * Nt);

        blk += m_cur;
    }

    cb_pop_front(cb_w, W_TILES);
}
