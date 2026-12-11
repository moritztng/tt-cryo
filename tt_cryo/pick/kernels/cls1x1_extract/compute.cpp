// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Fused 1x1 classifier matmul on local L1 height-sharded TILE activation (N, 256) @ (256, 32) + bias.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t Kt    = get_compile_time_arg_val(0); // 8 (256 ch) or 4 (128 ch)
    constexpr uint32_t M_BLK = get_compile_time_arg_val(1); // 4 (fp32 DST half)

    constexpr uint32_t cb_in  = 0;
    constexpr uint32_t cb_w   = 1;
    constexpr uint32_t cb_b   = 2;
    constexpr uint32_t cb_out = 16;

    const uint32_t n_tiles = get_arg_val<uint32_t>(0);

    mm_init(cb_in, cb_w, cb_out);
    cb_wait_front(cb_w, Kt);
    cb_wait_front(cb_b, 1);

    uint32_t m = 0;
    while (m < n_tiles) {
        const uint32_t m_cur = (n_tiles - m) < M_BLK ? (n_tiles - m) : M_BLK;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_b);
        copy_tile_to_dst_init_short(cb_b);
        for (uint32_t i = 0; i < m_cur; ++i) {
            copy_tile(cb_b, 0, i);
        }
        reconfig_data_format_srca(cb_in);
        mm_init_short(cb_in, cb_w);
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t i = 0; i < m_cur; ++i) {
                matmul_tiles(cb_in, cb_w, (m + i) * Kt + k, k, i);
            }
        }
        tile_regs_commit();

        cb_reserve_back(cb_out, m_cur);
        tile_regs_wait();
        for (uint32_t i = 0; i < m_cur; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, m_cur);
        m += m_cur;
    }

    cb_pop_front(cb_w, Kt);
    cb_pop_front(cb_b, 1);
}
