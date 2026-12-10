// SPDX-FileCopyrightText: © 2026 Moritz / ai& Bio
// SPDX-License-Identifier: Apache-2.0
//
// Fused conv4 (5x5, 128->256, bfp8 LoFi, bf16 DST, ReLU) + conv5 (1x1, 256->1, bf16) compute kernel.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t cb_w4      = 1;
    constexpr uint32_t cb_b4      = 2;
    constexpr uint32_t cb_w5      = 3;
    constexpr uint32_t cb_b5      = 4;
    constexpr uint32_t cb_in_rm   = 5;
    constexpr uint32_t cb_in_tile = 6;
    constexpr uint32_t cb_mid     = 7;
    constexpr uint32_t cb_out     = 16;

    constexpr uint32_t Kt       = 4;
    constexpr uint32_t Nt       = 8;
    constexpr uint32_t KY_TILES = 5 * Kt;       // 20
    constexpr uint32_t IN_TILES = 25 * Kt;      // 100
    constexpr uint32_t W4_TILES = 25 * Kt * Nt; // 800

    const uint32_t n_blk = get_arg_val<uint32_t>(0);

    mm_init(cb_in_tile, cb_w4, cb_mid);
    cb_wait_front(cb_w4, W4_TILES);
    cb_wait_front(cb_b4, Nt);
    cb_wait_front(cb_w5, Nt);
    cb_wait_front(cb_b5, 1);

    for (uint32_t blk = 0; blk < n_blk; ++blk) {
        // 1. Tilize 5 ky-rows (100 tiles) into cb_in_tile
        reconfig_data_format_srca(cb_in_rm);
        fast_tilize_init(cb_in_rm, Kt, cb_in_tile);
        for (uint32_t ky = 0; ky < 5; ++ky) {
            cb_wait_front(cb_in_rm, KY_TILES);
            cb_reserve_back(cb_in_tile, KY_TILES);
            for (uint32_t kx = 0; kx < 5; ++kx) {
                fast_tilize_block(cb_in_rm, Kt, cb_in_tile);
                cb_pop_front(cb_in_rm, Kt);
                cb_push_back(cb_in_tile, Kt);
            }
        }
        fast_tilize_uninit(cb_in_rm, cb_in_tile);

        // 2. Conv4 5x5: (1x100) @ (100x8) + b4 + ReLU -> cb_mid (8 tiles)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_b4);
        copy_tile_to_dst_init_short(cb_b4);
        for (uint32_t n = 0; n < Nt; ++n) {
            copy_tile(cb_b4, n, n);
        }
        reconfig_data_format(cb_w4, cb_in_tile);
        mm_block_init_short(cb_in_tile, cb_w4, 0, Nt, 1, IN_TILES);
        cb_wait_front(cb_in_tile, IN_TILES);
        for (uint32_t k = 0; k < IN_TILES; ++k) {
            matmul_block(cb_in_tile, cb_w4, k, k * Nt, 0, 0, Nt, 1, IN_TILES);
        }
        cb_pop_front(cb_in_tile, IN_TILES);

        relu_tile_init();
        for (uint32_t n = 0; n < Nt; ++n) {
            relu_tile(n);
        }
        tile_regs_commit();

        cb_reserve_back(cb_mid, Nt);
        tile_regs_wait();
        for (uint32_t n = 0; n < Nt; ++n) {
            pack_tile(n, cb_mid);
        }
        tile_regs_release();
        cb_push_back(cb_mid, Nt);

        // 3. Conv5 1x1: (1x8) @ (8x1) + b5 -> cb_out (1 tile)
        tile_regs_acquire();
        reconfig_data_format_srca(cb_b5);
        copy_tile_to_dst_init_short(cb_b5);
        copy_tile(cb_b5, 0, 0);
        reconfig_data_format(cb_w5, cb_mid);
        mm_init_short(cb_mid, cb_w5);
        cb_wait_front(cb_mid, Nt);
        for (uint32_t k = 0; k < Nt; ++k) {
            matmul_tiles(cb_mid, cb_w5, k, k, 0);
        }
        cb_pop_front(cb_mid, Nt);
        tile_regs_commit();

        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }

    cb_pop_front(cb_w4, W4_TILES);
    cb_pop_front(cb_b4, Nt);
    cb_pop_front(cb_w5, Nt);
    cb_pop_front(cb_b5, 1);
}
