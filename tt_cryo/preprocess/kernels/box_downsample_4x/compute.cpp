// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Accumulates 16 input tiles (4 passes x 4 CBs) in fp32 DST and multiplies by 0.0625f.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t tile_start = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles    = get_arg_val<uint32_t>(1);
    (void)tile_start;

    constexpr uint32_t SCALE_BITS = 0x3d800000u;  // 0.0625f = 1/16

    init_sfpu(0, 16);
    binop_with_scalar_tile_init();
    add_binary_tile_init();

    for (uint32_t t = 0; t < n_tiles; ++t) {
        tile_regs_acquire();
        for (uint32_t pass = 0; pass < 4; ++pass) {
            cb_wait_front(0, 1);
            cb_wait_front(1, 1);
            cb_wait_front(2, 1);
            cb_wait_front(3, 1);
            if (pass == 0) {
                copy_tile_init(0);
                copy_tile(0, 0, 0);
                copy_tile_init(1);
                copy_tile(1, 0, 1);
                add_binary_tile(0, 1, 0);
                copy_tile_init(2);
                copy_tile(2, 0, 1);
                add_binary_tile(0, 1, 0);
                copy_tile_init(3);
                copy_tile(3, 0, 1);
                add_binary_tile(0, 1, 0);
            } else {
                for (uint32_t c = 0; c < 4; ++c) {
                    copy_tile_init(c);
                    copy_tile(c, 0, 1);
                    add_binary_tile(0, 1, 0);
                }
            }
            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
            cb_pop_front(2, 1);
            cb_pop_front(3, 1);
        }
        mul_unary_tile(0, SCALE_BITS);
        tile_regs_commit();

        cb_reserve_back(16, 1);
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_push_back(16, 1);
    }
}
