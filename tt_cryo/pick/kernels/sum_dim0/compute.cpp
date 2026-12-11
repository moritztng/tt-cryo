// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Sums S (even, >= 2) bf16 tiles in cb_in into 1 tile in cb_out using fp32 DST accumulation.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t S = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in  = 0;
    constexpr uint32_t cb_out = 16;

    binary_op_init_common(cb_in, cb_in, cb_out);

    cb_wait_front(cb_in, S);
    tile_regs_acquire();
    add_tiles_init(cb_in, cb_in, false);
    add_tiles(cb_in, cb_in, 0, 1, 0);
    if constexpr (S > 2) {
        add_tiles_init(cb_in, cb_in, true);
        for (uint32_t s = 2; s < S; s += 2) {
            add_tiles(cb_in, cb_in, s, s + 1, 0);
        }
    }
    tile_regs_commit();

    cb_reserve_back(cb_out, 1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_in, S);
}
