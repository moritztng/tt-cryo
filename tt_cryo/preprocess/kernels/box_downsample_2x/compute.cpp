// 2x2 box average in fp32 DST regs: out = 0.25 * (cb0 + cb1 + cb2 + cb3).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0u) return;

    init_sfpu(0, 16);

    for (uint32_t k = 0u; k < num_tiles; ++k) {
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
        cb_reserve_back(16, 1);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(0);
        copy_tile(0, 0, 0);
        copy_tile_to_dst_init_short(1);
        copy_tile(1, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);

        copy_tile_to_dst_init_short(2);
        copy_tile(2, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);

        copy_tile_to_dst_init_short(3);
        copy_tile(3, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);

        fill_tile_init();
        fill_tile(1, 0.25f);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();

        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_push_back(16, 1);
    }
}
