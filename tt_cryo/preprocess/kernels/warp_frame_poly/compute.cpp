// Bilinear interpolation compute kernel in fp32 DST regs:
// v0 = v00 + fx * (v01 - v00), v1 = v10 + fx * (v11 - v10), out = v0 + fy * (v1 - v0).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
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
        cb_wait_front(4, 1);
        cb_wait_front(5, 1);
        cb_reserve_back(16, 1);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(1);
        copy_tile(1, 0, 0);   // dst0 = v01
        copy_tile_to_dst_init_short(0);
        copy_tile(0, 0, 1);   // dst1 = v00
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);  // dst0 = v01 - v00

        copy_tile_to_dst_init_short(4);
        copy_tile(4, 0, 2);   // dst2 = fx
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);  // dst0 = fx * (v01 - v00)
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // dst0 = v0

        copy_tile_to_dst_init_short(3);
        copy_tile(3, 0, 1);   // dst1 = v11
        copy_tile_to_dst_init_short(2);
        copy_tile(2, 0, 3);   // dst3 = v10
        sub_binary_tile_init();
        sub_binary_tile(1, 3, 1);  // dst1 = v11 - v10
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);  // dst1 = fx * (v11 - v10)
        add_binary_tile_init();
        add_binary_tile(1, 3, 1);  // dst1 = v1

        sub_binary_tile_init();
        sub_binary_tile(1, 0, 1);  // dst1 = v1 - v0
        copy_tile_to_dst_init_short(5);
        copy_tile(5, 0, 2);   // dst2 = fy
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);  // dst1 = fy * (v1 - v0)
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);  // dst0 = out

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();

        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_pop_front(4, 1);
        cb_pop_front(5, 1);
        cb_push_back(16, 1);
    }
}
