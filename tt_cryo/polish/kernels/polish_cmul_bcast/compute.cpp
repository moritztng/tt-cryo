#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t num_t = get_arg_val<uint32_t>(1);
    init_sfpu(0, 16);

    for (uint32_t k = 0; k < num_t; ++k) {
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
        cb_reserve_back(16, 1);
        cb_reserve_back(17, 1);

        tile_regs_acquire();
        // dst0 = fr * rr
        copy_tile_to_dst_init_short(0);
        copy_tile(0, 0, 0);
        copy_tile_to_dst_init_short(2);
        copy_tile(2, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);

        // dst2 = fi * ri
        copy_tile_to_dst_init_short(1);
        copy_tile(1, 0, 2);
        copy_tile_to_dst_init_short(3);
        copy_tile(3, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);

        // dst0 = pr = fr*rr - fi*ri
        sub_binary_tile_init();
        sub_binary_tile(0, 2, 0);

        // dst1 = fr * ri
        copy_tile_to_dst_init_short(0);
        copy_tile(0, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 3, 1);

        // dst2 = fi * rr
        copy_tile_to_dst_init_short(1);
        copy_tile(1, 0, 2);
        copy_tile_to_dst_init_short(2);
        copy_tile(2, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);

        // dst1 = pi = fr*ri + fi*rr
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(1, 17);
        tile_regs_release();

        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_push_back(16, 1);
        cb_push_back(17, 1);
    }
}
