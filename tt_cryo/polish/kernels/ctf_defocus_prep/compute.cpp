#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t num_t = get_arg_val<uint32_t>(1);
    init_sfpu(0, 16);

    for (uint32_t i = 0; i < num_t; ++i) {
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
        cb_wait_front(4, 1);
        cb_wait_front(5, 1);
        cb_wait_front(6, 1);

        cb_reserve_back(16, 1);
        cb_reserve_back(17, 1);
        cb_reserve_back(18, 1);
        cb_reserve_back(19, 1);
        cb_reserve_back(20, 1);
        cb_reserve_back(21, 1);

        // Pass 1: a = (or*rr + oi*ri)*mask, m1 = a*s0, m2 = a*c0
        tile_regs_acquire();
        copy_tile_to_dst_init_short(0); copy_tile(0, 0, 0);
        copy_tile_to_dst_init_short(2); copy_tile(2, 0, 1);
        mul_binary_tile_init();         mul_binary_tile(0, 1, 0);

        copy_tile_to_dst_init_short(1); copy_tile(1, 0, 2);
        copy_tile_to_dst_init_short(3); copy_tile(3, 0, 3);
        mul_binary_tile_init();         mul_binary_tile(2, 3, 2);

        add_binary_tile_init();         add_binary_tile(0, 2, 0);

        copy_tile_to_dst_init_short(6); copy_tile(6, 0, 1);
        mul_binary_tile_init();         mul_binary_tile(0, 1, 0); // dst0 = a

        copy_tile_to_dst_init_short(4); copy_tile(4, 0, 1);       // dst1 = s0
        mul_binary_tile_init();         mul_binary_tile(0, 1, 2); // dst2 = m1

        copy_tile_to_dst_init_short(5); copy_tile(5, 0, 1);       // dst1 = c0
        mul_binary_tile_init();         mul_binary_tile(0, 1, 3); // dst3 = m2

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        pack_tile(2, 18);
        pack_tile(3, 19);
        tile_regs_release();

        // Pass 2: b = (rr^2 + ri^2)*mask, m3 = b*(c0^2 - s0^2), m4 = b*(2*s0*c0)
        tile_regs_acquire();
        copy_tile_to_dst_init_short(2); copy_tile(2, 0, 0);
        mul_binary_tile_init();         mul_binary_tile(0, 0, 0); // rr^2

        copy_tile_to_dst_init_short(3); copy_tile(3, 0, 2);
        mul_binary_tile_init();         mul_binary_tile(2, 2, 2); // ri^2

        add_binary_tile_init();         add_binary_tile(0, 2, 0);

        copy_tile_to_dst_init_short(6); copy_tile(6, 0, 1);
        mul_binary_tile_init();         mul_binary_tile(0, 1, 0); // dst0 = b

        copy_tile_to_dst_init_short(5); copy_tile(5, 0, 1);       // dst1 = c0
        mul_binary_tile_init();         mul_binary_tile(1, 1, 2); // dst2 = c0^2

        copy_tile_to_dst_init_short(4); copy_tile(4, 0, 3);       // dst3 = s0
        mul_binary_tile_init();         mul_binary_tile(3, 3, 1); // dst1 = s0^2

        sub_binary_tile_init();         sub_binary_tile(2, 1, 2); // dst2 = c0^2 - s0^2
        mul_binary_tile_init();         mul_binary_tile(0, 2, 2); // dst2 = m3

        copy_tile_to_dst_init_short(5); copy_tile(5, 0, 1);       // dst1 = c0
        mul_binary_tile_init();         mul_binary_tile(1, 3, 1); // dst1 = s0*c0
        add_binary_tile_init();         add_binary_tile(1, 1, 1); // dst1 = 2*s0*c0
        mul_binary_tile_init();         mul_binary_tile(0, 1, 3); // dst3 = m4

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 17);
        pack_tile(2, 20);
        pack_tile(3, 21);
        tile_regs_release();

        cb_push_back(16, 1);
        cb_push_back(17, 1);
        cb_push_back(18, 1);
        cb_push_back(19, 1);
        cb_push_back(20, 1);
        cb_push_back(21, 1);

        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_pop_front(4, 1);
        cb_pop_front(5, 1);
        cb_pop_front(6, 1);
    }
}
