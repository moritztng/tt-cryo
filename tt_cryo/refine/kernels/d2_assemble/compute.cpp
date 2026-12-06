#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

static inline void sfpu_twosum_4reg() {
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);
    sub_binary_tile_init();
    sub_binary_tile(2, 0, 3);
    sub_binary_tile(1, 3, 1);
    sub_binary_tile(2, 3, 3);
    sub_binary_tile(0, 3, 0);
    add_binary_tile_init();
    add_binary_tile(0, 1, 3);
}

void kernel_main() {
    const uint32_t HAS_PRIOR = get_common_arg_val<uint32_t>(3);

    const uint32_t RT = get_common_arg_val<uint32_t>(0);
    const uint32_t NBT = get_common_arg_val<uint32_t>(1);
    const uint32_t TB = get_common_arg_val<uint32_t>(2);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const uint32_t T = RT / NBT;
    const uint32_t NTG = (T + TB - 1) / TB;

    init_sfpu(0, 16);
    cb_wait_front(8, 1);

    for (uint32_t u = first; u < first + count; ++u) {
        uint32_t tg = u % NTG;
        uint32_t t0 = tg * TB;
        uint32_t t1 = t0 + TB;
        if (t1 > T) t1 = T;

        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
        cb_wait_front(4, 1);
        cb_wait_front(5, 1);

        tile_regs_acquire();
        copy_tile_init(2); copy_tile(2, 0, 0);
        copy_tile_init(8); copy_tile(8, 0, 1);
        mul_binary_tile_init(); mul_binary_tile(0, 1, 0);
        copy_tile_init(4); copy_tile(4, 0, 1);
        sfpu_twosum_4reg();

        copy_tile_init(3); copy_tile(3, 0, 0);
        copy_tile_init(8); copy_tile(8, 0, 1);
        mul_binary_tile_init(); mul_binary_tile(0, 1, 0);
        add_binary_tile_init(); add_binary_tile(3, 0, 3);
        copy_tile_init(5); copy_tile(5, 0, 0);
        add_binary_tile_init(); add_binary_tile(3, 0, 3);
        tile_regs_commit();

        cb_reserve_back(24, 1);
        cb_reserve_back(25, 1);
        tile_regs_wait();
        pack_tile(2, 24);
        pack_tile(3, 25);
        tile_regs_release();
        cb_push_back(24, 1);
        cb_push_back(25, 1);

        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_pop_front(4, 1);
        cb_pop_front(5, 1);

        if (HAS_PRIOR) {
            cb_wait_front(6, 1);
            cb_wait_front(7, 1);
            cb_wait_front(24, 1);
            cb_wait_front(25, 1);

            tile_regs_acquire();
            copy_tile_init(24); copy_tile(24, 0, 0);
            copy_tile_init(6);  copy_tile(6, 0, 1);
            sfpu_twosum_4reg();
            copy_tile_init(25); copy_tile(25, 0, 0);
            add_binary_tile_init(); add_binary_tile(0, 3, 3);
            copy_tile_init(7);  copy_tile(7, 0, 0);
            add_binary_tile_init(); add_binary_tile(3, 0, 3);
            tile_regs_commit();

            cb_pop_front(24, 1);
            cb_pop_front(25, 1);
            cb_pop_front(6, 1);
            cb_pop_front(7, 1);

            cb_reserve_back(24, 1);
            cb_reserve_back(25, 1);
            tile_regs_wait();
            pack_tile(2, 24);
            pack_tile(3, 25);
            tile_regs_release();
            cb_push_back(24, 1);
            cb_push_back(25, 1);
        }

        cb_wait_front(24, 1);
        cb_wait_front(25, 1);
        for (uint32_t t = t0; t < t1; ++t) {
            cb_wait_front(0, 1);
            cb_wait_front(1, 1);

            tile_regs_acquire();
            copy_tile_init(24); copy_tile(24, 0, 0);
            copy_tile_init(0);  copy_tile(0, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 2);
            sub_binary_tile(2, 0, 3);
            add_binary_tile_init();
            add_binary_tile(1, 3, 1);
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 3);
            sub_binary_tile(0, 3, 0);
            sub_binary_tile(0, 1, 3);

            copy_tile_init(25); copy_tile(25, 0, 0);
            add_binary_tile_init(); add_binary_tile(3, 0, 3);
            copy_tile_init(1);  copy_tile(1, 0, 0);
            sub_binary_tile_init(); sub_binary_tile(3, 0, 3);
            add_binary_tile_init(); add_binary_tile(2, 3, 0);
            tile_regs_commit();

            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);

            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
        }
        cb_pop_front(24, 1);
        cb_pop_front(25, 1);
    }
    cb_pop_front(8, 1);
}
