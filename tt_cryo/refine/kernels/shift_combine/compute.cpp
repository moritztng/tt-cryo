#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"

void kernel_main() {
    const uint32_t KT = get_common_arg_val<uint32_t>(0);
    const uint32_t KPT = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    init_sfpu(0, 16);
    for (uint32_t u = first; u < first + count; ++u) {
        uint32_t kt = u % KPT;
        if (kt >= KT) {
            tile_regs_acquire();
            fill_tile_init();
            fill_tile(0, 0.0f);
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(16, 1);
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);
            continue;
        }
        cb_wait_front(0, 1);
        cb_wait_front(1, 1);
        cb_wait_front(2, 1);
        cb_wait_front(3, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(0);
        copy_tile(0, 0, 0);
        copy_tile_to_dst_init_short(1);
        copy_tile(1, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_tile_to_dst_init_short(2);
        copy_tile(2, 0, 1);
        copy_tile_to_dst_init_short(3);
        copy_tile(3, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 1);
        pack_tile(0, 16);
        tile_regs_release();
        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_push_back(16, 1);
    }
}
