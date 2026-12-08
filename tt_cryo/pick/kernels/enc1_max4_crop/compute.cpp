#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/binary_max_min.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    const uint32_t n_tiles = get_arg_val<uint32_t>(0);
    if (n_tiles == 0) return;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_tile_to_dst_init_short(cb_in);
    binary_max_tile_init();

    for (uint32_t i = 0; i < n_tiles; ++i) {
        cb_wait_front(cb_in, 4);
        tile_regs_acquire();
        copy_tile(cb_in, 0, 0);
        copy_tile(cb_in, 1, 1);
        binary_max_tile(0, 1, 0);
        copy_tile(cb_in, 2, 1);
        binary_max_tile(0, 1, 0);
        copy_tile(cb_in, 3, 1);
        binary_max_tile(0, 1, 0);
        cb_pop_front(cb_in, 4);
        tile_regs_commit();

        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
    }
}
