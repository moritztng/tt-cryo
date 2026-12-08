#include <cstdint>
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t cb_x0_rm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x0_tile = get_compile_time_arg_val(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(0);
    if (n_tr == 0) return;

    compute_kernel_hw_startup(cb_x0_rm, cb_x0_tile);
    tilize_init(cb_x0_rm, 1, cb_x0_tile);
    for (uint32_t i = 0; i < n_tr; ++i) {
        cb_wait_front(cb_x0_rm, 1);
        cb_reserve_back(cb_x0_tile, 1);
        tilize_block(cb_x0_rm, 1, cb_x0_tile);
        cb_pop_front(cb_x0_rm, 1);
        cb_push_back(cb_x0_tile, 1);
    }
    tilize_uninit(cb_x0_rm, cb_x0_tile);
}
