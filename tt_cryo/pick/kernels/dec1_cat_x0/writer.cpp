// Copies tilized x0 bfloat8_b tiles directly into the last channel slot of each core L1 shard.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x0_tile = get_compile_time_arg_val(0);
    constexpr uint32_t nc_h = get_compile_time_arg_val(1);
    constexpr uint32_t TILE_B = 1088u;

    const uint32_t out_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n_tr = get_arg_val<uint32_t>(0);
    if (n_tr == 0) return;

    const uint32_t row_stride_b = (nc_h + 1u) * TILE_B;
    const uint32_t x0_off_b = nc_h * TILE_B;

    for (uint32_t i = 0; i < n_tr; ++i) {
        cb_wait_front(cb_x0_tile, 1);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_x0_tile));
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_l1_addr + i * row_stride_b + x0_off_b);
        for (uint32_t k = 0; k < 272u; k += 8u) {
            dst[k + 0u] = src[k + 0u]; dst[k + 1u] = src[k + 1u];
            dst[k + 2u] = src[k + 2u]; dst[k + 3u] = src[k + 3u];
            dst[k + 4u] = src[k + 4u]; dst[k + 5u] = src[k + 5u];
            dst[k + 6u] = src[k + 6u]; dst[k + 7u] = src[k + 7u];
        }
        cb_pop_front(cb_x0_tile, 1);
    }
}
