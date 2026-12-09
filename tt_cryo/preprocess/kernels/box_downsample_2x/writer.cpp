// Writer for box_downsample_2x: writes bf16 TILE_LAYOUT (H/2, W1_DS2, W2_DS2) tiles to DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0u) return;

    const auto s_out = TensorAccessor(out_args, out_addr, 2048u);

    for (uint32_t k = 0u; k < num_tiles; ++k) {
        cb_wait_front(16, 1);
        noc_async_write_tile(start_tile + k, s_out, get_read_ptr(16));
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
    }
    noc_async_write_barrier();
}
