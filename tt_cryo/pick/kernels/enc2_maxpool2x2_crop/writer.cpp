// Writer for enc2_maxpool2x2_crop: pipelined DRAM tile writes (flushes per 4 tiles instead of per 1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_out = get_compile_time_arg_val(base + 0);
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 1);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_otr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_otr = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, TILE_BYTES);
    const uint32_t total_tiles = n_otr * ct_num;
    uint32_t tile_idx = out_otr_start * ct_num;
    uint32_t rem = total_tiles;
    while (rem > 0) {
        const uint32_t batch = rem < 4u ? rem : 4u;
        cb_wait_front(cb_out, batch);
        uint32_t rptr = get_read_ptr(cb_out);
        for (uint32_t k = 0; k < batch; ++k) {
            noc_async_write_page(tile_idx + k, s_out, rptr + k * TILE_BYTES);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, batch);
        tile_idx += batch;
        rem -= batch;
    }
}
