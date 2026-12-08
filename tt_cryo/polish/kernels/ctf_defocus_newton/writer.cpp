#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t g1_addr  = get_arg_val<uint32_t>(0);
    const uint32_t g2_addr  = get_arg_val<uint32_t>(1);
    const uint32_t out_tile = get_arg_val<uint32_t>(2);
    const uint32_t k_len    = get_arg_val<uint32_t>(3);

    if (k_len == 0) return;

    constexpr uint32_t tile_bytes = 4096;
    constexpr auto g1_args = TensorAccessorArgs<0>();
    constexpr auto g2_args = TensorAccessorArgs<g1_args.next_compile_time_args_offset()>();

    const auto g1_acc = TensorAccessor(g1_args, g1_addr, tile_bytes);
    const auto g2_acc = TensorAccessor(g2_args, g2_addr, tile_bytes);

    cb_wait_front(16, 1);
    cb_wait_front(17, 1);
    noc_async_write_tile(out_tile, g1_acc, get_read_ptr(16));
    noc_async_write_tile(out_tile, g2_acc, get_read_ptr(17));
    noc_async_write_barrier();
    cb_pop_front(16, 1);
    cb_pop_front(17, 1);
}
