// 220-RISC pure-DMA DRAM TILE_LAYOUT row-strip [yi0..yi1) -> L1 HEIGHT_SHARDED TILE_LAYOUT.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(base + 1);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_l1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t in_tr_base = get_common_arg_val<uint32_t>(2);  // yi0 * (W / 32)

    const uint32_t local_start = get_arg_val<uint32_t>(0);
    const uint32_t global_tr_start = get_arg_val<uint32_t>(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(2);
    if (n_tr == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, tile_bytes);
    const uint32_t row_bytes = ct_num * tile_bytes;

    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t page0 = (in_tr_base + global_tr_start + i) * ct_num;
        uint32_t dst = out_l1_addr + (local_start + i) * row_bytes;
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            noc_async_read_page(page0 + ct, s_in, dst);
            dst += tile_bytes;
        }
    }
    noc_async_read_barrier();
}
