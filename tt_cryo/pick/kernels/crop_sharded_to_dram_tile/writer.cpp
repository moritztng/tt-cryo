// 220-RISC pure-DMA halo-crop from L1 HEIGHT_SHARDED TILE_LAYOUT -> DRAM TILE_LAYOUT.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(base + 1);

    const uint32_t in_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tr_valid_start = get_common_arg_val<uint32_t>(2);
    const uint32_t out_tr_base = get_common_arg_val<uint32_t>(3);

    const uint32_t local_start = get_arg_val<uint32_t>(0);
    const uint32_t strip_tr_start = get_arg_val<uint32_t>(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(2);
    if (n_tr == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, tile_bytes);
    const uint32_t row_bytes = ct_num * tile_bytes;

    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t out_tr = out_tr_base + (strip_tr_start + i - tr_valid_start);
        const uint32_t page0 = out_tr * ct_num;
        uint32_t src = in_l1_addr + (local_start + i) * row_bytes;
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            noc_async_write_page(page0 + ct, s_out, src);
            src += tile_bytes;
        }
    }
    noc_async_write_barrier();
}
