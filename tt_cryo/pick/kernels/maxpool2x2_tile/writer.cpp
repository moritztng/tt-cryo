// Writer for SFPU-accelerated exact bf16 2x2 max-pool: writes output tiles from cb_out to DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_out = get_compile_time_arg_val(base + 0);
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 1);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t otr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_otr = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, TILE_BYTES);
    for (uint32_t i = 0; i < n_otr; ++i) {
        const uint32_t otr = otr_start + i;
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(otr * ct_num + ct, s_out, get_read_ptr(cb_out));
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1);
        }
    }
}
