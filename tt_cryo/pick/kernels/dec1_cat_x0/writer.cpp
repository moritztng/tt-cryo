#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_h = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_x0_tile = get_compile_time_arg_val(base + 1);
    constexpr uint32_t nc_h = get_compile_time_arg_val(base + 2);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_tr = get_arg_val<uint32_t>(1);
    if (n_tr == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, 1088u);
    const uint32_t nc_out = nc_h + 1u;

    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t out_page0 = (tr_start + i) * nc_out;
        cb_wait_front(cb_h, nc_h);
        uint32_t h_src = get_read_ptr(cb_h);
        for (uint32_t c = 0; c < nc_h; ++c) {
            noc_async_write_page(out_page0 + c, s_out, h_src);
            h_src += 1088u;
        }
        noc_async_write_barrier();
        cb_pop_front(cb_h, nc_h);

        cb_wait_front(cb_x0_tile, 1);
        noc_async_write_page(out_page0 + nc_h, s_out, get_read_ptr(cb_x0_tile));
        noc_async_write_barrier();
        cb_pop_front(cb_x0_tile, 1);
    }
}
