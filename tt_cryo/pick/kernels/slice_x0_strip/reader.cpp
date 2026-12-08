// Fast 110-core ROW_MAJOR row-strip copy: x0_wide (1, 1, hh0, hw0*4) bf16 [yi0:yi1] -> xs_wide (1, 1, sh_e, hw0*4) bf16.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(base + 0);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t row_bytes = get_common_arg_val<uint32_t>(2);
    const uint32_t yi0 = get_common_arg_val<uint32_t>(3);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, row_bytes);
    const auto s_out = TensorAccessor(out_args, out_addr, row_bytes);

    cb_reserve_back(cb_tmp, 1);
    const uint32_t l1_addr = get_write_ptr(cb_tmp);

    for (uint32_t i = 0; i < n_rows; ++i) {
        const uint32_t r = r_start + i;
        noc_async_read_page(yi0 + r, s_in, l1_addr);
        noc_async_read_barrier();
        noc_async_write_page(r, s_out, l1_addr);
        noc_async_write_barrier();
    }
}
