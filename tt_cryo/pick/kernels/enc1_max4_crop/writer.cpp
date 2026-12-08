#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_out = get_compile_time_arg_val(base + 0);
    constexpr uint32_t nc_out = get_compile_time_arg_val(base + 1);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tr_valid_start = get_common_arg_val<uint32_t>(1);
    const uint32_t tr_valid_end = get_common_arg_val<uint32_t>(2);
    const uint32_t out_tr_base = get_common_arg_val<uint32_t>(3);

    const uint32_t core_tr_start = get_arg_val<uint32_t>(0);
    const uint32_t core_n_tr = get_arg_val<uint32_t>(1);
    if (core_n_tr == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, 2048u);

    for (uint32_t lt = 0; lt < core_n_tr; ++lt) {
        const uint32_t tr = core_tr_start + lt;
        if (tr < tr_valid_start || tr >= tr_valid_end) continue;
        const uint32_t out_tr = out_tr_base + (tr - tr_valid_start);
        for (uint32_t tc = 0; tc < nc_out; ++tc) {
            cb_wait_front(cb_out, 1);
            noc_async_write_page(out_tr * nc_out + tc, s_out, get_read_ptr(cb_out));
            noc_async_write_barrier();
            cb_pop_front(cb_out, 1);
        }
    }
}
