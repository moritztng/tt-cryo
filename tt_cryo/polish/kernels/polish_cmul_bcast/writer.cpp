#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t pr_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t pi_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr auto a0 = TensorAccessorArgs<0>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    const auto s_pr = TensorAccessor(a0, pr_addr, 4096);
    const auto s_pi = TensorAccessor(a1, pi_addr, 4096);

    for (uint32_t k = 0; k < num_t; ++k) {
        const uint32_t idx = start_t + k;
        cb_wait_front(16, 1);
        cb_wait_front(17, 1);
        noc_async_write_tile(idx, s_pr, get_read_ptr(16));
        noc_async_write_tile(idx, s_pi, get_read_ptr(17));
        noc_async_writes_flushed();
        cb_pop_front(16, 1);
        cb_pop_front(17, 1);
    }
    noc_async_write_barrier();
}
