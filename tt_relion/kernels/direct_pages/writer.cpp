// direct_pages writer: writes [re_0..re_{W-1}, im_0..im_{W-1}, g] tiles for each (p, c) unit into DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t cb_g = 3, cb_out = 16;
    constexpr uint32_t PAGE = 4096;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t W = get_common_arg_val<uint32_t>(6);
    const uint32_t P_OUT = 2 * W + 1;

    const auto s_out = TensorAccessor(out_args, out_addr, PAGE);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);

    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t base = u * P_OUT;

        cb_wait_front(cb_g, 1);
        noc_async_write_tile(base + 2 * W, s_out, get_read_ptr(cb_g));
        noc_async_writes_flushed();
        cb_pop_front(cb_g, 1);

        for (uint32_t w = 0; w < W; ++w) {
            cb_wait_front(cb_out, 1);
            noc_async_write_tile(base + w, s_out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);

            cb_wait_front(cb_out, 1);
            noc_async_write_tile(base + W + w, s_out, get_read_ptr(cb_out));
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
