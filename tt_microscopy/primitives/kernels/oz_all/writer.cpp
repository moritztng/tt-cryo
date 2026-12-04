// oz_all writer: writes (hi, lo) fp32 TILE [RT*32, OT*32] for each (RB x NB) block u.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto l_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = l_args.next_compile_time_args_offset();
    constexpr uint32_t RB = get_compile_time_arg_val(base + 0);
    constexpr uint32_t NB = get_compile_time_arg_val(base + 1);
    constexpr uint32_t OT = get_compile_time_arg_val(base + 2);
    constexpr uint32_t NCB = get_compile_time_arg_val(base + 3);
    constexpr uint32_t cb_hi = 16, cb_lo = 17, TB = 4096;

    const auto sh = TensorAccessor(h_args, get_common_arg_val<uint32_t>(0), TB);
    const auto sl = TensorAccessor(l_args, get_common_arg_val<uint32_t>(1), TB);
    const uint32_t u0 = get_arg_val<uint32_t>(0), nu = get_arg_val<uint32_t>(1);

    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t rb = u / NCB, cbk = u % NCB;
        for (uint32_t r = 0; r < RB; ++r) {
            const uint32_t row_off = (rb * RB + r) * OT + cbk * NB;
            for (uint32_t c = 0; c < NB; ++c) {
                cb_wait_front(cb_hi, 1);
                cb_wait_front(cb_lo, 1);
                noc_async_write_page(row_off + c, sh, get_read_ptr(cb_hi));
                noc_async_write_page(row_off + c, sl, get_read_ptr(cb_lo));
                noc_async_writes_flushed();
                cb_pop_front(cb_hi, 1);
                cb_pop_front(cb_lo, 1);
            }
        }
    }
    noc_async_write_barrier();
}
