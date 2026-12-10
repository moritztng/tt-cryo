// shift_turn_combine writer: streams output tiles A[rt * KPT + kt] using pipelined noc_async_writes_flushed().
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t RT = get_common_arg_val<uint32_t>(1);
    const uint32_t KPT = get_common_arg_val<uint32_t>(2);
    const uint32_t RT_BLK = get_common_arg_val<uint32_t>(3);
    const uint32_t KT = get_common_arg_val<uint32_t>(4);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const auto out_gen = TensorAccessor(out_args, out_addr, 4096);
    constexpr uint32_t cb_out = 16, cb_zero = 17;
    const uint32_t zero_l1 = get_write_ptr(cb_zero);
    if (KPT > KT) {
        volatile uint32_t* zp = reinterpret_cast<volatile uint32_t*>(zero_l1);
        for (uint32_t i = 0; i < 1024; ++i) zp[i] = 0u;
    }

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t rg = u / KPT;
        const uint32_t kt = u % KPT;
        const uint32_t rt0 = rg * RT_BLK;
        const uint32_t rlen = (rt0 + RT_BLK <= RT) ? RT_BLK : (RT - rt0);
        if (kt >= KT) {
            for (uint32_t r = 0; r < rlen; ++r) {
                noc_async_write_tile((rt0 + r) * KPT + kt, out_gen, zero_l1);
            }
        } else {
            for (uint32_t r = 0; r < rlen; ++r) {
                cb_wait_front(cb_out, 1);
                noc_async_write_tile((rt0 + r) * KPT + kt, out_gen, get_read_ptr(cb_out));
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
    }
    noc_async_write_barrier();
}
