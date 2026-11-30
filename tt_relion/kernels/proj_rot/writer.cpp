// proj_rot writer: orientation o, chunk c -> pages 2 (o NC + c) (re) and + 1 (im) of the fp32 [2 O NC, 1024] output.
// T > 0 (the direct squared difference): orientation o -> pages o T .. o T + T - 1 of the fp32 [O T, 1024] output, the
// lane sums of translation t. FOLD: the 1,024 lane sums of a translation are added here instead, exactly, as a
// 64-bit integer in units of 2^-40 (32-bit halves; the lanes are non-negative float32), and orientation o is one
// 256 B page of the uint32 [O, 64] output: words 2 t, 2 t + 1 = low, high half, word 63 != 0 if a lane was negative,
// not finite or 8,192 and more (the sum would not fit). NG groups of T translations: output row (o NG + g) T + t, and
// with FOLD orientation o is one page of 64 NG words, 64 per group.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr uint32_t NC = get_compile_time_arg_val(o_args.next_compile_time_args_offset());
    constexpr uint32_t DIRECT = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t FOLD = get_compile_time_arg_val(o_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t cb_out = 16, cb_fold = 18, PAGE = 4096;
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t no = get_arg_val<uint32_t>(1);
    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NG = DIRECT ? get_arg_val<uint32_t>(4) : 1;
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), FOLD ? 256 * NG : PAGE);
    for (uint32_t u = o0 * NG; T && u < (o0 + no) * NG; ++u) {
        const uint32_t o = u / NG, g = u % NG;
        cb_wait_front(cb_out, T);
        const uint32_t rd = get_read_ptr(cb_out);
        if (FOLD) {
            volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd);
            const uint32_t fl1 = get_write_ptr(cb_fold) + 256 * g;
            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fl1);
            uint32_t bad = 0;
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t lo = 0, hi = 0;
                for (uint32_t k = 0; k < 1024; ++k) {
                    const uint32_t b = in[t * 1024 + k];
                    if ((b << 1) == 0) continue;
                    const uint32_t e = b >> 23;     // with the sign bit: a negative lane reads 256 and more
                    if (e > 139) {
                        bad = 1;
                        continue;
                    }
                    const uint32_t m = (b & 0x7fffffu) | 0x800000u;     // value = m 2^(e - 150) = m 2^(e - 110) units
                    if (e >= 110) {
                        const uint32_t sh = e - 110;                    // 0 .. 29
                        const uint32_t al = m << sh;
                        lo += al;
                        hi += (sh > 8 ? m >> (32 - sh) : 0) + (lo < al ? 1 : 0);
                    } else if (e > 86) {
                        const uint32_t al = m >> (110 - e);
                        lo += al;
                        hi += lo < al ? 1 : 0;
                    }
                }
                f[2 * t] = lo;
                f[2 * t + 1] = hi;
            }
            f[63] = bad;
            if (g + 1 == NG) noc_async_write_page(o, so, get_write_ptr(cb_fold));
        } else {
            for (uint32_t t = 0; t < T; ++t) noc_async_write_page(u * T + t, so, rd + t * PAGE);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, T);
    }
    for (uint32_t u = o0 * NC; !T && u < (o0 + no) * NC; ++u) {
        cb_wait_front(cb_out, 2);
        const uint32_t rd = get_read_ptr(cb_out);
        noc_async_write_page(2 * u, so, rd);
        noc_async_write_page(2 * u + 1, so, rd + PAGE);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 2);
    }
    noc_async_write_barrier();
}
