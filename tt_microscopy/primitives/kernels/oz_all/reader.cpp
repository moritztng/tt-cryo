// oz_all reader: computes all n Ozaki diagonals for an (RB x NB) output tile block in one pass over A and B
// per K-run, then streams the row/column scale tiles E[r, c] = 2^(ea[r] + eb[c] - 2n) for the fused oz_combine
// epilogue. B is transposed [n, O, K] (BT=1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto ea_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto eb_args = TensorAccessorArgs<ea_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = eb_args.next_compile_time_args_offset();
    constexpr uint32_t RB = get_compile_time_arg_val(base + 0);
    constexpr uint32_t NB = get_compile_time_arg_val(base + 1);
    constexpr uint32_t KR = get_compile_time_arg_val(base + 2);
    constexpr uint32_t NRUN = get_compile_time_arg_val(base + 3);
    constexpr uint32_t RT = get_compile_time_arg_val(base + 4);
    constexpr uint32_t OT = get_compile_time_arg_val(base + 5);
    constexpr uint32_t NCB = get_compile_time_arg_val(base + 6);
    constexpr uint32_t N = get_compile_time_arg_val(base + 7);
    constexpr uint32_t KT = KR * NRUN;
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_e = 2, cb_x = 3;
    constexpr uint32_t TB = 2048;

    const auto sa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0), TB);
    const auto sb = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1), TB);
    const auto sea = TensorAccessor(ea_args, get_common_arg_val<uint32_t>(2), 128);
    const auto seb = TensorAccessor(eb_args, get_common_arg_val<uint32_t>(3), 128);
    const uint32_t u0 = get_arg_val<uint32_t>(0), nu = get_arg_val<uint32_t>(1);

    cb_reserve_back(cb_x, RB + NB);
    const uint32_t xa_base = get_write_ptr(cb_x);
    const uint32_t xb_base = xa_base + RB * 128;

    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t rb = u / NCB, cbk = u % NCB;
        for (uint32_t run = 0; run < NRUN; ++run) {
            // Read all N digits of A for (rb, run): [N, RB, KR] tiles
            cb_reserve_back(cb_a, N * RB * KR);
            uint32_t pa = get_write_ptr(cb_a);
            for (uint32_t i = 0; i < N; ++i) {
                for (uint32_t r = 0; r < RB; ++r) {
                    const uint32_t row_off = (i * RT + rb * RB + r) * KT + run * KR;
                    for (uint32_t kk = 0; kk < KR; ++kk, pa += TB)
                        noc_async_read_page(row_off + kk, sa, pa);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_a, N * RB * KR);

            // Stream B one digit j at a time: [KR, NB] tiles (BT=1: B is [N, OT, KT])
            for (uint32_t j = 0; j < N; ++j) {
                cb_reserve_back(cb_b, KR * NB);
                uint32_t pb = get_write_ptr(cb_b);
                for (uint32_t kk = 0; kk < KR; ++kk) {
                    for (uint32_t c = 0; c < NB; ++c, pb += TB)
                        noc_async_read_page((j * OT + cbk * NB + c) * KT + run * KR + kk, sb, pb);
                }
                noc_async_read_barrier();
                cb_push_back(cb_b, KR * NB);
            }
        }

        // Epilogue scale tiles for this (RB x NB) block
        for (uint32_t r = 0; r < RB; ++r)
            noc_async_read_page(rb * RB + r, sea, xa_base + r * 128);
        for (uint32_t c = 0; c < NB; ++c)
            noc_async_read_page(cbk * NB + c, seb, xb_base + c * 128);
        noc_async_read_barrier();

        for (uint32_t r = 0; r < RB; ++r) {
            volatile tt_l1_ptr int32_t* ea = reinterpret_cast<volatile tt_l1_ptr int32_t*>(xa_base + r * 128);
            for (uint32_t c = 0; c < NB; ++c) {
                volatile tt_l1_ptr int32_t* eb = reinterpret_cast<volatile tt_l1_ptr int32_t*>(xb_base + c * 128);
                cb_reserve_back(cb_e, 1);
                volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_e));
                for (uint32_t rr = 0; rr < 32; ++rr) {
                    const int32_t er = ea[rr] + 127 - 2 * static_cast<int32_t>(N);
                    const uint32_t fr = (rr >> 4) * 512 + (rr & 15) * 16;
                    for (uint32_t cc = 0; cc < 32; ++cc)
                        p[fr + (cc >> 4) * 256 + (cc & 15)] = static_cast<uint32_t>(er + eb[cc]) << 23;
                }
                cb_push_back(cb_e, 1);
            }
        }
    }
}
