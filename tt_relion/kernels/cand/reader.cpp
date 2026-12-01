// cand: candidate compaction of d2 on chip. Core j scans tiles u in [u0, u0 + nu) of D (fp32 TILE [RT*32, OT*32])
// and emits (flat index r * OC + c, value bits) for every valid element with D[r, c] < thr[r] (IEEE order, exact,
// via integer keys: the RISC-V cores have no FPU) into its own row of OUT (uint32 RM [ncores, 2 CAP]). CNT[j, 0]
// is the core's total count; a total above CAP means overflow (host falls back to a full readback).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t key(uint32_t x) { return (x & 0x80000000u) ? ~x : (x | 0x80000000u); }
}  // namespace

void kernel_main() {
    constexpr auto d_args = TensorAccessorArgs<0>();
    constexpr auto t_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = c_args.next_compile_time_args_offset();
    constexpr uint32_t OT = get_compile_time_arg_val(base + 0), CAP = get_compile_time_arg_val(base + 1);
    constexpr uint32_t OC = get_compile_time_arg_val(base + 2), RV = get_compile_time_arg_val(base + 3);
    constexpr uint32_t CB_BASE = get_compile_time_arg_val(base + 4);
    constexpr uint32_t cb_d = CB_BASE + 0, cb_t = CB_BASE + 1, cb_o = CB_BASE + 2, cb_c = CB_BASE + 3;
    constexpr uint32_t TB = 4096, SB = 256;   // SB pairs per flush
    const auto sd = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0), TB);
    const auto st = TensorAccessor(t_args, get_common_arg_val<uint32_t>(1), 128);
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(2), CAP * 8);
    const auto sc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(3), 64);
    const uint32_t u0 = get_arg_val<uint32_t>(0), nu = get_arg_val<uint32_t>(1), slot = get_arg_val<uint32_t>(2);
    cb_reserve_back(cb_d, 2); cb_reserve_back(cb_t, 1); cb_reserve_back(cb_o, 1); cb_reserve_back(cb_c, 1);
    const uint32_t ld0 = get_write_ptr(cb_d), ld1 = ld0 + TB;
    const uint32_t lt = get_write_ptr(cb_t), lo = get_write_ptr(cb_o), lc = get_write_ptr(cb_c);
    const uint32_t* th = reinterpret_cast<const uint32_t*>(lt);
    uint32_t* stg = reinterpret_cast<uint32_t*>(lo);
    uint32_t tk[32];
    uint32_t total = 0, ns = 0, last_rt = 0xffffffffu;
    auto flush = [&](uint32_t n) {
        if (n && total + n <= CAP) {
            noc_async_write(lo, so.get_noc_addr(slot, total * 8), ((n * 8 + 63) / 64) * 64);
            noc_async_write_barrier();
        }
        total += n;
    };
    if (nu > 0) {
        last_rt = u0 / OT;
        noc_async_read_page(u0, sd, ld0);
        noc_async_read_page(last_rt, st, lt);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; ++r) tk[r] = key(th[r]);
    }
    for (uint32_t i_u = 0; i_u < nu; ++i_u) {
        const uint32_t u = u0 + i_u;
        const uint32_t rt = u / OT, ct = u % OT;
        const uint32_t cur_ld = (i_u & 1) ? ld1 : ld0;
        const uint32_t nxt_ld = (i_u & 1) ? ld0 : ld1;
        const bool has_nxt = (i_u + 1 < nu);
        if (has_nxt) noc_async_read_page(u + 1, sd, nxt_ld);
        const uint32_t* p = reinterpret_cast<const uint32_t*>(cur_ld);
        for (uint32_t f = 0; f < 4; ++f) {
            const uint32_t r_base = (f >> 1) * 16;
            const uint32_t r0 = rt * 32 + r_base;
            const uint32_t c0 = ct * 32 + (f & 1) * 16;
            if (r0 >= RV || c0 >= OC) continue;
            const uint32_t r_end = (r0 + 16 <= RV) ? 16 : (RV - r0);
            const uint32_t c_end = (c0 + 16 <= OC) ? 16 : (OC - c0);
            const uint32_t* fp = p + (f << 8);
            uint32_t row_off = r0 * OC + c0;
            for (uint32_t r = 0; r < r_end; ++r, fp += 16, row_off += OC) {
                const uint32_t thr_r = tk[r_base + r];
                for (uint32_t c = 0; c < c_end; ++c) {
                    const uint32_t v = fp[c];
                    if (key(v) < thr_r) {
                        stg[2 * ns] = row_off + c;
                        stg[2 * ns + 1] = v;
                        if (++ns == SB) { flush(ns); ns = 0; }
                    }
                }
            }
        }
        if (has_nxt) {
            const uint32_t nxt_rt = (u + 1) / OT;
            if (nxt_rt != last_rt) noc_async_read_page(nxt_rt, st, lt);
            noc_async_read_barrier();
            if (nxt_rt != last_rt) {
                for (uint32_t r = 0; r < 32; ++r) tk[r] = key(th[r]);
                last_rt = nxt_rt;
            }
        }
    }
    flush(ns);
    uint32_t* cw = reinterpret_cast<uint32_t*>(lc);
    for (uint32_t i = 0; i < 16; ++i) cw[i] = 0;
    cw[0] = total;
    noc_async_write(lc, sc.get_noc_addr(slot, 0), 64);
    noc_async_write_barrier();
}
