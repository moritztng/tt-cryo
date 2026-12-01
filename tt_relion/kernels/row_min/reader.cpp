// row_min: exact IEEE-754 float32 row minimum of D (fp32 TILE [RT*32, OT*32]) across [0, OC) columns.
// Units u = rt * NB + b split each tile-row rt into NB contiguous column-tile blocks; dual RISC-V cores
// (reader + writer) each handle half of the core's units, writing 32 exact float32 minima (128 B) to
// OUT (fp32 RM [RT * NB, 32]) page u. Exact order via integer keys (no FPU needed on RISC-V).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t key(uint32_t x) { return (x & 0x80000000u) ? ~x : (x | 0x80000000u); }
}  // namespace

void kernel_main() {
    constexpr auto d_args = TensorAccessorArgs<0>();
    constexpr auto o_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = o_args.next_compile_time_args_offset();
    constexpr uint32_t OT = get_compile_time_arg_val(base + 0);
    constexpr uint32_t OC = get_compile_time_arg_val(base + 1);
    constexpr uint32_t NB = get_compile_time_arg_val(base + 2);
    constexpr uint32_t CB_BASE = get_compile_time_arg_val(base + 3);
    constexpr uint32_t cb_d = CB_BASE + 0, cb_o = CB_BASE + 1;
    constexpr uint32_t TB = 4096;
    const auto sd = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0), TB);
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1), 128);
    const uint32_t u0 = get_arg_val<uint32_t>(0), nu = get_arg_val<uint32_t>(1);
    cb_reserve_back(cb_d, 2);
    cb_reserve_back(cb_o, 1);
    const uint32_t ld0 = get_write_ptr(cb_d), ld1 = ld0 + TB;
    const uint32_t lo = get_write_ptr(cb_o);
    uint32_t* out = reinterpret_cast<uint32_t*>(lo);
    uint32_t mkey[32], mval[32];

    for (uint32_t i_u = 0; i_u < nu; ++i_u) {
        const uint32_t u = u0 + i_u;
        const uint32_t rt = u / NB, b = u % NB;
        const uint32_t ct0 = (b * OT) / NB;
        const uint32_t ct1 = ((b + 1) * OT) / NB;
        for (uint32_t r = 0; r < 32; ++r) {
            mkey[r] = 0xff800000u;  // key(+inf)
            mval[r] = 0x7f800000u;  // +inf
        }
        if (ct0 < ct1) {
            noc_async_read_page(rt * OT + ct0, sd, ld0);
            noc_async_read_barrier();
        }
        for (uint32_t ct = ct0; ct < ct1; ++ct) {
            const uint32_t idx = ct - ct0;
            const uint32_t cur_ld = (idx & 1) ? ld1 : ld0;
            const uint32_t nxt_ld = (idx & 1) ? ld0 : ld1;
            const bool has_nxt = (ct + 1 < ct1);
            if (has_nxt) noc_async_read_page(rt * OT + ct + 1, sd, nxt_ld);
            const uint32_t* p = reinterpret_cast<const uint32_t*>(cur_ld);
            for (uint32_t f = 0; f < 4; ++f) {
                const uint32_t r_base = (f >> 1) * 16;
                const uint32_t c0 = ct * 32 + (f & 1) * 16;
                if (c0 >= OC) continue;
                const uint32_t c_end = (c0 + 16 <= OC) ? 16 : (OC - c0);
                const uint32_t* fp = p + (f << 8);
                for (uint32_t r = 0; r < 16; ++r, fp += 16) {
                    uint32_t mk = mkey[r_base + r], mv = mval[r_base + r];
                    for (uint32_t c = 0; c < c_end; ++c) {
                        const uint32_t v = fp[c];
                        const uint32_t k = key(v);
                        if (k < mk) {
                            mk = k;
                            mv = v;
                        }
                    }
                    mkey[r_base + r] = mk;
                    mval[r_base + r] = mv;
                }
            }
            if (has_nxt) noc_async_read_barrier();
        }
        for (uint32_t r = 0; r < 32; ++r) out[r] = mval[r];
        noc_async_write(lo, so.get_noc_addr(u), 128);
        noc_async_write_barrier();
    }
}
