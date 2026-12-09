// shift_turn_combine_reim reader:
// Reads only U [nb, K] (NO V!), half-width x_half/y_half [32, K/2], params [RT, 128], and optional col-scale s [KT, 32].
// Each unit u is (rg, q) where q in [0, KT_HALF + KT_PAD_TAIL):
//   for q < KT_HALF: c = q / WT, wt = q % WT, kt_re = c * 2 * WT + wt, kt_im = kt_re + WT.
//   Produces 2 output tiles (re, im) per row-tile r in [0, rlen) while computing cos(th), sin(th) ONCE!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void expand_row_bcast(const uint32_t* src32, uint32_t* dst_tile) {
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t v0 = src32[r];
        const uint32_t v1 = src32[16 + r];
        uint32_t* f0 = dst_tile + r * 16;
        uint32_t* f1 = f0 + 256;
        uint32_t* f2 = f0 + 512;
        uint32_t* f3 = f0 + 768;
        for (uint32_t c = 0; c < 16; ++c) {
            f0[c] = v0;
            f1[c] = v0;
            f2[c] = v1;
            f3[c] = v1;
        }
    }
}

static inline void expand_col_bcast(const uint32_t* src32, uint32_t* dst_tile) {
    // Column broadcast: row r, col c gets src32[c].
    // Face 0 (cols 0..15, rows 0..15) and Face 2 (cols 0..15, rows 16..31) get src32[0..15]
    // Face 1 (cols 16..31, rows 0..15) and Face 3 (cols 16..31, rows 16..31) get src32[16..31]
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t* f0 = dst_tile + r * 16;
        uint32_t* f1 = f0 + 256;
        uint32_t* f2 = f0 + 512;
        uint32_t* f3 = f0 + 768;
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t v0 = src32[c];
            const uint32_t v1 = src32[16 + c];
            f0[c] = v0;
            f2[c] = v0;
            f1[c] = v1;
            f3[c] = v1;
        }
    }
}

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto u_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t u_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t RT = get_common_arg_val<uint32_t>(5);
    const uint32_t KT = get_common_arg_val<uint32_t>(6);
    const uint32_t KPT = get_common_arg_val<uint32_t>(7);
    const uint32_t WT = get_common_arg_val<uint32_t>(8);
    const uint32_t NBT = get_common_arg_val<uint32_t>(9);
    const uint32_t RT_BLK = get_common_arg_val<uint32_t>(10);
    const uint32_t HAS_S = get_common_arg_val<uint32_t>(11);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const uint32_t KT_HALF = KT / 2;
    const uint32_t Q_TOT = KT_HALF + (KPT - KT);

    const auto x_gen = TensorAccessor(x_args, x_addr, 4096);
    const auto y_gen = TensorAccessor(y_args, y_addr, 4096);
    const auto u_gen = TensorAccessor(u_args, u_addr, 4096);
    const auto p_gen = TensorAccessor(p_args, p_addr, 512);
    const auto s_gen = TensorAccessor(s_args, s_addr, 128);

    constexpr uint32_t cb_xy = 0, cb_u = 1, cb_par = 2, cb_pbuf = 3, cb_s = 4, cb_sbuf = 5;
    const uint32_t pbuf_l1 = get_write_ptr(cb_pbuf);
    const uint32_t* pbuf = reinterpret_cast<const uint32_t*>(pbuf_l1);
    const uint32_t sbuf_l1 = get_write_ptr(cb_sbuf);
    const uint32_t* sbuf = reinterpret_cast<const uint32_t*>(sbuf_l1);

    uint32_t loaded_rg = 0xffffffffu;
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t rg = u / Q_TOT;
        const uint32_t q = u % Q_TOT;
        const uint32_t rt0 = rg * RT_BLK;
        const uint32_t rlen = (rt0 + RT_BLK <= RT) ? RT_BLK : (RT - rt0);

        if (rg != loaded_rg) {
            cb_reserve_back(cb_par, 4 * rlen);
            uint32_t* par_dst = reinterpret_cast<uint32_t*>(get_write_ptr(cb_par));
            for (uint32_t r = 0; r < rlen; ++r) {
                noc_async_read_page(rt0 + r, p_gen, pbuf_l1 + r * 512);
            }
            noc_async_read_barrier();
            for (uint32_t r = 0; r < rlen; ++r) {
                const uint32_t* pr = pbuf + r * 128;
                expand_row_bcast(pr + 0,  par_dst + (4 * r + 0) * 1024);
                expand_row_bcast(pr + 32, par_dst + (4 * r + 1) * 1024);
                expand_row_bcast(pr + 64, par_dst + (4 * r + 2) * 1024);
                expand_row_bcast(pr + 96, par_dst + (4 * r + 3) * 1024);
            }
            cb_push_back(cb_par, 4 * rlen);
            loaded_rg = rg;
        }

        if (q >= KT_HALF) continue;

        const uint32_t c = q / WT;
        const uint32_t wt = q % WT;
        const uint32_t kt_re = c * (2 * WT) + wt;
        const uint32_t kt_im = kt_re + WT;

        cb_reserve_back(cb_xy, 2);
        const uint32_t xy_l1 = get_write_ptr(cb_xy);
        noc_async_read_tile(q, x_gen, xy_l1);
        noc_async_read_tile(q, y_gen, xy_l1 + 4096);
        if (HAS_S) {
            noc_async_read_page(kt_re, s_gen, sbuf_l1);
            noc_async_read_page(kt_im, s_gen, sbuf_l1 + 128);
        }
        if (NBT == 1) {
            cb_reserve_back(cb_u, 2);
            const uint32_t u_l1 = get_write_ptr(cb_u);
            noc_async_read_tile(kt_re, u_gen, u_l1);
            noc_async_read_tile(kt_im, u_gen, u_l1 + 4096);
            noc_async_read_barrier();
            if (HAS_S) {
                cb_reserve_back(cb_s, 2);
                uint32_t* s_dst = reinterpret_cast<uint32_t*>(get_write_ptr(cb_s));
                expand_col_bcast(sbuf, s_dst);
                expand_col_bcast(sbuf + 32, s_dst + 1024);
                cb_push_back(cb_s, 2);
            }
            cb_push_back(cb_xy, 2);
            cb_push_back(cb_u, 2);
        } else {
            noc_async_read_barrier();
            if (HAS_S) {
                cb_reserve_back(cb_s, 2);
                uint32_t* s_dst = reinterpret_cast<uint32_t*>(get_write_ptr(cb_s));
                expand_col_bcast(sbuf, s_dst);
                expand_col_bcast(sbuf + 32, s_dst + 1024);
                cb_push_back(cb_s, 2);
            }
            cb_push_back(cb_xy, 2);
            for (uint32_t r = 0; r < rlen; ++r) {
                const uint32_t nbt = (rt0 + r) % NBT;
                const uint32_t base = nbt * KT;
                cb_reserve_back(cb_u, 2);
                const uint32_t u_l1 = get_write_ptr(cb_u);
                noc_async_read_tile(base + kt_re, u_gen, u_l1);
                noc_async_read_tile(base + kt_im, u_gen, u_l1 + 4096);
                noc_async_read_barrier();
                cb_push_back(cb_u, 2);
            }
        }
    }
}
