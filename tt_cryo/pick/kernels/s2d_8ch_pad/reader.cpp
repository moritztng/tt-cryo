// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// On-device zero-padded 2x2 space-to-depth (8-ch padded) from raw bf16 micrograph (H, W)
// directly into HEIGHT_SHARDED L1 x_dev (1, 1, hs * ws, 8) with zero NoC writes.
// Uses aligned 32-bit interior row runs (4x unrolled) + 2-row DRAM double-buffering.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_r0 = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_r1 = get_compile_time_arg_val(base + 1);

    const uint32_t img_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_base = get_common_arg_val<uint32_t>(1);
    const int32_t H = static_cast<int32_t>(get_common_arg_val<uint32_t>(2));
    const int32_t W = static_cast<int32_t>(get_common_arg_val<uint32_t>(3));
    const uint32_t hs = get_common_arg_val<uint32_t>(4);
    const uint32_t ws = get_common_arg_val<uint32_t>(5);
    const int32_t y0 = static_cast<int32_t>(get_common_arg_val<uint32_t>(6));
    const int32_t x0 = static_cast<int32_t>(get_common_arg_val<uint32_t>(7));

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    const uint32_t dst_row_off = get_arg_val<uint32_t>(2);

    if (n_rows == 0) return;

    const uint32_t row_bytes = static_cast<uint32_t>(W) * 2u;
    const auto s_in = TensorAccessor(in_args, img_addr, row_bytes);

    cb_reserve_back(cb_r0, 1);
    cb_reserve_back(cb_r1, 1);
    const uint32_t l1_r0 = get_write_ptr(cb_r0);
    const uint32_t l1_r1 = get_write_ptr(cb_r1);
    const uint16_t* row0 = reinterpret_cast<const uint16_t*>(l1_r0);
    const uint16_t* row1 = reinterpret_cast<const uint16_t*>(l1_r1);
    const uint32_t* row0_32 = reinterpret_cast<const uint32_t*>(l1_r0);
    const uint32_t* row1_32 = reinterpret_cast<const uint32_t*>(l1_r1);

    const uint32_t total_out = hs * ws;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_base + dst_row_off * 16u);
    const uint32_t valid_rows =
        (r_start < total_out) ? ((total_out - r_start < n_rows) ? (total_out - r_start) : n_rows) : 0u;

    const bool x0_even = ((x0 & 1) == 0);
    // Compute ox bounds for the fast interior run: 0 <= x0 + 2*ox and x0 + 2*ox + 1 < W
    const int32_t ox_in_lo_i = (x0 < 0) ? ((-x0 + 1) >> 1) : 0;
    const int32_t ox_in_hi_i = (W - 1 - x0) > 0 ? ((W - 1 - x0) >> 1) : 0;
    const uint32_t ox_in_lo = (ox_in_lo_i > static_cast<int32_t>(ws)) ? ws : static_cast<uint32_t>(ox_in_lo_i);
    const uint32_t ox_in_hi = (ox_in_hi_i > static_cast<int32_t>(ws)) ? ws : static_cast<uint32_t>(ox_in_hi_i);

    uint32_t oy = r_start / ws;
    uint32_t ox = r_start - oy * ws;
    uint32_t k = 0;

    while (k < valid_rows) {
        const uint32_t row_rem = ws - ox;
        const uint32_t tot_rem = valid_rows - k;
        const uint32_t run = (row_rem < tot_rem) ? row_rem : tot_rem;
        const uint32_t ox_end = ox + run;

        const int32_t iy0 = y0 + static_cast<int32_t>(oy << 1);
        const int32_t iy1 = iy0 + 1;
        const bool valid_y0 = (iy0 >= 0 && iy0 < H);
        const bool valid_y1 = (iy1 >= 0 && iy1 < H);

        if (valid_y0) noc_async_read_page(static_cast<uint32_t>(iy0), s_in, l1_r0);
        if (valid_y1) noc_async_read_page(static_cast<uint32_t>(iy1), s_in, l1_r1);
        if (valid_y0 || valid_y1) noc_async_read_barrier();

        if (!valid_y0 && !valid_y1) {
            uint32_t* d = dst32 + (k << 2);
            for (uint32_t i = 0; i < run; ++i, d += 4) {
                d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
            }
        } else {
            uint32_t cur_ox = ox;
            uint32_t* d = dst32 + (k << 2);

            // 1. Left border (cur_ox < ox_in_lo)
            const uint32_t left_end = (ox_end < ox_in_lo) ? ox_end : ox_in_lo;
            for (; cur_ox < left_end; ++cur_ox, d += 4) {
                const int32_t ix0 = x0 + static_cast<int32_t>(cur_ox << 1);
                uint32_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                if (valid_y0) {
                    if (ix0 >= 0 && ix0 < W) p00 = row0[ix0];
                    if (ix0 + 1 >= 0 && ix0 + 1 < W) p01 = row0[ix0 + 1];
                }
                if (valid_y1) {
                    if (ix0 >= 0 && ix0 < W) p10 = row1[ix0];
                    if (ix0 + 1 >= 0 && ix0 + 1 < W) p11 = row1[ix0 + 1];
                }
                d[0] = p00 | (p01 << 16);
                d[1] = p10 | (p11 << 16);
                d[2] = 0u;
                d[3] = 0u;
            }

            // 2. Fast interior run (ox_in_lo <= cur_ox < ox_in_hi)
            const uint32_t mid_end = (ox_end < ox_in_hi) ? ox_end : ox_in_hi;
            if (cur_ox < mid_end) {
                if (x0_even && valid_y0 && valid_y1) {
                    const uint32_t w_off = static_cast<uint32_t>((x0 >> 1) + static_cast<int32_t>(cur_ox));
                    const uint32_t* s0 = row0_32 + w_off;
                    const uint32_t* s1 = row1_32 + w_off;
                    uint32_t cnt = mid_end - cur_ox;
                    while (cnt >= 4u) {
                        const uint32_t a0 = s0[0], b0 = s1[0];
                        const uint32_t a1 = s0[1], b1 = s1[1];
                        const uint32_t a2 = s0[2], b2 = s1[2];
                        const uint32_t a3 = s0[3], b3 = s1[3];
                        d[0] = a0; d[1] = b0; d[2] = 0u; d[3] = 0u;
                        d[4] = a1; d[5] = b1; d[6] = 0u; d[7] = 0u;
                        d[8] = a2; d[9] = b2; d[10] = 0u; d[11] = 0u;
                        d[12] = a3; d[13] = b3; d[14] = 0u; d[15] = 0u;
                        s0 += 4; s1 += 4; d += 16; cnt -= 4u;
                    }
                    while (cnt > 0u) {
                        d[0] = *s0++; d[1] = *s1++; d[2] = 0u; d[3] = 0u;
                        d += 4; --cnt;
                    }
                    cur_ox = mid_end;
                } else {
                    for (; cur_ox < mid_end; ++cur_ox, d += 4) {
                        const int32_t ix0 = x0 + static_cast<int32_t>(cur_ox << 1);
                        d[0] = valid_y0 ? (static_cast<uint32_t>(row0[ix0]) | (static_cast<uint32_t>(row0[ix0 + 1]) << 16)) : 0u;
                        d[1] = valid_y1 ? (static_cast<uint32_t>(row1[ix0]) | (static_cast<uint32_t>(row1[ix0 + 1]) << 16)) : 0u;
                        d[2] = 0u;
                        d[3] = 0u;
                    }
                }
            }

            // 3. Right border (cur_ox < ox_end)
            for (; cur_ox < ox_end; ++cur_ox, d += 4) {
                const int32_t ix0 = x0 + static_cast<int32_t>(cur_ox << 1);
                uint32_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
                if (valid_y0) {
                    if (ix0 >= 0 && ix0 < W) p00 = row0[ix0];
                    if (ix0 + 1 >= 0 && ix0 + 1 < W) p01 = row0[ix0 + 1];
                }
                if (valid_y1) {
                    if (ix0 >= 0 && ix0 < W) p10 = row1[ix0];
                    if (ix0 + 1 >= 0 && ix0 + 1 < W) p11 = row1[ix0 + 1];
                }
                d[0] = p00 | (p01 << 16);
                d[1] = p10 | (p11 << 16);
                d[2] = 0u;
                d[3] = 0u;
            }
        }

        k += run;
        ox = ox_end;
        if (ox == ws) {
            ox = 0;
            ++oy;
        }
    }

    for (uint32_t i = valid_rows; i < n_rows; ++i) {
        uint32_t* d = dst32 + (i << 2);
        d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
    }
}
