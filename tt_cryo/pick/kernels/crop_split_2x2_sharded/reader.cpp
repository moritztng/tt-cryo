// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Single-pass HEIGHT_SHARDED (TILE or ROW_MAJOR) -> (c0: L1 RM, c1: DRAM 4KB-page RM)
// border-crop + 2x2 sub-phase split for 128-ch bf16 Topaz dense s=8.
// When SRC_IS_RM==1, issues pipelined 256B NoC reads directly into c0 and double-buffered
// 4 KB staging with zero CPU copies and zero tile-face unpacking.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto c1_args = TensorAccessorArgs<0>();
    constexpr uint32_t base      = c1_args.next_compile_time_args_offset();
    constexpr uint32_t cb_trow   = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_stg    = get_compile_time_arg_val(base + 1);
    constexpr uint32_t PAGE_4KB  = get_compile_time_arg_val(base + 2);
    constexpr uint32_t SRC_IS_RM = get_compile_time_arg_val(base + 3);

    const uint32_t p_start       = get_arg_val<uint32_t>(0);
    const uint32_t p_count       = get_arg_val<uint32_t>(1);
    const uint32_t local_row_off = get_arg_val<uint32_t>(2);
    if (p_count == 0) return;

    const uint32_t src_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t c0_addr     = get_common_arg_val<uint32_t>(1);
    const uint32_t c1_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t hw          = get_common_arg_val<uint32_t>(3);
    const uint32_t crop        = get_common_arg_val<uint32_t>(4);
    const uint32_t ch          = get_common_arg_val<uint32_t>(5);
    const uint32_t cw          = get_common_arg_val<uint32_t>(6);
    const uint32_t tr_per_core = get_common_arg_val<uint32_t>(7);

    constexpr uint32_t ROW_BYTES  = 256;   // 128 bf16
    constexpr uint32_t TROW_BYTES = 8192;  // 4 tiles * 2048 B
    constexpr uint32_t STG_BATCH  = 16;    // 4096 B

    const auto s_c1 = TensorAccessor(c1_args, c1_addr, PAGE_4KB ? 4096u : ROW_BYTES);
    const uint32_t stg0_l1  = get_write_ptr(cb_stg);
    const uint32_t stg1_l1  = stg0_l1 + STG_BATCH * ROW_BYTES;
    const uint32_t sub_px   = ch * cw;

    uint32_t sub = p_start / sub_px;
    uint32_t rem = p_start - sub * sub_px;
    uint32_t oy  = rem / cw;
    uint32_t ox  = rem - oy * cw;
    const uint32_t c0_base = c0_addr + local_row_off * ROW_BYTES;

    if constexpr (SRC_IS_RM == 1) {
        const uint32_t per_h_in = tr_per_core << 5;
        uint32_t pix0 = (crop + (oy << 1)) * hw + (crop + (ox << 1) + sub);
        uint32_t sc0  = pix0 / per_h_in;
        uint32_t r0   = pix0 - sc0 * per_h_in;
        uint32_t pix1 = pix0 + hw;
        uint32_t sc1  = pix1 / per_h_in;
        uint32_t r1   = pix1 - sc1 * per_h_in;

        uint32_t done = 0;
        uint32_t buf_idx = 0;
        bool inflight = false;
        while (done < p_count) {
            const uint32_t n = (p_count - done) < STG_BATCH ? (p_count - done) : STG_BATCH;
            const uint32_t cur_stg = (buf_idx & 1u) ? stg1_l1 : stg0_l1;
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t xy0 = get_common_arg_val<uint32_t>(8 + sc0);
                const uint32_t xy1 = get_common_arg_val<uint32_t>(8 + sc1);
                noc_async_read(
                    get_noc_addr(xy0 >> 16, xy0 & 0xFFFFu, src_addr + r0 * ROW_BYTES),
                    c0_base + (done + k) * ROW_BYTES,
                    ROW_BYTES
                );
                noc_async_read(
                    get_noc_addr(xy1 >> 16, xy1 & 0xFFFFu, src_addr + r1 * ROW_BYTES),
                    cur_stg + k * ROW_BYTES,
                    ROW_BYTES
                );
                if (++ox == cw) {
                    ox = 0;
                    if (++oy == ch) {
                        oy = 0;
                        ++sub;
                    }
                    pix0 = (crop + (oy << 1)) * hw + (crop + sub);
                    sc0  = pix0 / per_h_in;
                    r0   = pix0 - sc0 * per_h_in;
                    pix1 = pix0 + hw;
                    sc1  = pix1 / per_h_in;
                    r1   = pix1 - sc1 * per_h_in;
                } else {
                    r0 += 2;
                    if (r0 >= per_h_in) { r0 -= per_h_in; ++sc0; }
                    r1 += 2;
                    if (r1 >= per_h_in) { r1 -= per_h_in; ++sc1; }
                }
            }
            noc_async_read_barrier();
            if constexpr (PAGE_4KB == 1) {
                if (inflight) noc_async_write_barrier();
                noc_async_write_page((p_start + done) >> 4, s_c1, cur_stg);
                inflight = true;
                ++buf_idx;
            } else {
                for (uint32_t k = 0; k < n; ++k) {
                    noc_async_write_page(p_start + done + k, s_c1, cur_stg + k * ROW_BYTES);
                }
                noc_async_write_barrier();
            }
            done += n;
        }
        if (inflight) noc_async_write_barrier();
        return;
    }

    const uint32_t trow0_l1 = get_write_ptr(cb_trow);
    const uint32_t trow1_l1 = trow0_l1 + TROW_BYTES;
    uint32_t last_tr0 = 0xFFFFFFFFu;
    uint32_t last_tr1 = 0xFFFFFFFFu;

    auto issue_tr = [&](uint32_t tr, uint32_t dst_l1) {
        const uint32_t src_core = tr / tr_per_core;
        const uint32_t local_tr = tr - src_core * tr_per_core;
        const uint32_t xy = get_common_arg_val<uint32_t>(8 + src_core);
        const uint64_t noc_src = get_noc_addr(xy >> 16, xy & 0xFFFFu, src_addr + (local_tr << 13));
        noc_async_read(noc_src, dst_l1, TROW_BYTES);
    };

    auto unpack_from = [&](uint32_t trow_l1, uint32_t r_in_t, uint32_t dst_addr) {
        const uint32_t face_y = r_in_t >> 4;
        const uint32_t fy = r_in_t & 15u;
        const uint32_t f0_off = (face_y << 10) + (fy << 5);
        const uint32_t f1_off = f0_off + 512u;
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(dst_addr);
        for (uint32_t tc = 0; tc < 4; ++tc) {
            const uint32_t tb = trow_l1 + (tc << 11);
            const uint64_t* s0 = reinterpret_cast<const uint64_t*>(tb + f0_off);
            const uint64_t* s1 = reinterpret_cast<const uint64_t*>(tb + f1_off);
            dst64[0] = s0[0]; dst64[1] = s0[1]; dst64[2] = s0[2]; dst64[3] = s0[3];
            dst64[4] = s1[0]; dst64[5] = s1[1]; dst64[6] = s1[2]; dst64[7] = s1[3];
            dst64 += 8;
        }
    };

    uint32_t done = 0;
    uint32_t buf_idx = 0;
    bool inflight = false;
    while (done < p_count) {
        const uint32_t n = (p_count - done) < STG_BATCH ? (p_count - done) : STG_BATCH;
        const uint32_t cur_stg = (buf_idx & 1u) ? stg1_l1 : stg0_l1;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t iy0 = crop + (oy << 1);
            const uint32_t ix  = crop + (ox << 1) + sub;
            const uint32_t pix0 = iy0 * hw + ix;
            const uint32_t pix1 = pix0 + hw;
            const uint32_t tr0 = pix0 >> 5;
            const uint32_t tr1 = pix1 >> 5;
            const bool need0 = (tr0 != last_tr0);
            const bool need1 = (tr1 != last_tr1);
            if (need0) { issue_tr(tr0, trow0_l1); last_tr0 = tr0; }
            if (need1) { issue_tr(tr1, trow1_l1); last_tr1 = tr1; }
            if (need0 || need1) noc_async_read_barrier();

            unpack_from(trow0_l1, pix0 & 31u, c0_base + (done + k) * ROW_BYTES);
            const uint32_t dst1 = cur_stg + k * ROW_BYTES;
            unpack_from(trow1_l1, pix1 & 31u, dst1);
            if constexpr (PAGE_4KB == 0) {
                noc_async_write_page(p_start + done + k, s_c1, dst1);
            }

            if (++ox == cw) {
                ox = 0;
                if (++oy == ch) {
                    oy = 0;
                    ++sub;
                }
            }
        }
        if constexpr (PAGE_4KB == 1) {
            if (inflight) noc_async_write_barrier();
            noc_async_write_page((p_start + done) >> 4, s_c1, cur_stg);
            inflight = true;
            ++buf_idx;
        } else {
            noc_async_write_barrier();
        }
        done += n;
    }
    if (inflight) noc_async_write_barrier();
}
