// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Fused HEIGHT_SHARDED (TILE or ROW_MAJOR) -> HEIGHT_SHARDED ROW_MAJOR border-crop kernel
// for 128-ch bf16. When SRC_IS_RM==1, issues contiguous row-span NoC reads directly into
// the output shard with zero CPU copies and zero scratch CBs. Both BRISC and NCRISC
// participate (220 RISCs).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_start       = get_arg_val<uint32_t>(0);
    const uint32_t p_count       = get_arg_val<uint32_t>(1);
    const uint32_t local_row_off = get_arg_val<uint32_t>(2);

    if (p_count == 0) return;

    const uint32_t src_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t hh          = get_common_arg_val<uint32_t>(2);
    const uint32_t hw          = get_common_arg_val<uint32_t>(3);
    const uint32_t ch          = get_common_arg_val<uint32_t>(4);
    const uint32_t cw          = get_common_arg_val<uint32_t>(5);
    const uint32_t crop        = get_common_arg_val<uint32_t>(6);
    const uint32_t b_start     = get_common_arg_val<uint32_t>(7);
    const uint32_t tr_per_core = get_common_arg_val<uint32_t>(8);

    constexpr uint32_t cb_id     = get_compile_time_arg_val(0);
    constexpr uint32_t SRC_IS_RM = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_BYTES = 256;    // 128 bf16
    constexpr uint32_t TROW_BYTES = 8192;  // 4 tiles * 2048 B

    const uint32_t out_base = dst_addr + local_row_off * ROW_BYTES;
    const uint32_t src_hw = hh * hw;
    const uint32_t out_hw = ch * cw;

    uint32_t ob = p_start / out_hw;
    uint32_t rem = p_start - ob * out_hw;
    uint32_t oy = rem / cw;
    uint32_t ox = rem - oy * cw;

    if constexpr (SRC_IS_RM == 1) {
        const uint32_t per_h_in = tr_per_core << 5;
        uint32_t dst_ptr = out_base;
        uint32_t left = p_count;
        while (left > 0) {
            const uint32_t row_rem = cw - ox;
            const uint32_t seg = left < row_rem ? left : row_rem;
            uint32_t src_pix = (b_start + ob) * src_hw + (oy + crop) * hw + (ox + crop);
            uint32_t sc = src_pix / per_h_in;
            uint32_t sr = src_pix - sc * per_h_in;
            uint32_t s_rem = seg;
            while (s_rem > 0) {
                const uint32_t avail = per_h_in - sr;
                const uint32_t take = s_rem < avail ? s_rem : avail;
                const uint32_t xy = get_common_arg_val<uint32_t>(9 + sc);
                const uint64_t noc_src = get_noc_addr(xy >> 16, xy & 0xFFFFu, src_addr + sr * ROW_BYTES);
                noc_async_read(noc_src, dst_ptr, take * ROW_BYTES);
                dst_ptr += take * ROW_BYTES;
                s_rem -= take;
                ++sc;
                sr = 0;
            }
            left -= seg;
            ox += seg;
            if (ox == cw) {
                ox = 0;
                if (++oy == ch) {
                    oy = 0;
                    ++ob;
                }
            }
        }
        noc_async_read_barrier();
        return;
    }

    const uint32_t cb_l1 = get_write_ptr(cb_id);
    uint32_t last_tr = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < p_count; ++i) {
        const uint32_t src_pix = (b_start + ob) * src_hw + (oy + crop) * hw + (ox + crop);
        const uint32_t tr = src_pix >> 5;
        const uint32_t r_in_t = src_pix & 31u;

        if (tr != last_tr) {
            const uint32_t src_core = tr / tr_per_core;
            const uint32_t local_tr = tr - src_core * tr_per_core;
            const uint32_t xy = get_common_arg_val<uint32_t>(9 + src_core);
            const uint64_t noc_src = get_noc_addr(xy >> 16, xy & 0xFFFFu, src_addr + (local_tr << 13));
            noc_async_read(noc_src, cb_l1, TROW_BYTES);
            noc_async_read_barrier();
            last_tr = tr;
        }

        const uint32_t face_y = r_in_t >> 4;
        const uint32_t fy = r_in_t & 15u;
        const uint32_t f0_off = (face_y << 10) + (fy << 5);
        const uint32_t f1_off = f0_off + 512u;

        uint64_t* dst64 = reinterpret_cast<uint64_t*>(out_base + i * ROW_BYTES);
        for (uint32_t tc = 0; tc < 4; ++tc) {
            const uint32_t tb = cb_l1 + (tc << 11);
            const uint64_t* s0 = reinterpret_cast<const uint64_t*>(tb + f0_off);
            const uint64_t* s1 = reinterpret_cast<const uint64_t*>(tb + f1_off);
            dst64[0] = s0[0]; dst64[1] = s0[1]; dst64[2] = s0[2]; dst64[3] = s0[3];
            dst64[4] = s1[0]; dst64[5] = s1[1]; dst64[6] = s1[2]; dst64[7] = s1[3];
            dst64 += 8;
        }

        if (++ox == cw) {
            ox = 0;
            if (++oy == ch) {
                oy = 0;
                ++ob;
            }
        }
    }
}
