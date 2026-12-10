// SPDX-FileCopyrightText: © 2026 Moritz / ai& Bio
// SPDX-License-Identifier: Apache-2.0
//
// Fused HEIGHT_SHARDED TILE -> (c0: HEIGHT_SHARDED L1 RM, c1: DRAM RM)
// border-crop + 2x2 sub-phase split for 128-ch bf16 Topaz dense s=8.
// Reads 8 KB tile-rows (32x128 bf16) from source cores with 16x reuse per read,
// writes sub-phases (0,1) directly to local L1 shard c0 (zero I2S for conv4_l1),
// and writes sub-phases (2,3) to DRAM c1. Both BRISC and NCRISC participate.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto c1_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = c1_args.next_compile_time_args_offset();
    constexpr uint32_t cb_trow = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_stg  = get_compile_time_arg_val(base + 1);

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
    constexpr uint32_t STG_BATCH  = 16;

    const auto s_c1 = TensorAccessor(c1_args, c1_addr, ROW_BYTES);
    const uint32_t trow_l1 = get_write_ptr(cb_trow);
    const uint32_t stg_l1  = get_write_ptr(cb_stg);
    const uint32_t sub_px  = ch * cw;

    uint32_t last_tr = 0xFFFFFFFFu;

    auto unpack_pixel = [&](uint32_t src_pix, uint32_t dst_addr) {
        const uint32_t tr = src_pix >> 5;
        const uint32_t r_in_t = src_pix & 31u;
        if (tr != last_tr) {
            const uint32_t src_core = tr / tr_per_core;
            const uint32_t local_tr = tr - src_core * tr_per_core;
            const uint32_t xy = get_common_arg_val<uint32_t>(8 + src_core);
            const uint64_t noc_src = get_noc_addr(xy >> 16, xy & 0xFFFFu, src_addr + (local_tr << 13));
            noc_async_read(noc_src, trow_l1, TROW_BYTES);
            noc_async_read_barrier();
            last_tr = tr;
        }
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

    // Pass 1: sub-phases 0 & 1 -> local L1 shard c0
    {
        uint32_t sub = p_start / sub_px;
        uint32_t rem = p_start - sub * sub_px;
        uint32_t oy  = rem / cw;
        uint32_t ox  = rem - oy * cw;
        const uint32_t out_base = c0_addr + local_row_off * ROW_BYTES;
        for (uint32_t i = 0; i < p_count; ++i) {
            const uint32_t iy = crop + (oy << 1);
            const uint32_t ix = crop + (ox << 1) + sub;
            unpack_pixel(iy * hw + ix, out_base + i * ROW_BYTES);
            if (++ox == cw) {
                ox = 0;
                if (++oy == ch) {
                    oy = 0;
                    ++sub;
                }
            }
        }
    }

    // Pass 2: sub-phases 2 & 3 -> DRAM c1 (batched staging writes)
    {
        uint32_t sub = p_start / sub_px;
        uint32_t rem = p_start - sub * sub_px;
        uint32_t oy  = rem / cw;
        uint32_t ox  = rem - oy * cw;
        uint32_t done = 0;
        while (done < p_count) {
            const uint32_t n = (p_count - done) < STG_BATCH ? (p_count - done) : STG_BATCH;
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t iy = crop + (oy << 1) + 1u;
                const uint32_t ix = crop + (ox << 1) + sub;
                const uint32_t dst = stg_l1 + k * ROW_BYTES;
                unpack_pixel(iy * hw + ix, dst);
                noc_async_write_page(p_start + done + k, s_c1, dst);
                if (++ox == cw) {
                    ox = 0;
                    if (++oy == ch) {
                        oy = 0;
                        ++sub;
                    }
                }
            }
            noc_async_write_barrier();
            done += n;
        }
    }
}
