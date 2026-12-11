// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Extracts channel 0 from a HEIGHT_SHARDED TILE (N, 32) bf16 classifier output
// directly into a DRAM ROW_MAJOR (total_tiles, 32) bf16 buffer (64 B per tile-row).
// Eliminates sharded_to_interleaved + concat + transpose + to_layout epilogue.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_id = get_compile_time_arg_val(base + 0);

    const uint32_t t_start = get_arg_val<uint32_t>(0);
    const uint32_t t_count = get_arg_val<uint32_t>(1);
    const uint32_t local_t0 = get_arg_val<uint32_t>(2);
    if (t_count == 0) return;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t dst_tile_off = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t PAGE_BYTES = 64;   // 32 bf16
    constexpr uint32_t TILE_BYTES = 2048; // 32x32 bf16
    constexpr uint32_t BATCH = 16;

    const auto s_out = TensorAccessor(out_args, dst_addr, PAGE_BYTES);
    const uint32_t cb_l1 = get_write_ptr(cb_id);

    uint32_t done = 0;
    while (done < t_count) {
        const uint32_t n = (t_count - done) < BATCH ? (t_count - done) : BATCH;
        for (uint32_t k = 0; k < n; ++k) {
            const uint16_t* tile = reinterpret_cast<const uint16_t*>(src_addr + (local_t0 + done + k) * TILE_BYTES);
            uint16_t* dst = reinterpret_cast<uint16_t*>(cb_l1 + k * PAGE_BYTES);
            // Face 0 (rows 0..15, col 0): stride 16 bf16
            for (uint32_t r = 0; r < 16; ++r) {
                dst[r] = tile[r << 4];
            }
            // Face 2 (rows 16..31, col 0): starts at 512 bf16, stride 16 bf16
            for (uint32_t r = 0; r < 16; ++r) {
                dst[16 + r] = tile[512 + (r << 4)];
            }
            noc_async_write_page(dst_tile_off + t_start + done + k, s_out, cb_l1 + k * PAGE_BYTES);
        }
        noc_async_write_barrier();
        done += n;
    }
}
