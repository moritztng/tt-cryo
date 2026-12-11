// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Extracts col 0 from each 32x32 bf16 classifier tile in cb16 directly to DRAM ROW_MAJOR (total_tiles, 32).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_tmp = 3;
    constexpr uint32_t PAGE_BYTES = 64;
    constexpr uint32_t BATCH = 16;

    const uint32_t t_start = get_arg_val<uint32_t>(0);
    const uint32_t t_count = get_arg_val<uint32_t>(1);
    if (t_count == 0) return;

    const uint32_t dst_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_tile_off = get_common_arg_val<uint32_t>(1);

    const auto s_out = TensorAccessor(out_args, dst_addr, PAGE_BYTES);
    const uint32_t tmp_base = get_write_ptr(cb_tmp);

    uint32_t slot = 0;
    for (uint32_t k = 0; k < t_count; ++k) {
        cb_wait_front(cb_out, 1);
        const uint16_t* tile = reinterpret_cast<const uint16_t*>(get_read_ptr(cb_out));
        uint16_t* dst = reinterpret_cast<uint16_t*>(tmp_base + slot * PAGE_BYTES);
        for (uint32_t r = 0; r < 16; ++r) {
            dst[r] = tile[r << 4];
        }
        for (uint32_t r = 0; r < 16; ++r) {
            dst[16 + r] = tile[512 + (r << 4)];
        }
        noc_async_write_page(dst_tile_off + t_start + k, s_out, tmp_base + slot * PAGE_BYTES);
        cb_pop_front(cb_out, 1);
        if (++slot == BATCH) {
            noc_async_write_barrier();
            slot = 0;
        }
    }
    if (slot > 0) {
        noc_async_write_barrier();
    }
}
