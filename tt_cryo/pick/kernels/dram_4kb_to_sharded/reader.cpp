// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Dual-RISC DRAM 4 KB-page (16x128 bf16) -> L1 HEIGHT_SHARDED ROW_MAJOR reader.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto src_args = TensorAccessorArgs<0>();
    const uint32_t page_start = get_arg_val<uint32_t>(0);
    const uint32_t page_count = get_arg_val<uint32_t>(1);
    const uint32_t dst_off_b  = get_arg_val<uint32_t>(2);
    if (page_count == 0) return;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t PAGE_BYTES = 4096;
    const auto s_src = TensorAccessor(src_args, src_addr, PAGE_BYTES);
    uint32_t dst = dst_addr + dst_off_b;
    for (uint32_t i = 0; i < page_count; ++i) {
        noc_async_read_page(page_start + i, s_src, dst);
        dst += PAGE_BYTES;
    }
    noc_async_read_barrier();
}
