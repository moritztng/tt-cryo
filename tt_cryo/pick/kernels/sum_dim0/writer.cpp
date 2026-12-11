// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Writes one summed bf16 tile from cb_out directly to DRAM interleaved (M, N).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t TILE_BYTES = 2048;

    const uint32_t dst_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t out_tile_id = get_arg_val<uint32_t>(0);

    const auto s_out = TensorAccessor(out_args, dst_addr, TILE_BYTES);

    cb_wait_front(cb_out, 1);
    noc_async_write_page(out_tile_id, s_out, get_read_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
