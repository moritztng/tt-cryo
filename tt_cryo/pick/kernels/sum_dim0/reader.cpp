// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Reads S tiles along dim 0 from L1 interleaved (S, M, N) for one output tile.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base  = in_args.next_compile_time_args_offset();
    constexpr uint32_t S     = get_compile_time_arg_val(base + 0);
    constexpr uint32_t n_out = get_compile_time_arg_val(base + 1);

    constexpr uint32_t cb_in = 0;
    constexpr uint32_t TILE_BYTES = 2048;

    const uint32_t src_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t out_tile_id = get_arg_val<uint32_t>(0);

    const auto s_in = TensorAccessor(in_args, src_addr, TILE_BYTES);

    cb_reserve_back(cb_in, S);
    uint32_t dst_ptr = get_write_ptr(cb_in);
    for (uint32_t s = 0; s < S; ++s) {
        noc_async_read_page(s * n_out + out_tile_id, s_in, dst_ptr);
        dst_ptr += TILE_BYTES;
    }
    noc_async_read_barrier();
    cb_push_back(cb_in, S);
}
