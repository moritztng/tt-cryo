// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// FFT writer. Drains the output CB in chunks as pass 2 produces it.
//
// Uses per-core bank-staggered offsets and noc_async_writes_flushed() per chunk
// so the next chunk overlaps with in-flight DRAM writes; one final barrier at
// kernel exit guarantees all tiles have landed in DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_o = get_compile_time_arg_val(0);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t ntile = get_compile_time_arg_val(2);
    constexpr uint32_t nimg = get_compile_time_arg_val(3);
    constexpr uint32_t chunk = get_compile_time_arg_val(4);
    constexpr auto o_args = TensorAccessorArgs<5>();

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t page0 = get_arg_val<uint32_t>(1);
    const uint32_t core_id = get_arg_val<uint32_t>(2);

    const auto oa = TensorAccessor(o_args, o_addr, tile_bytes);
    const uint32_t c_off = (core_id * 5) & (chunk - 1);

    uint32_t page = page0;
    for (uint32_t img = 0; img < nimg; ++img) {
        for (uint32_t i = 0; i < ntile; i += chunk) {
            cb_wait_front(cb_o, chunk);
            uint32_t base_r = get_read_ptr(cb_o);
            for (uint32_t k = 0; k < chunk; ++k) {
                uint32_t idx = (k + c_off) & (chunk - 1);
                noc_async_write_page(page + i + idx, oa, base_r + idx * tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_o, chunk);
        }
        page += ntile;
    }
    noc_async_write_barrier();
}
