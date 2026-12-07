// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// FFT reader. Streams the DFT matrix once per launch, then one image at a time.
//
// F is read once and never popped, so its DRAM cost amortises over NIMG images.
// Per-core bank-staggered tile offsets keep all 110 cores spread across every
// GDDR6 channel instead of hitting bank 0 in lockstep.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_f = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t nf = get_compile_time_arg_val(3);      // 3 * NT * NT
    constexpr uint32_t ntile = get_compile_time_arg_val(4);   // 2 * NT * NT
    constexpr uint32_t nimg = get_compile_time_arg_val(5);
    constexpr auto f_args = TensorAccessorArgs<6>();
    constexpr auto x_args = TensorAccessorArgs<f_args.next_compile_time_args_offset()>();

    const uint32_t f_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t page0 = get_arg_val<uint32_t>(2);
    const uint32_t core_id = get_arg_val<uint32_t>(3);

    const auto fa = TensorAccessor(f_args, f_addr, tile_bytes);
    const auto xa = TensorAccessor(x_args, x_addr, tile_bytes);

    cb_reserve_back(cb_f, nf);
    uint32_t base_f = get_write_ptr(cb_f);
    const uint32_t f_off = (core_id * 7) % nf;
    for (uint32_t k = 0; k < nf; ++k) {
        uint32_t idx = k + f_off;
        if (idx >= nf) idx -= nf;
        noc_async_read_page(idx, fa, base_f + idx * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_f, nf);

    uint32_t page = page0;
    const uint32_t x_off = (core_id * 11) & (ntile - 1);
    for (uint32_t img = 0; img < nimg; ++img) {
        cb_reserve_back(cb_x, ntile);
        uint32_t base_x = get_write_ptr(cb_x);
        for (uint32_t k = 0; k < ntile; ++k) {
            uint32_t idx = (k + x_off) & (ntile - 1);
            noc_async_read_page(page + idx, xa, base_x + idx * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, ntile);
        page += ntile;
    }
}
