// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Writes each output tile to dst_tl (TILE_LAYOUT) AND untiles the row into dst_rm (ROW_MAJOR_LAYOUT).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t tl_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t rm_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t oy_start = get_arg_val<uint32_t>(0);
    const uint32_t n_orows  = get_arg_val<uint32_t>(1);

    constexpr uint32_t W4 = get_compile_time_arg_val(0);
    constexpr uint32_t W1 = get_compile_time_arg_val(1);
    constexpr uint32_t W2 = get_compile_time_arg_val(2);
    constexpr uint32_t W1T = W1 / 32;
    constexpr uint32_t W2T = W2 / 32;
    constexpr uint32_t TPR = W1T * W2T;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t RM_ROW_BYTES = W4 * 2;

    constexpr auto tl_args = TensorAccessorArgs<3>();
    constexpr auto rm_args = TensorAccessorArgs<tl_args.next_compile_time_args_offset()>();
    const auto tl_acc = TensorAccessor(tl_args, tl_addr, TILE_BYTES);
    const auto rm_acc = TensorAccessor(rm_args, rm_addr, RM_ROW_BYTES);

    const uint32_t rm_buf_addr = get_write_ptr(17);
    uint16_t* rm_row = reinterpret_cast<uint16_t*>(rm_buf_addr);

    for (uint32_t i = 0; i < n_orows; ++i) {
        const uint32_t oy = oy_start + i;
        uint32_t tile_id = oy * TPR;

        for (uint32_t tr = 0; tr < W1T; ++tr) {
            for (uint32_t tc = 0; tc < W2T; ++tc) {
                cb_wait_front(16, 1);
                const uint32_t l1_addr = get_read_ptr(16);
                // 1. Write tile directly to dst_tl
                noc_async_write_tile(tile_id++, tl_acc, l1_addr);

                // 2. Untile into rm_row (while DRAM write is in flight)
                const volatile tt_l1_ptr uint16_t* src = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(l1_addr);
                for (uint32_t f = 0; f < 4; ++f) {
                    const uint32_t fr_off = (f >= 2) ? 16 : 0;
                    const uint32_t fc_off = (f & 1) ? 16 : 0;
                    const uint32_t f_base = f * 256;
                    for (uint32_t r = 0; r < 16; ++r) {
                        const uint32_t w1_idx = tr * 32 + fr_off + r;
                        const uint32_t dst_base = w1_idx * W2 + tc * 32 + fc_off;
                        const uint32_t s_base = f_base + r * 16;
                        for (uint32_t c = 0; c < 16; ++c) {
                            rm_row[dst_base + c] = src[s_base + c];
                        }
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
        }
        // 3. Write full ROW_MAJOR row to dst_rm
        noc_async_write_page(oy, rm_acc, rm_buf_addr);
        noc_async_write_barrier();
    }
}
