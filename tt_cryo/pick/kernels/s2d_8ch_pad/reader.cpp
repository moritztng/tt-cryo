// On-device zero-padded 2x2 space-to-depth (8-ch padded) from raw bf16 micrograph (H, W)
// directly into HEIGHT_SHARDED L1 x_dev (1, 1, hs * ws, 8) with zero NoC writes.
// Division-free inner loop (incremental oy/ox) for high RISC-V throughput.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_r0 = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_r1 = get_compile_time_arg_val(base + 1);

    const uint32_t img_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_base = get_common_arg_val<uint32_t>(1);
    const int32_t H = static_cast<int32_t>(get_common_arg_val<uint32_t>(2));
    const int32_t W = static_cast<int32_t>(get_common_arg_val<uint32_t>(3));
    const uint32_t hs = get_common_arg_val<uint32_t>(4);
    const uint32_t ws = get_common_arg_val<uint32_t>(5);
    const int32_t y0 = static_cast<int32_t>(get_common_arg_val<uint32_t>(6));
    const int32_t x0 = static_cast<int32_t>(get_common_arg_val<uint32_t>(7));

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    const uint32_t dst_row_off = get_arg_val<uint32_t>(2);

    if (n_rows == 0) return;

    const uint32_t row_bytes = static_cast<uint32_t>(W) * 2u;
    const auto s_in = TensorAccessor(in_args, img_addr, row_bytes);

    cb_reserve_back(cb_r0, 1);
    cb_reserve_back(cb_r1, 1);
    const uint32_t l1_r0 = get_write_ptr(cb_r0);
    const uint32_t l1_r1 = get_write_ptr(cb_r1);
    const uint16_t* row0 = reinterpret_cast<const uint16_t*>(l1_r0);
    const uint16_t* row1 = reinterpret_cast<const uint16_t*>(l1_r1);

    const uint32_t total_out = hs * ws;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_base + dst_row_off * 16u);

    uint32_t oy = r_start / ws;
    uint32_t ox = r_start - oy * ws;
    uint32_t cached_oy = 0xffffffffu;
    bool valid_y0 = false, valid_y1 = false;

    const uint32_t valid_rows = (r_start < total_out) ? ((total_out - r_start < n_rows) ? (total_out - r_start) : n_rows) : 0;

    for (uint32_t k = 0; k < valid_rows; ++k) {
        if (oy != cached_oy) {
            cached_oy = oy;
            const int32_t iy0 = y0 + static_cast<int32_t>(oy << 1);
            const int32_t iy1 = iy0 + 1;
            valid_y0 = (iy0 >= 0 && iy0 < H);
            valid_y1 = (iy1 >= 0 && iy1 < H);
            if (valid_y0) noc_async_read_page(static_cast<uint32_t>(iy0), s_in, l1_r0);
            if (valid_y1) noc_async_read_page(static_cast<uint32_t>(iy1), s_in, l1_r1);
            if (valid_y0 || valid_y1) noc_async_read_barrier();
        }
        uint32_t* d = dst32 + (k << 2);
        const int32_t ix0 = x0 + static_cast<int32_t>(ox << 1);
        if (ix0 >= 0 && ix0 + 1 < W) {
            // Fast interior path: both x coords in bounds
            d[0] = valid_y0 ? (static_cast<uint32_t>(row0[ix0]) | (static_cast<uint32_t>(row0[ix0 + 1]) << 16)) : 0u;
            d[1] = valid_y1 ? (static_cast<uint32_t>(row1[ix0]) | (static_cast<uint32_t>(row1[ix0 + 1]) << 16)) : 0u;
        } else {
            uint32_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (valid_y0) {
                if (ix0 >= 0 && ix0 < W) p00 = row0[ix0];
                if (ix0 + 1 >= 0 && ix0 + 1 < W) p01 = row0[ix0 + 1];
            }
            if (valid_y1) {
                if (ix0 >= 0 && ix0 < W) p10 = row1[ix0];
                if (ix0 + 1 >= 0 && ix0 + 1 < W) p11 = row1[ix0 + 1];
            }
            d[0] = p00 | (p01 << 16);
            d[1] = p10 | (p11 << 16);
        }
        d[2] = 0u;
        d[3] = 0u;
        ++ox;
        if (ox == ws) {
            ox = 0;
            ++oy;
        }
    }
    for (uint32_t k = valid_rows; k < n_rows; ++k) {
        uint32_t* d = dst32 + (k << 2);
        d[0] = 0u; d[1] = 0u; d[2] = 0u; d[3] = 0u;
    }
}
