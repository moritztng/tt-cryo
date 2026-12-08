// Fused TILE_LAYOUT -> ROW_MAJOR + border crop directly from res3 output
// h3_i: TILE_LAYOUT bf16 [1, 1, hh * hw, 128] -> out: ROW_MAJOR bf16 [1, ch, cw, 128]
// Eliminates ttnn.to_layout(ROW_MAJOR) + ttnn.slice(crop) on Topaz strided s=4.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_t0 = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_t1 = get_compile_time_arg_val(base + 1);
    constexpr uint32_t cb_t2 = get_compile_time_arg_val(base + 2);
    constexpr uint32_t cb_t3 = get_compile_time_arg_val(base + 3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(base + 4);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t hw = get_common_arg_val<uint32_t>(2);
    const uint32_t ch = get_common_arg_val<uint32_t>(3);
    const uint32_t cw = get_common_arg_val<uint32_t>(4);
    const uint32_t crop = get_common_arg_val<uint32_t>(5);

    const uint32_t idx_start = get_arg_val<uint32_t>(0);
    const uint32_t n_pix = get_arg_val<uint32_t>(1);
    if (n_pix == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, 2048u);
    const auto s_out = TensorAccessor(out_args, out_addr, 256u);  // 128 bf16 = 256 B

    cb_reserve_back(cb_t0, 1);
    cb_reserve_back(cb_t1, 1);
    cb_reserve_back(cb_t2, 1);
    cb_reserve_back(cb_t3, 1);
    cb_reserve_back(cb_out, 1);

    const uint32_t l1_t[4] = {
        get_write_ptr(cb_t0), get_write_ptr(cb_t1),
        get_write_ptr(cb_t2), get_write_ptr(cb_t3),
    };
    const uint32_t l1_out = get_write_ptr(cb_out);

    uint32_t cached_rt = 0xffffffffu;
    uint32_t y = idx_start / cw;
    uint32_t x = idx_start - y * cw;

    for (uint32_t k = 0; k < n_pix; ++k) {
        const uint32_t iy = y + crop;
        const uint32_t ix = x + crop;
        const uint32_t src_row = iy * hw + ix;
        const uint32_t rt = src_row >> 5;
        const uint32_t r_in_t = src_row & 31u;

        if (rt != cached_rt) {
            cached_rt = rt;
            const uint32_t base_tid = rt << 2;  // 4 col-tiles for C=128
            noc_async_read_page(base_tid + 0, s_in, l1_t[0]);
            noc_async_read_page(base_tid + 1, s_in, l1_t[1]);
            noc_async_read_page(base_tid + 2, s_in, l1_t[2]);
            noc_async_read_page(base_tid + 3, s_in, l1_t[3]);
            noc_async_read_barrier();
        }

        // Wait for previous write before overwriting l1_out
        if (k > 0) noc_async_write_barrier();

        const uint32_t face_y = (r_in_t >> 4);
        const uint32_t r_in_f = r_in_t & 15u;
        const uint32_t off0 = (face_y ? 1024u : 0u) + (r_in_f << 5);
        const uint32_t off1 = off0 + 512u;

        uint32_t* dst = reinterpret_cast<uint32_t*>(l1_out);
        for (uint32_t ct = 0; ct < 4; ++ct) {
            const uint32_t* f0 = reinterpret_cast<const uint32_t*>(l1_t[ct] + off0);
            const uint32_t* f1 = reinterpret_cast<const uint32_t*>(l1_t[ct] + off1);
            uint32_t* d0 = dst + (ct << 4);
            for (uint32_t j = 0; j < 8; ++j) d0[j] = f0[j];
            for (uint32_t j = 0; j < 8; ++j) d0[8 + j] = f1[j];
        }

        noc_async_write_page(idx_start + k, s_out, l1_out);

        ++x;
        if (x == cw) { x = 0; ++y; }
    }
    noc_async_write_barrier();
}
