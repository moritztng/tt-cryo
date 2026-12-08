// Reader for SFPU-accelerated exact bf16 2x2 max-pool: TILE_LAYOUT (1,1,H*W,C) -> TILE_LAYOUT (1,1,(H/2)*(W/2),C).
// Reads 4 input tiles (a0, a1, b0, b1) per (otr, ct), deinterleaves even/odd x-rows into 4 tiles for compute.cpp.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* dst, const uint32_t* src) {
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

static FORCE_INLINE void split_half(const uint32_t* in_t, uint32_t* ev_half, uint32_t* od_half) {
    // in_t: 2048B = 512 u32 (4 faces of 128 u32; each row = 8 u32)
    // ev_half, od_half: 1024B = 256 u32 (2 faces of 128 u32: left face [0..127], right face [128..255])
    for (uint32_t k = 0; k < 8; ++k) {
        // Left face rows 0..7 from in face 0
        copy32(ev_half + k * 8u, in_t + (2u * k) * 8u);
        copy32(od_half + k * 8u, in_t + (2u * k + 1u) * 8u);
        // Right face rows 0..7 from in face 1
        copy32(ev_half + 128u + k * 8u, in_t + 128u + (2u * k) * 8u);
        copy32(od_half + 128u + k * 8u, in_t + 128u + (2u * k + 1u) * 8u);
        // Left face rows 8..15 from in face 2
        copy32(ev_half + (8u + k) * 8u, in_t + 256u + (2u * k) * 8u);
        copy32(od_half + (8u + k) * 8u, in_t + 256u + (2u * k + 1u) * 8u);
        // Right face rows 8..15 from in face 3
        copy32(ev_half + 128u + (8u + k) * 8u, in_t + 384u + (2u * k) * 8u);
        copy32(od_half + 128u + (8u + k) * 8u, in_t + 384u + (2u * k + 1u) * 8u);
    }
}

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_in = get_compile_time_arg_val(base + 0);   // compute input (4 tiles/out_tile)
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(base + 1);  // 4-tile scratch
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 2);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wt = get_common_arg_val<uint32_t>(1);

    const uint32_t otr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_otr = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, TILE_BYTES);
    cb_reserve_back(cb_tmp, 4);
    const uint32_t l1_tmp = get_write_ptr(cb_tmp);

    uint32_t h0 = 2u * otr_start;
    uint32_t oy = h0 / wt;
    uint32_t tx = h0 - oy * wt;

    for (uint32_t i = 0; i < n_otr; ++i) {
        const uint32_t oy_a = oy, tx_a = tx;
        if (++tx == wt) { tx = 0; ++oy; }
        const uint32_t oy_b = oy, tx_b = tx;
        if (++tx == wt) { tx = 0; ++oy; }

        const uint32_t tr_a0 = (2u * oy_a) * wt + tx_a;
        const uint32_t tr_a1 = (2u * oy_a + 1u) * wt + tx_a;
        const uint32_t tr_b0 = (2u * oy_b) * wt + tx_b;
        const uint32_t tr_b1 = (2u * oy_b + 1u) * wt + tx_b;

        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            noc_async_read_page(tr_a0 * ct_num + ct, s_in, l1_tmp + 0u * TILE_BYTES);
            noc_async_read_page(tr_a1 * ct_num + ct, s_in, l1_tmp + 1u * TILE_BYTES);
            noc_async_read_page(tr_b0 * ct_num + ct, s_in, l1_tmp + 2u * TILE_BYTES);
            noc_async_read_page(tr_b1 * ct_num + ct, s_in, l1_tmp + 3u * TILE_BYTES);
            cb_reserve_back(cb_in, 4);
            const uint32_t dst_base = get_write_ptr(cb_in);
            noc_async_read_barrier();

            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(l1_tmp + 0u * TILE_BYTES);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(l1_tmp + 1u * TILE_BYTES);
            const uint32_t* b0 = reinterpret_cast<const uint32_t*>(l1_tmp + 2u * TILE_BYTES);
            const uint32_t* b1 = reinterpret_cast<const uint32_t*>(l1_tmp + 3u * TILE_BYTES);

            uint32_t* t0 = reinterpret_cast<uint32_t*>(dst_base + 0u * TILE_BYTES);
            uint32_t* t1 = reinterpret_cast<uint32_t*>(dst_base + 1u * TILE_BYTES);
            uint32_t* t2 = reinterpret_cast<uint32_t*>(dst_base + 2u * TILE_BYTES);
            uint32_t* t3 = reinterpret_cast<uint32_t*>(dst_base + 3u * TILE_BYTES);

            split_half(a0, t0, t1);
            split_half(b0, t0 + 256u, t1 + 256u);
            split_half(a1, t2, t3);
            split_half(b1, t2 + 256u, t3 + 256u);
            cb_push_back(cb_in, 4);
        }
    }
}
