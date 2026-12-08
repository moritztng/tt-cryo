// 220-RISC exact 2x nearest upsample: TILE_LAYOUT (1,1,H*W,C) -> TILE_LAYOUT (1,1,(2*H)*(2*W),C).
// Requires W % 16 == 0, (H * W) % 32 == 0. Each input tile (2x 16-px halves) -> 2 output tiles written x2 rows.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* dst, const uint32_t* src) {
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

static FORCE_INLINE void dup_half_to_tile(const uint32_t* in_half, uint32_t* out_t) {
    // in_half: 1024B = 256 u32 (left face [0..127] = 16 rows x 8 u32, right face [128..255] = 16 rows x 8 u32)
    // out_t:   2048B = 512 u32 (face0 [0..127], face1 [128..255], face2 [256..383], face3 [384..511])
    for (uint32_t k = 0; k < 8; ++k) {
        const uint32_t* s_l = in_half + k * 8u;
        const uint32_t* s_r = in_half + 128u + k * 8u;
        copy32(out_t + (2u * k) * 8u, s_l);
        copy32(out_t + (2u * k + 1u) * 8u, s_l);
        copy32(out_t + 128u + (2u * k) * 8u, s_r);
        copy32(out_t + 128u + (2u * k + 1u) * 8u, s_r);

        const uint32_t* s_l2 = in_half + (8u + k) * 8u;
        const uint32_t* s_r2 = in_half + 128u + (8u + k) * 8u;
        copy32(out_t + 256u + (2u * k) * 8u, s_l2);
        copy32(out_t + 256u + (2u * k + 1u) * 8u, s_l2);
        copy32(out_t + 384u + (2u * k) * 8u, s_r2);
        copy32(out_t + 384u + (2u * k + 1u) * 8u, s_r2);
    }
}

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_in = get_compile_time_arg_val(base + 0);   // ct_num tiles
    constexpr uint32_t cb_out = get_compile_time_arg_val(base + 1);  // 2 * ct_num tiles
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 2);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wh = get_common_arg_val<uint32_t>(2);  // W / 16 (= 2*W / 32)

    const uint32_t itr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_itr = get_arg_val<uint32_t>(1);
    if (n_itr == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, TILE_BYTES);
    const auto s_out = TensorAccessor(out_args, out_addr, TILE_BYTES);

    cb_reserve_back(cb_in, ct_num);
    cb_reserve_back(cb_out, 2u * ct_num);
    const uint32_t l1_in = get_write_ptr(cb_in);
    const uint32_t l1_out = get_write_ptr(cb_out);

    uint32_t h0 = 2u * itr_start;
    uint32_t iy = h0 / wh;
    uint32_t hx = h0 - iy * wh;

    for (uint32_t i = 0; i < n_itr; ++i) {
        const uint32_t itr = itr_start + i;
        const uint32_t iy_a = iy, hx_a = hx;
        if (++hx == wh) { hx = 0; ++iy; }
        const uint32_t iy_b = iy, hx_b = hx;
        if (++hx == wh) { hx = 0; ++iy; }

        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            noc_async_read_page(itr * ct_num + ct, s_in, l1_in + ct * TILE_BYTES);
        }
        noc_async_read_barrier();
        if (i > 0) noc_async_write_barrier();

        const uint32_t otr_a0 = (2u * iy_a) * wh + hx_a;
        const uint32_t otr_a1 = (2u * iy_a + 1u) * wh + hx_a;
        const uint32_t otr_b0 = (2u * iy_b) * wh + hx_b;
        const uint32_t otr_b1 = (2u * iy_b + 1u) * wh + hx_b;

        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            const uint32_t* in_t = reinterpret_cast<const uint32_t*>(l1_in + ct * TILE_BYTES);
            const uint32_t out_a_addr = l1_out + (2u * ct) * TILE_BYTES;
            const uint32_t out_b_addr = l1_out + (2u * ct + 1u) * TILE_BYTES;
            dup_half_to_tile(in_t, reinterpret_cast<uint32_t*>(out_a_addr));
            dup_half_to_tile(in_t + 256u, reinterpret_cast<uint32_t*>(out_b_addr));
            noc_async_write_page(otr_a0 * ct_num + ct, s_out, out_a_addr);
            noc_async_write_page(otr_a1 * ct_num + ct, s_out, out_a_addr);
            noc_async_write_page(otr_b0 * ct_num + ct, s_out, out_b_addr);
            noc_async_write_page(otr_b1 * ct_num + ct, s_out, out_b_addr);
        }
    }
    noc_async_write_barrier();
}
