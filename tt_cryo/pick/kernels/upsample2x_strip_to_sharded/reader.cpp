// 220-RISC exact 2x nearest upsample of a row-strip [yi0..yi1) from DRAM TILE_LAYOUT (H*W, C)
// directly into L1 HEIGHT_SHARDED TILE_LAYOUT ((yi1-yi0)*2W, C). Requires W%16==0, yi0 even.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* dst, const uint32_t* src) {
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

static FORCE_INLINE void dup_half_to_tile(const uint32_t* in_half, uint32_t* out_t) {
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
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_in = get_compile_time_arg_val(base + 0);   // ct_num tiles
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 1);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_l1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wh = get_common_arg_val<uint32_t>(2);   // W / 16 (= 2*W / 32)
    const uint32_t yi0 = get_common_arg_val<uint32_t>(3);  // even output strip start row

    const uint32_t local_start = get_arg_val<uint32_t>(0);
    const uint32_t strip_tr_start = get_arg_val<uint32_t>(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(2);
    if (n_tr == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, TILE_BYTES);
    cb_reserve_back(cb_in, ct_num);
    const uint32_t l1_in = get_write_ptr(cb_in);

    uint32_t oy = yi0 + (strip_tr_start / wh);
    uint32_t hx = strip_tr_start % wh;
    uint32_t cached_itr = 0xFFFFFFFFu;
    const uint32_t row_bytes = ct_num * TILE_BYTES;

    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t iy = oy >> 1;
        const uint32_t h_idx = iy * wh + hx;
        const uint32_t itr = h_idx >> 1;
        const uint32_t half_off = (h_idx & 1u) ? 256u : 0u;

        if (itr != cached_itr) {
            for (uint32_t ct = 0; ct < ct_num; ++ct) {
                noc_async_read_page(itr * ct_num + ct, s_in, l1_in + ct * TILE_BYTES);
            }
            noc_async_read_barrier();
            cached_itr = itr;
        }

        const uint32_t dst_base = out_l1_addr + (local_start + i) * row_bytes;
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            const uint32_t* in_t = reinterpret_cast<const uint32_t*>(l1_in + ct * TILE_BYTES);
            uint32_t* out_t = reinterpret_cast<uint32_t*>(dst_base + ct * TILE_BYTES);
            dup_half_to_tile(in_t + half_off, out_t);
        }

        if (++hx == wh) {
            hx = 0;
            ++oy;
        }
    }
}
