// 220-RISC general 2x nearest upsample: DRAM TILE (1,1,H*W,C) -> DRAM TILE (1,1,(2*H)*(2*W),C).
// Works for ANY H, W (no W % 16 == 0 restriction).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* dst, const uint32_t* src) {
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

static FORCE_INLINE void copy_tile_row(uint32_t dst_tile, uint32_t dst_r, uint32_t src_tile, uint32_t src_r) {
    const uint32_t d_off = ((dst_r & 16u) ? 1024u : 0u) + ((dst_r & 15u) << 5);
    const uint32_t s_off = ((src_r & 16u) ? 1024u : 0u) + ((src_r & 15u) << 5);
    copy32(reinterpret_cast<uint32_t*>(dst_tile + d_off), reinterpret_cast<const uint32_t*>(src_tile + s_off));
    copy32(reinterpret_cast<uint32_t*>(dst_tile + d_off + 512u), reinterpret_cast<const uint32_t*>(src_tile + s_off + 512u));
}

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_in = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(base + 1);
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 2);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t in_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t in_w     = get_common_arg_val<uint32_t>(2);
    const uint32_t out_w    = get_common_arg_val<uint32_t>(3);
    const uint32_t out_px   = get_common_arg_val<uint32_t>(4);

    const uint32_t otr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_otr     = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, TILE_BYTES);
    const auto s_out = TensorAccessor(out_args, out_addr, TILE_BYTES);

    cb_reserve_back(cb_in, ct_num);
    cb_reserve_back(cb_out, ct_num);
    const uint32_t l1_in = get_write_ptr(cb_in);
    const uint32_t l1_out = get_write_ptr(cb_out);

    uint32_t last_itr = 0xFFFFFFFFu;

    for (uint32_t i = 0; i < n_otr; ++i) {
        const uint32_t otr = otr_start + i;
        const uint32_t op_base = otr << 5;
        uint32_t op0 = op_base < out_px ? op_base : (out_px - 1u);
        uint32_t oy = op0 / out_w;
        uint32_t ox = op0 - oy * out_w;

        if (i > 0) noc_async_write_barrier();

        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t ip = (oy >> 1) * in_w + (ox >> 1);
            const uint32_t itr = ip >> 5;
            const uint32_t ir = ip & 31u;
            if (itr != last_itr) {
                for (uint32_t ct = 0; ct < ct_num; ++ct) {
                    noc_async_read_page(itr * ct_num + ct, s_in, l1_in + ct * TILE_BYTES);
                }
                noc_async_read_barrier();
                last_itr = itr;
            }
            for (uint32_t ct = 0; ct < ct_num; ++ct) {
                copy_tile_row(l1_out + ct * TILE_BYTES, r, l1_in + ct * TILE_BYTES, ir);
            }
            if (op_base + r + 1u < out_px) {
                if (++ox == out_w) { ox = 0; ++oy; }
            }
        }
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            noc_async_write_page(otr * ct_num + ct, s_out, l1_out + ct * TILE_BYTES);
        }
    }
    noc_async_write_barrier();
}
