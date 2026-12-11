// General even-W L1 HEIGHT_SHARDED TILE -> SFPU 2x2 max-pool -> DRAM TILE reader.
// Works for ANY even H, W (including non-32-aligned W like 368, 184, 92).
// Invariant: W is even => p00 = (2*oy)*W + 2*ox is even => (p00>>5) == ((p00+1)>>5),
// and p10 = p00 + W is even => (p10>>5) == ((p10+1)>>5). Two cached tile-rows suffice.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* dst, const uint32_t* src) {
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

static FORCE_INLINE uint64_t shard_trow_noc(
    uint32_t tr, uint32_t ct_num, uint32_t tr_per_core, uint32_t gx, uint32_t y_l1_addr
) {
    const uint32_t cid = tr / tr_per_core;
    const uint32_t ltr = tr - cid * tr_per_core;
    const uint32_t cy = cid / gx;
    const uint32_t cx = cid - cy * gx;
    const uint32_t nx = get_common_arg_val<uint32_t>(6u + cx);
    const uint32_t ny = get_common_arg_val<uint32_t>(6u + gx + cy);
    return get_noc_addr(nx, ny, y_l1_addr + ltr * ct_num * 2048u);
}

static FORCE_INLINE void copy_tile_row(uint32_t dst_tile, uint32_t dst_r, uint32_t src_tile, uint32_t src_r) {
    const uint32_t d_off = ((dst_r & 16u) ? 1024u : 0u) + ((dst_r & 15u) << 5);
    const uint32_t s_off = ((src_r & 16u) ? 1024u : 0u) + ((src_r & 15u) << 5);
    copy32(reinterpret_cast<uint32_t*>(dst_tile + d_off), reinterpret_cast<const uint32_t*>(src_tile + s_off));
    copy32(reinterpret_cast<uint32_t*>(dst_tile + d_off + 512u), reinterpret_cast<const uint32_t*>(src_tile + s_off + 512u));
}

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(1);
    constexpr uint32_t ct_num = get_compile_time_arg_val(2);
    constexpr uint32_t TILE_BYTES = 2048u;
    const uint32_t trow_bytes = ct_num * TILE_BYTES;

    const uint32_t y_l1_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t in_w        = get_common_arg_val<uint32_t>(1);
    const uint32_t out_w       = get_common_arg_val<uint32_t>(2);
    const uint32_t out_px      = get_common_arg_val<uint32_t>(3);
    const uint32_t tr_per_core = get_common_arg_val<uint32_t>(4);
    const uint32_t gx          = get_common_arg_val<uint32_t>(5);

    const uint32_t otr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_otr     = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    cb_reserve_back(cb_tmp, 2u * ct_num);
    const uint32_t l1_top = get_write_ptr(cb_tmp);
    const uint32_t l1_bot = l1_top + trow_bytes;

    uint32_t last_tr_top = 0xFFFFFFFFu;
    uint32_t last_tr_bot = 0xFFFFFFFFu;

    for (uint32_t i = 0; i < n_otr; ++i) {
        const uint32_t otr = otr_start + i;
        cb_reserve_back(cb_in, 4u * ct_num);
        const uint32_t dst_base = get_write_ptr(cb_in);

        const uint32_t op_base = otr << 5;
        uint32_t op0 = op_base < out_px ? op_base : (out_px - 1u);
        uint32_t oy = op0 / out_w;
        uint32_t ox = op0 - oy * out_w;

        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t p00 = (oy << 1) * in_w + (ox << 1);
            const uint32_t p10 = p00 + in_w;
            const uint32_t tr_top = p00 >> 5;
            const uint32_t tr_bot = p10 >> 5;
            const uint32_t r_top = p00 & 31u;
            const uint32_t r_bot = p10 & 31u;

            bool need_wait = false;
            if (tr_top != last_tr_top) {
                noc_async_read(shard_trow_noc(tr_top, ct_num, tr_per_core, gx, y_l1_addr), l1_top, trow_bytes);
                last_tr_top = tr_top;
                need_wait = true;
            }
            if (tr_bot != last_tr_bot) {
                noc_async_read(shard_trow_noc(tr_bot, ct_num, tr_per_core, gx, y_l1_addr), l1_bot, trow_bytes);
                last_tr_bot = tr_bot;
                need_wait = true;
            }
            if (need_wait) noc_async_read_barrier();

            for (uint32_t ct = 0; ct < ct_num; ++ct) {
                const uint32_t d_ct = dst_base + (ct << 2) * TILE_BYTES;
                const uint32_t s_top = l1_top + ct * TILE_BYTES;
                const uint32_t s_bot = l1_bot + ct * TILE_BYTES;
                copy_tile_row(d_ct + 0u * TILE_BYTES, r, s_top, r_top);
                copy_tile_row(d_ct + 1u * TILE_BYTES, r, s_top, r_top + 1u);
                copy_tile_row(d_ct + 2u * TILE_BYTES, r, s_bot, r_bot);
                copy_tile_row(d_ct + 3u * TILE_BYTES, r, s_bot, r_bot + 1u);
            }

            if (op_base + r + 1u < out_px) {
                if (++ox == out_w) { ox = 0; ++oy; }
            }
        }
        cb_push_back(cb_in, 4u * ct_num);
    }
}
