// Reader for L1 HEIGHT_SHARDED -> SFPU 2x2 max-pool -> cropped DRAM TILE_LAYOUT.
// Reads 4 input tiles (a0, a1, b0, b1) directly from L1 shards over NoC, deinterleaves even/odd x.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* dst, const uint32_t* src) {
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    dst[4] = src[4]; dst[5] = src[5]; dst[6] = src[6]; dst[7] = src[7];
}

static FORCE_INLINE void split_half(const uint32_t* in_t, uint32_t* ev_half, uint32_t* od_half) {
    for (uint32_t k = 0; k < 8; ++k) {
        copy32(ev_half + k * 8u, in_t + (2u * k) * 8u);
        copy32(od_half + k * 8u, in_t + (2u * k + 1u) * 8u);
        copy32(ev_half + 128u + k * 8u, in_t + 128u + (2u * k) * 8u);
        copy32(od_half + 128u + k * 8u, in_t + 128u + (2u * k + 1u) * 8u);
        copy32(ev_half + (8u + k) * 8u, in_t + 256u + (2u * k) * 8u);
        copy32(od_half + (8u + k) * 8u, in_t + 256u + (2u * k + 1u) * 8u);
        copy32(ev_half + 128u + (8u + k) * 8u, in_t + 384u + (2u * k) * 8u);
        copy32(od_half + 128u + (8u + k) * 8u, in_t + 384u + (2u * k + 1u) * 8u);
    }
}

static FORCE_INLINE uint64_t shard_tile_noc(
    uint32_t tr, uint32_t ct, uint32_t ct_num, uint32_t tr_per_core,
    uint32_t gx, uint32_t y_l1_addr
) {
    const uint32_t cid = tr / tr_per_core;
    const uint32_t ltr = tr - cid * tr_per_core;
    const uint32_t cy = cid / gx;
    const uint32_t cx = cid - cy * gx;
    const uint32_t nx = get_common_arg_val<uint32_t>(4u + cx);
    const uint32_t ny = get_common_arg_val<uint32_t>(4u + gx + cy);
    return get_noc_addr(nx, ny, y_l1_addr + (ltr * ct_num + ct) * 2048u);
}

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(1);
    constexpr uint32_t ct_num = get_compile_time_arg_val(2);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t y_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wt = get_common_arg_val<uint32_t>(1);           // W / 32
    const uint32_t tr_per_core = get_common_arg_val<uint32_t>(2);  // input shard height / 32
    const uint32_t gx = get_common_arg_val<uint32_t>(3);           // grid x

    const uint32_t local_otr_start = get_arg_val<uint32_t>(0);     // starting pooled tile-row in strip
    const uint32_t n_otr = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    cb_reserve_back(cb_tmp, 4);
    const uint32_t l1_tmp = get_write_ptr(cb_tmp);

    uint32_t h0 = 2u * local_otr_start;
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
            noc_async_read(shard_tile_noc(tr_a0, ct, ct_num, tr_per_core, gx, y_l1_addr), l1_tmp + 0u * TILE_BYTES, TILE_BYTES);
            noc_async_read(shard_tile_noc(tr_a1, ct, ct_num, tr_per_core, gx, y_l1_addr), l1_tmp + 1u * TILE_BYTES, TILE_BYTES);
            noc_async_read(shard_tile_noc(tr_b0, ct, ct_num, tr_per_core, gx, y_l1_addr), l1_tmp + 2u * TILE_BYTES, TILE_BYTES);
            noc_async_read(shard_tile_noc(tr_b1, ct, ct_num, tr_per_core, gx, y_l1_addr), l1_tmp + 3u * TILE_BYTES, TILE_BYTES);
            noc_async_read_barrier();

            cb_reserve_back(cb_in, 4);
            const uint32_t dst = get_write_ptr(cb_in);
            uint32_t* t0 = reinterpret_cast<uint32_t*>(dst + 0u * TILE_BYTES);
            uint32_t* t1 = reinterpret_cast<uint32_t*>(dst + 1u * TILE_BYTES);
            uint32_t* t2 = reinterpret_cast<uint32_t*>(dst + 2u * TILE_BYTES);
            uint32_t* t3 = reinterpret_cast<uint32_t*>(dst + 3u * TILE_BYTES);
            split_half(reinterpret_cast<const uint32_t*>(l1_tmp + 0u * TILE_BYTES), t0, t1);
            split_half(reinterpret_cast<const uint32_t*>(l1_tmp + 2u * TILE_BYTES), t0 + 256u, t1 + 256u);
            split_half(reinterpret_cast<const uint32_t*>(l1_tmp + 1u * TILE_BYTES), t2, t3);
            split_half(reinterpret_cast<const uint32_t*>(l1_tmp + 3u * TILE_BYTES), t2 + 256u, t3 + 256u);
            cb_push_back(cb_in, 4);
        }
    }
}
