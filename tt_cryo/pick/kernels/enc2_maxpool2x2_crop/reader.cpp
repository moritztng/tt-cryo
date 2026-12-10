// Reader for L1 HEIGHT_SHARDED -> SFPU 2x2 max-pool -> cropped DRAM TILE_LAYOUT.
// Reads full tile-rows (ct_num * 2048 B) in 1 NoC read per row, double-buffered in cb_tmp
// so NoC reads of the next output tile-row overlap with split_half of the current one.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy32(uint32_t* __restrict dst, const uint32_t* __restrict src) {
    uint32_t a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
    uint32_t a4 = src[4], a5 = src[5], a6 = src[6], a7 = src[7];
    dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
    dst[4] = a4; dst[5] = a5; dst[6] = a6; dst[7] = a7;
}

static FORCE_INLINE void split_half(const uint32_t* __restrict in_t, uint32_t* __restrict ev_half, uint32_t* __restrict od_half) {
    for (uint32_t k = 0; k < 8; ++k) {
        const uint32_t r0 = (2u * k) * 8u;
        const uint32_t r1 = r0 + 8u;
        const uint32_t dk = k * 8u;
        copy32(ev_half + dk, in_t + r0);
        copy32(od_half + dk, in_t + r1);
        copy32(ev_half + 128u + dk, in_t + 128u + r0);
        copy32(od_half + 128u + dk, in_t + 128u + r1);
        copy32(ev_half + 64u + dk, in_t + 256u + r0);
        copy32(od_half + 64u + dk, in_t + 256u + r1);
        copy32(ev_half + 192u + dk, in_t + 384u + r0);
        copy32(od_half + 192u + dk, in_t + 384u + r1);
    }
}

static FORCE_INLINE uint64_t shard_trow_noc(
    uint32_t tr, uint32_t ct_num, uint32_t tr_per_core, uint32_t gx, uint32_t y_l1_addr
) {
    const uint32_t cid = tr / tr_per_core;
    const uint32_t ltr = tr - cid * tr_per_core;
    const uint32_t cy = cid / gx;
    const uint32_t cx = cid - cy * gx;
    const uint32_t nx = get_common_arg_val<uint32_t>(4u + cx);
    const uint32_t ny = get_common_arg_val<uint32_t>(4u + gx + cy);
    return get_noc_addr(nx, ny, y_l1_addr + ltr * ct_num * 2048u);
}

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(1);
    constexpr uint32_t ct_num = get_compile_time_arg_val(2);
    constexpr uint32_t TILE_BYTES = 2048u;
    const uint32_t trow_bytes = ct_num * TILE_BYTES;

    const uint32_t y_l1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wt = get_common_arg_val<uint32_t>(1);
    const uint32_t tr_per_core = get_common_arg_val<uint32_t>(2);
    const uint32_t gx = get_common_arg_val<uint32_t>(3);

    const uint32_t local_otr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_otr = get_arg_val<uint32_t>(1);
    if (n_otr == 0) return;

    // 2 ping-pong slots of 4 tile-rows each (4 * ct_num tiles per slot)
    cb_reserve_back(cb_tmp, 8u * ct_num);
    const uint32_t l1_slots[2] = { get_write_ptr(cb_tmp), get_write_ptr(cb_tmp) + 4u * trow_bytes };

    uint32_t h0 = 2u * local_otr_start;
    uint32_t oy = h0 / wt;
    uint32_t tx = h0 - oy * wt;

    auto issue_read = [&](uint32_t slot) {
        const uint32_t oy_a = oy, tx_a = tx;
        if (++tx == wt) { tx = 0; ++oy; }
        const uint32_t oy_b = oy, tx_b = tx;
        if (++tx == wt) { tx = 0; ++oy; }
        const uint32_t tr_a0 = (2u * oy_a) * wt + tx_a;
        const uint32_t tr_a1 = (2u * oy_a + 1u) * wt + tx_a;
        const uint32_t tr_b0 = (2u * oy_b) * wt + tx_b;
        const uint32_t tr_b1 = (2u * oy_b + 1u) * wt + tx_b;
        const uint32_t base = l1_slots[slot];
        noc_async_read(shard_trow_noc(tr_a0, ct_num, tr_per_core, gx, y_l1_addr), base + 0u * trow_bytes, trow_bytes);
        noc_async_read(shard_trow_noc(tr_a1, ct_num, tr_per_core, gx, y_l1_addr), base + 1u * trow_bytes, trow_bytes);
        noc_async_read(shard_trow_noc(tr_b0, ct_num, tr_per_core, gx, y_l1_addr), base + 2u * trow_bytes, trow_bytes);
        noc_async_read(shard_trow_noc(tr_b1, ct_num, tr_per_core, gx, y_l1_addr), base + 3u * trow_bytes, trow_bytes);
    };

    issue_read(0);
    for (uint32_t i = 0; i < n_otr; ++i) {
        const uint32_t cur_slot = i & 1u;
        noc_async_read_barrier();
        if (i + 1u < n_otr) issue_read(cur_slot ^ 1u);

        const uint32_t base = l1_slots[cur_slot];
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            cb_reserve_back(cb_in, 4);
            const uint32_t dst = get_write_ptr(cb_in);
            uint32_t* t0 = reinterpret_cast<uint32_t*>(dst + 0u * TILE_BYTES);
            uint32_t* t1 = reinterpret_cast<uint32_t*>(dst + 1u * TILE_BYTES);
            uint32_t* t2 = reinterpret_cast<uint32_t*>(dst + 2u * TILE_BYTES);
            uint32_t* t3 = reinterpret_cast<uint32_t*>(dst + 3u * TILE_BYTES);
            const uint32_t ct_off = ct * TILE_BYTES;
            split_half(reinterpret_cast<const uint32_t*>(base + 0u * trow_bytes + ct_off), t0, t1);
            split_half(reinterpret_cast<const uint32_t*>(base + 2u * trow_bytes + ct_off), t0 + 256u, t1 + 256u);
            split_half(reinterpret_cast<const uint32_t*>(base + 1u * trow_bytes + ct_off), t2, t3);
            split_half(reinterpret_cast<const uint32_t*>(base + 3u * trow_bytes + ct_off), t2 + 256u, t3 + 256u);
            cb_push_back(cb_in, 4);
        }
    }
}
