// 220-RISC exact 2x nearest upsample of a row-strip [yi0..yi1) from DRAM TILE_LAYOUT (H*W, C)
// directly into L1 HEIGHT_SHARDED TILE_LAYOUT ((yi1-yi0)*2W, C). Requires W%16==0, yi0 even.
// Uses load-once-store-twice register duplication and 2-slot DRAM read prefetch.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void dup_row32(uint32_t* __restrict d0, uint32_t* __restrict d1, const uint32_t* __restrict src) {
    uint32_t a0 = src[0], a1 = src[1], a2 = src[2], a3 = src[3];
    uint32_t a4 = src[4], a5 = src[5], a6 = src[6], a7 = src[7];
    d0[0] = a0; d0[1] = a1; d0[2] = a2; d0[3] = a3;
    d0[4] = a4; d0[5] = a5; d0[6] = a6; d0[7] = a7;
    d1[0] = a0; d1[1] = a1; d1[2] = a2; d1[3] = a3;
    d1[4] = a4; d1[5] = a5; d1[6] = a6; d1[7] = a7;
}

static FORCE_INLINE void dup_half_to_tile(const uint32_t* __restrict in_half, uint32_t* __restrict out_t) {
    for (uint32_t k = 0; k < 8; ++k) {
        const uint32_t sk = k * 8u;
        const uint32_t d0 = (2u * k) * 8u;
        const uint32_t d1 = d0 + 8u;
        dup_row32(out_t + d0, out_t + d1, in_half + sk);
        dup_row32(out_t + 128u + d0, out_t + 128u + d1, in_half + 128u + sk);
        dup_row32(out_t + 256u + d0, out_t + 256u + d1, in_half + 64u + sk);
        dup_row32(out_t + 384u + d0, out_t + 384u + d1, in_half + 192u + sk);
    }
}

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_in = get_compile_time_arg_val(base + 0);   // 2 * ct_num tiles (double-buffered)
    constexpr uint32_t ct_num = get_compile_time_arg_val(base + 1);
    constexpr uint32_t TILE_BYTES = 2048u;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_l1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wh = get_common_arg_val<uint32_t>(2);
    const uint32_t yi0 = get_common_arg_val<uint32_t>(3);

    const uint32_t local_start = get_arg_val<uint32_t>(0);
    const uint32_t strip_tr_start = get_arg_val<uint32_t>(1);
    const uint32_t n_tr = get_arg_val<uint32_t>(2);
    if (n_tr == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, TILE_BYTES);
    const uint32_t row_bytes = ct_num * TILE_BYTES;
    cb_reserve_back(cb_in, 2u * ct_num);
    const uint32_t l1_buf[2] = { get_write_ptr(cb_in), get_write_ptr(cb_in) + row_bytes };

    uint32_t oy = yi0 + (strip_tr_start / wh);
    uint32_t hx = strip_tr_start % wh;

    auto calc_itr = [&](uint32_t y, uint32_t x) -> uint32_t {
        return ((y >> 1) * wh + x) >> 1;
    };

    uint32_t cur_slot = 0;
    uint32_t cur_itr = calc_itr(oy, hx);
    for (uint32_t ct = 0; ct < ct_num; ++ct) {
        noc_async_read_page(cur_itr * ct_num + ct, s_in, l1_buf[0] + ct * TILE_BYTES);
    }
    bool pending_read = true;
    uint32_t pref_itr = 0xFFFFFFFFu;

    for (uint32_t i = 0; i < n_tr; ++i) {
        const uint32_t h_idx = (oy >> 1) * wh + hx;
        const uint32_t half_off = (h_idx & 1u) ? 256u : 0u;

        // Compute next iteration coordinates to decide whether to prefetch into the other slot
        uint32_t ny = oy, nx = hx + 1u;
        if (nx == wh) { nx = 0; ++ny; }
        const uint32_t next_itr = (i + 1u < n_tr) ? calc_itr(ny, nx) : 0xFFFFFFFFu;

        if (pending_read) {
            noc_async_read_barrier();
            pending_read = false;
        }
        if (next_itr != 0xFFFFFFFFu && next_itr != cur_itr && next_itr != pref_itr) {
            const uint32_t other = cur_slot ^ 1u;
            for (uint32_t ct = 0; ct < ct_num; ++ct) {
                noc_async_read_page(next_itr * ct_num + ct, s_in, l1_buf[other] + ct * TILE_BYTES);
            }
            pref_itr = next_itr;
            pending_read = true;
        }

        const uint32_t dst_base = out_l1_addr + (local_start + i) * row_bytes;
        const uint32_t src_base = l1_buf[cur_slot];
        for (uint32_t ct = 0; ct < ct_num; ++ct) {
            const uint32_t* in_t = reinterpret_cast<const uint32_t*>(src_base + ct * TILE_BYTES);
            uint32_t* out_t = reinterpret_cast<uint32_t*>(dst_base + ct * TILE_BYTES);
            dup_half_to_tile(in_t + half_off, out_t);
        }

        oy = ny;
        hx = nx;
        if (next_itr != cur_itr) {
            cur_slot ^= 1u;
            cur_itr = next_itr;
            pref_itr = 0xFFFFFFFFu;
        }
    }
}
