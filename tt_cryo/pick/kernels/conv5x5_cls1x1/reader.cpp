// SPDX-FileCopyrightText: © 2026 Moritz / ai& Bio
// SPDX-License-Identifier: Apache-2.0
//
// Fused crop + conv4 (5x5, 128->256, bfp8) + conv5 (1x1, 256->1) reader for Blackhole.
// Row-multicasts w4 (800 bfp8 tiles), b4 (8 bf16), w5 (8 bf16), b5 (1 bf16) from DRAM,
// then streams 5 ky-rows (20 tiles each) per 32-pixel output block from height-sharded L1 h_l1.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto w4_args = TensorAccessorArgs<0>();
    constexpr auto b4_args = TensorAccessorArgs<w4_args.next_compile_time_args_offset()>();
    constexpr auto w5_args = TensorAccessorArgs<b4_args.next_compile_time_args_offset()>();
    constexpr auto b5_args = TensorAccessorArgs<w5_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = b5_args.next_compile_time_args_offset();
    constexpr uint32_t CROP = get_compile_time_arg_val(base + 0);

    constexpr uint32_t cb_w4      = 1;
    constexpr uint32_t cb_b4      = 2;
    constexpr uint32_t cb_w5      = 3;
    constexpr uint32_t cb_b5      = 4;
    constexpr uint32_t cb_in_rm   = 5;
    constexpr uint32_t cb_scratch = 8;

    constexpr uint32_t Kt         = 4;
    constexpr uint32_t Nt         = 8;
    constexpr uint32_t W4_TILES   = 25 * Kt * Nt; // 800
    constexpr uint32_t W4_BYTES   = 1088;
    constexpr uint32_t BF16_BYTES = 2048;
    constexpr uint32_t ROW_BYTES  = Kt * 64;      // 256 B per pixel (128 bf16 ch)
    constexpr uint32_t TAP_BYTES  = 32 * ROW_BYTES; // 8192 B (4 tiles)
    constexpr uint32_t KY_TILES   = 5 * Kt;       // 20 tiles per ky row

    const uint32_t t_start     = get_arg_val<uint32_t>(0);
    const uint32_t n_blk       = get_arg_val<uint32_t>(1);
    const uint32_t my_xy       = get_arg_val<uint32_t>(2); // (x << 16) | y
    const uint32_t is_sender   = get_arg_val<uint32_t>(3);
    const uint32_t mcast_start = get_arg_val<uint32_t>(4);
    const uint32_t mcast_end   = get_arg_val<uint32_t>(5);
    const uint32_t num_dests   = get_arg_val<uint32_t>(6);
    const uint32_t sender_xy   = get_arg_val<uint32_t>(7);

    const uint32_t x_addr      = get_common_arg_val<uint32_t>(0);
    const uint32_t w4_addr     = get_common_arg_val<uint32_t>(1);
    const uint32_t b4_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t w5_addr     = get_common_arg_val<uint32_t>(3);
    const uint32_t b5_addr     = get_common_arg_val<uint32_t>(4);
    const uint32_t H_in        = get_common_arg_val<uint32_t>(5);
    const uint32_t W_in        = get_common_arg_val<uint32_t>(6);
    const uint32_t H_out       = get_common_arg_val<uint32_t>(7);
    const uint32_t W_out       = get_common_arg_val<uint32_t>(8);
    const uint32_t per_h_in    = get_common_arg_val<uint32_t>(9);
    const uint32_t n_src_cores = get_common_arg_val<uint32_t>(10);
    const uint32_t total_out   = H_out * W_out;
    (void)H_in;

    // 1. Row-multicast w4, b4, w5, b5 (all cores in row participate even if n_blk==0)
    {
        const uint32_t sem_ready_addr = get_semaphore(0);
        const uint32_t sem_valid_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
        volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

        cb_reserve_back(cb_w4, W4_TILES);
        cb_reserve_back(cb_b4, Nt);
        cb_reserve_back(cb_w5, Nt);
        cb_reserve_back(cb_b5, 1);
        const uint32_t w4_ptr = get_write_ptr(cb_w4);
        const uint32_t b4_ptr = get_write_ptr(cb_b4);
        const uint32_t w5_ptr = get_write_ptr(cb_w5);
        const uint32_t b5_ptr = get_write_ptr(cb_b5);

        if (is_sender) {
            const auto s_w4 = TensorAccessor(w4_args, w4_addr, W4_BYTES);
            for (uint32_t i = 0; i < W4_TILES; ++i) {
                noc_async_read_page(i, s_w4, w4_ptr + i * W4_BYTES);
            }
            const auto s_b4 = TensorAccessor(b4_args, b4_addr, BF16_BYTES);
            for (uint32_t i = 0; i < Nt; ++i) {
                noc_async_read_page(i, s_b4, b4_ptr + i * BF16_BYTES);
            }
            const auto s_w5 = TensorAccessor(w5_args, w5_addr, BF16_BYTES);
            for (uint32_t i = 0; i < Nt; ++i) {
                noc_async_read_page(i, s_w5, w5_ptr + i * BF16_BYTES);
            }
            const auto s_b5 = TensorAccessor(b5_args, b5_addr, BF16_BYTES);
            noc_async_read_page(0, s_b5, b5_ptr);
            noc_async_read_barrier();

            if (num_dests > 0) {
                noc_semaphore_wait(sem_ready, num_dests);
                noc_semaphore_set(sem_ready, 0);
                const uint32_t sx = mcast_start >> 16, sy = mcast_start & 0xFFFFu;
                const uint32_t ex = mcast_end >> 16,   ey = mcast_end & 0xFFFFu;
                noc_async_write_multicast(w4_ptr, get_noc_multicast_addr(sx, sy, ex, ey, w4_ptr), W4_TILES * W4_BYTES, num_dests);
                noc_async_write_multicast(b4_ptr, get_noc_multicast_addr(sx, sy, ex, ey, b4_ptr), Nt * BF16_BYTES, num_dests);
                noc_async_write_multicast(w5_ptr, get_noc_multicast_addr(sx, sy, ex, ey, w5_ptr), Nt * BF16_BYTES, num_dests);
                noc_async_write_multicast(b5_ptr, get_noc_multicast_addr(sx, sy, ex, ey, b5_ptr), BF16_BYTES, num_dests);
                noc_semaphore_set(sem_valid, 1);
                noc_semaphore_set_multicast(sem_valid_addr, get_noc_multicast_addr(sx, sy, ex, ey, sem_valid_addr), num_dests);
                noc_async_write_barrier();
                noc_semaphore_set(sem_valid, 0);
            }
        } else {
            noc_semaphore_set(sem_valid, 0);
            const uint64_t s_noc = get_noc_addr(sender_xy >> 16, sender_xy & 0xFFFFu, sem_ready_addr);
            noc_semaphore_inc(s_noc, 1);
            noc_semaphore_wait(sem_valid, 1);
            noc_semaphore_set(sem_valid, 0);
        }

        cb_push_back(cb_w4, W4_TILES);
        cb_push_back(cb_b4, Nt);
        cb_push_back(cb_w5, Nt);
        cb_push_back(cb_b5, 1);
    }

    if (n_blk == 0) return;

    const uint32_t my_x = my_xy >> 16;
    const uint32_t my_y = my_xy & 0xFFFFu;
    const uint32_t scratch_ptr = get_write_ptr(cb_scratch);

    const uint32_t p_start = t_start * 32u;
    uint32_t init_oy = p_start / W_out;
    uint32_t init_ox = p_start - init_oy * W_out;
    uint32_t init_p = (init_oy + CROP) * W_in + (init_ox + CROP);
    uint32_t hint_c = init_p / per_h_in;
    if (hint_c >= n_src_cores) hint_c = n_src_cores - 1;
    uint32_t hint_p0 = hint_c * per_h_in;

    auto read_contig = [&](uint32_t src_p, uint32_t count, uint32_t dst_l1) {
        uint32_t c = hint_c;
        uint32_t cp0 = hint_p0;
        if (src_p < cp0) {
            do { --c; cp0 -= per_h_in; } while (src_p < cp0);
        } else {
            while (src_p >= cp0 + per_h_in) { ++c; cp0 += per_h_in; }
        }
        hint_c = c;
        hint_p0 = cp0;

        uint32_t rem = count;
        uint32_t off = src_p - cp0;
        uint32_t d = dst_l1;
        while (rem > 0) {
            const uint32_t take = (per_h_in - off) < rem ? (per_h_in - off) : rem;
            const uint32_t cxy = get_common_arg_val<uint32_t>(11u + c);
            const uint64_t src_noc = get_noc_addr(cxy >> 16, cxy & 0xFFFFu, x_addr + off * ROW_BYTES);
            noc_async_read(src_noc, d, take * ROW_BYTES);
            d += take * ROW_BYTES;
            rem -= take;
            ++c;
            off = 0;
        }
    };

    // 2. Stream n_blk output blocks, 5 ky-rows per block
    for (uint32_t blk = 0; blk < n_blk; ++blk) {
        const uint32_t p0 = p_start + blk * 32u;
        const uint32_t valid = (p0 < total_out) ? (((total_out - p0) < 32u) ? (total_out - p0) : 32u) : 0u;
        const uint32_t oy0 = p0 / W_out;
        const uint32_t ox0 = p0 - oy0 * W_out;

        for (uint32_t ky = 0; ky < 5; ++ky) {
            cb_reserve_back(cb_in_rm, KY_TILES);
            const uint32_t dst_base = get_write_ptr(cb_in_rm);

            uint32_t p_done = 0;
            uint32_t oy = oy0;
            uint32_t ox = ox0;
            while (p_done < valid) {
                const uint32_t seg = ((W_out - ox) < (valid - p_done)) ? (W_out - ox) : (valid - p_done);
                const uint32_t src_p = (oy + CROP + ky) * W_in + (ox + CROP);
                read_contig(src_p, seg + 4u, scratch_ptr);
                noc_async_read_barrier();

                for (uint32_t kx = 0; kx < 5; ++kx) {
                    const uint64_t loc_src = get_noc_addr(my_x, my_y, scratch_ptr + kx * ROW_BYTES);
                    noc_async_read(loc_src, dst_base + kx * TAP_BYTES + p_done * ROW_BYTES, seg * ROW_BYTES);
                }
                noc_async_read_barrier();

                p_done += seg;
                ox += seg;
                if (ox == W_out) {
                    ox = 0;
                    ++oy;
                }
            }
            cb_push_back(cb_in_rm, KY_TILES);
        }
    }
}
