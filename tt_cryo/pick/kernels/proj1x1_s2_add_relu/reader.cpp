// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Split-reader (BRISC + NCRISC) for fused 1x1 stride=2 projection + residual add + ReLU.
// Reads HEIGHT_SHARDED TILE input h (Cin=64, Kt=2) with stride=2 spatial sampling and
// row-multicasts (64, 128) bf16 weights (8 tiles = 16 KB) from DRAM.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr uint32_t base    = w_args.next_compile_time_args_offset();
    constexpr uint32_t Kt      = get_compile_time_arg_val(base + 0); // 2
    constexpr uint32_t Nt      = get_compile_time_arg_val(base + 1); // 4
    constexpr uint32_t RISC_ID = get_compile_time_arg_val(base + 2); // 0=BRISC (even), 1=NCRISC (odd)
    constexpr uint32_t H_IS_RM = get_compile_time_arg_val(base + 3); // 0=TILE, 1=ROW_MAJOR

    constexpr uint32_t cb_in_rm = (RISC_ID == 0) ? 0 : 4;
    constexpr uint32_t cb_tmp   = (RISC_ID == 0) ? 6 : 7;
    constexpr uint32_t cb_w     = 2;

    constexpr uint32_t W_TILES    = Kt * Nt;         // 8
    constexpr uint32_t W_BYTES    = 2048;            // bf16 tile
    constexpr uint32_t ROW_BYTES  = Kt * 64;         // 128 B
    constexpr uint32_t TROW_BYTES = Kt * 2048;       // 4096 B

    const uint32_t p_start     = get_arg_val<uint32_t>(0);
    const uint32_t n_blk       = get_arg_val<uint32_t>(1);
    const uint32_t is_sender   = get_arg_val<uint32_t>(2);
    const uint32_t mcast_start = get_arg_val<uint32_t>(3);
    const uint32_t mcast_end   = get_arg_val<uint32_t>(4);
    const uint32_t num_dests   = get_arg_val<uint32_t>(5);
    const uint32_t sender_xy   = get_arg_val<uint32_t>(6);

    const uint32_t h_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr     = get_common_arg_val<uint32_t>(1);
    const uint32_t W          = get_common_arg_val<uint32_t>(2);
    const uint32_t H_out      = get_common_arg_val<uint32_t>(3);
    const uint32_t W_out      = get_common_arg_val<uint32_t>(4);
    const uint32_t tr_per_c   = get_common_arg_val<uint32_t>(5);
    const uint32_t total_out  = H_out * W_out;

    // 1. Row-multicast weights on BRISC (all cores in row participate)
    if constexpr (RISC_ID == 0) {
        const uint32_t sem_ready_addr = get_semaphore(0);
        const uint32_t sem_valid_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
        volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

        cb_reserve_back(cb_w, W_TILES);
        const uint32_t w_ptr = get_write_ptr(cb_w);
        if (is_sender) {
            const auto s_w = TensorAccessor(w_args, w_addr, W_BYTES);
            for (uint32_t i = 0; i < W_TILES; ++i) {
                noc_async_read_page(i, s_w, w_ptr + i * W_BYTES);
            }
            noc_async_read_barrier();
            if (num_dests > 0) {
                noc_semaphore_wait(sem_ready, num_dests);
                noc_semaphore_set(sem_ready, 0);
                const uint32_t sx = mcast_start >> 16, sy = mcast_start & 0xFFFFu;
                const uint32_t ex = mcast_end >> 16,   ey = mcast_end & 0xFFFFu;
                const uint64_t w_mcast = get_noc_multicast_addr(sx, sy, ex, ey, w_ptr);
                noc_async_write_multicast(w_ptr, w_mcast, W_TILES * W_BYTES, num_dests);
                noc_semaphore_set(sem_valid, 1);
                const uint64_t sem_mcast = get_noc_multicast_addr(sx, sy, ex, ey, sem_valid_addr);
                noc_semaphore_set_multicast(sem_valid_addr, sem_mcast, num_dests);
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
        cb_push_back(cb_w, W_TILES);
    }

    if (n_blk == 0) return;

    uint32_t tmp_l1 = 0;
    if constexpr (H_IS_RM == 0) {
        tmp_l1 = get_write_ptr(cb_tmp);
    }
    uint32_t last_tr = 0xFFFFFFFFu;

    uint32_t p = p_start + (RISC_ID * 32);
    uint32_t oy_cur = p / W_out;
    uint32_t ox_cur = p - oy_cur * W_out;
    const uint32_t per_h_in = tr_per_c << 5;
    uint32_t hint_c = 0;
    uint32_t hint_p0 = 0;
    if constexpr (H_IS_RM == 1) {
        const uint32_t init_p = (oy_cur << 1) * W + (ox_cur << 1);
        hint_c = init_p / per_h_in;
        hint_p0 = hint_c * per_h_in;
    }
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);

    for (uint32_t blk = RISC_ID; blk < n_blk; blk += 2) {
        cb_reserve_back(cb_in_rm, Kt);
        const uint32_t dst_base = get_write_ptr(cb_in_rm);
        uint32_t oy = oy_cur;
        uint32_t ox = ox_cur;
        if constexpr (H_IS_RM == 1) {
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t dst_addr = dst_base + i * ROW_BYTES;
                if (p + i >= total_out) {
                    noc_async_read(zeros_noc_addr, dst_addr, ROW_BYTES);
                    continue;
                }
                const uint32_t src_pix = (oy << 1) * W + (ox << 1);
                while (src_pix >= hint_p0 + per_h_in) { ++hint_c; hint_p0 += per_h_in; }
                while (src_pix < hint_p0) { --hint_c; hint_p0 -= per_h_in; }
                const uint32_t xy = get_common_arg_val<uint32_t>(6 + hint_c);
                noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFFu, h_addr + (src_pix - hint_p0) * ROW_BYTES), dst_addr, ROW_BYTES);
                if (++ox == W_out) { ox = 0; ++oy; }
            }
            noc_async_read_barrier();
        } else {
            for (uint32_t i = 0; i < 32; ++i) {
                uint64_t* dst64 = reinterpret_cast<uint64_t*>(dst_base + i * ROW_BYTES);
                if (p + i >= total_out) {
                    for (uint32_t j = 0; j < (ROW_BYTES >> 3); ++j) dst64[j] = 0;
                    continue;
                }
                const uint32_t src_pix = (oy << 1) * W + (ox << 1);
                const uint32_t tr = src_pix >> 5;
                const uint32_t r_in_t = src_pix & 31u;
                if (tr != last_tr) {
                    const uint32_t sc = tr / tr_per_c;
                    const uint32_t ltr = tr - sc * tr_per_c;
                    const uint32_t xy = get_common_arg_val<uint32_t>(6 + sc);
                    noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFFu, h_addr + ltr * TROW_BYTES), tmp_l1, TROW_BYTES);
                    noc_async_read_barrier();
                    last_tr = tr;
                }
                const uint32_t face_y = r_in_t >> 4;
                const uint32_t fy = r_in_t & 15u;
                const uint32_t f0_off = (face_y << 10) + (fy << 5);
                const uint32_t f1_off = f0_off + 512u;
                for (uint32_t tc = 0; tc < Kt; ++tc) {
                    const uint32_t tb = tmp_l1 + (tc << 11);
                    const uint64_t* s0 = reinterpret_cast<const uint64_t*>(tb + f0_off);
                    const uint64_t* s1 = reinterpret_cast<const uint64_t*>(tb + f1_off);
                    dst64[0] = s0[0]; dst64[1] = s0[1]; dst64[2] = s0[2]; dst64[3] = s0[3];
                    dst64[4] = s1[0]; dst64[5] = s1[1]; dst64[6] = s1[2]; dst64[7] = s1[3];
                    dst64 += 8;
                }
                if (++ox == W_out) { ox = 0; ++oy; }
            }
        }
        cb_push_back(cb_in_rm, Kt);

        p += 64;
        ox_cur += 64;
        while (ox_cur >= W_out) {
            ox_cur -= W_out;
            ++oy_cur;
        }
    }
}
