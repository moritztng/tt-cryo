// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// Split-reader (BRISC NoC0 + NCRISC NoC1) height-sharded 3x3 conv2d reader for Blackhole.
// Uses 1D row-multicast for weights+bias (10 row leaders read DRAM in parallel and multicast
// along each row -> 11x less DRAM traffic, zero bank contention).
// Supports optional compile-time border crop (CROP > 0) and cropped TILE residual reading (READ_RES_TILE == 1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = b_args.next_compile_time_args_offset();
    constexpr uint32_t Kt            = get_compile_time_arg_val(base + 0);
    constexpr uint32_t Nt            = get_compile_time_arg_val(base + 1);
    constexpr uint32_t DIL           = get_compile_time_arg_val(base + 2);
    constexpr uint32_t STRIDE        = get_compile_time_arg_val(base + 3);
    constexpr uint32_t RISC_ID       = get_compile_time_arg_val(base + 4); // 0=BRISC (even), 1=NCRISC (odd)
    constexpr uint32_t CROP          = get_compile_time_arg_val(base + 5); // 0 or border crop (e.g. 6)
    constexpr uint32_t READ_RES_TILE = get_compile_time_arg_val(base + 6); // 0 or 1 (cropped TILE residual -> cb7/cb8)

    constexpr uint32_t cb_in_rm   = (RISC_ID == 0) ? 0 : 4;
    constexpr uint32_t cb_w       = 2;
    constexpr uint32_t cb_b       = 3;
    constexpr uint32_t cb_res_rm  = (RISC_ID == 0) ? 7 : 8;
    constexpr uint32_t cb_res_tmp = (RISC_ID == 0) ? 9 : 10;

    constexpr uint32_t ROW_BYTES     = Kt * 64;
    constexpr uint32_t TAP_BYTES     = 32 * ROW_BYTES;
    constexpr uint32_t IN_TILES      = 9 * Kt;
    constexpr uint32_t W_TILES       = 9 * Kt * Nt;
    constexpr uint32_t W_BYTES       = 1088;
    constexpr uint32_t B_BYTES       = 2048;
    constexpr uint32_t RES_ROW_BYTES = Nt * 64;
    constexpr uint32_t RES_TROW_B    = Nt * 2048;

    const uint32_t p_start      = get_arg_val<uint32_t>(0);
    const uint32_t n_blk        = get_arg_val<uint32_t>(1);
    const uint32_t my_cid       = get_arg_val<uint32_t>(2);
    const uint32_t is_sender    = get_arg_val<uint32_t>(3);
    const uint32_t mcast_start  = get_arg_val<uint32_t>(4); // (x << 16) | y
    const uint32_t mcast_end    = get_arg_val<uint32_t>(5); // (x << 16) | y
    const uint32_t num_dests    = get_arg_val<uint32_t>(6); // receivers in this row
    const uint32_t sender_xy    = get_arg_val<uint32_t>(7); // (x << 16) | y of row leader

    const uint32_t x_addr      = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr      = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr      = get_common_arg_val<uint32_t>(2);
    const uint32_t H           = get_common_arg_val<uint32_t>(3);
    const uint32_t W           = get_common_arg_val<uint32_t>(4);
    const uint32_t H_out       = get_common_arg_val<uint32_t>(5);
    const uint32_t W_out       = get_common_arg_val<uint32_t>(6);
    const uint32_t per_h_in    = get_common_arg_val<uint32_t>(7);
    const uint32_t res_addr    = get_common_arg_val<uint32_t>(8);
    const uint32_t per_h_res   = get_common_arg_val<uint32_t>(9);
    const uint32_t n_src_cores = get_common_arg_val<uint32_t>(10);
    const uint32_t res_xy_off  = 11u + n_src_cores;
    const uint32_t total_out   = H_out * W_out;

    // 1. Row-multicast weights & bias on BRISC (ALL cores in row participate even if n_blk==0!)
    if constexpr (RISC_ID == 0) {
        const uint32_t sem_ready_addr = get_semaphore(0);
        const uint32_t sem_valid_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
        volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_valid_addr);

        cb_reserve_back(cb_w, W_TILES);
        cb_reserve_back(cb_b, Nt);
        const uint32_t w_ptr = get_write_ptr(cb_w);
        const uint32_t b_ptr = get_write_ptr(cb_b);

        if (is_sender) {
            const auto s_w = TensorAccessor(w_args, w_addr, W_BYTES);
            for (uint32_t i = 0; i < W_TILES; ++i) {
                noc_async_read_page(i, s_w, w_ptr + i * W_BYTES);
            }
            const auto s_b = TensorAccessor(b_args, b_addr, B_BYTES);
            for (uint32_t i = 0; i < Nt; ++i) {
                noc_async_read_page(i, s_b, b_ptr + i * B_BYTES);
            }
            noc_async_read_barrier();
            if (num_dests > 0) {
                noc_semaphore_wait(sem_ready, num_dests);
                noc_semaphore_set(sem_ready, 0);
                const uint32_t sx = mcast_start >> 16, sy = mcast_start & 0xFFFFu;
                const uint32_t ex = mcast_end >> 16,   ey = mcast_end & 0xFFFFu;
                const uint64_t w_mcast = get_noc_multicast_addr(sx, sy, ex, ey, w_ptr);
                const uint64_t b_mcast = get_noc_multicast_addr(sx, sy, ex, ey, b_ptr);
                noc_async_write_multicast(w_ptr, w_mcast, W_TILES * W_BYTES, num_dests);
                noc_async_write_multicast(b_ptr, b_mcast, Nt * B_BYTES, num_dests);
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
        cb_push_back(cb_b, Nt);
    }

    if (n_blk == 0) return;

    uint32_t hint_c = my_cid;
    if constexpr (STRIDE != 1 || CROP != 0) {
        uint32_t init_oy = p_start / W_out;
        uint32_t init_ox = p_start - init_oy * W_out;
        uint32_t init_p = (STRIDE == 1) ? ((init_oy + CROP) * W + (init_ox + CROP)) : ((init_oy << 1) * W + (init_ox << 1));
        hint_c = init_p / per_h_in;
        if (hint_c >= n_src_cores) hint_c = n_src_cores - 1;
    }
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
        uint32_t off = src_p - cp0;
        uint32_t avail = per_h_in - off;
        if (count <= avail) {
            uint32_t xy = get_common_arg_val<uint32_t>(11u + c);
            noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFFu, x_addr + off * ROW_BYTES), dst_l1, count * ROW_BYTES);
            return;
        }
        uint32_t rem = count;
        while (rem > 0) {
            uint32_t take = rem < avail ? rem : avail;
            uint32_t xy = get_common_arg_val<uint32_t>(11u + c);
            noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFFu, x_addr + off * ROW_BYTES), dst_l1, take * ROW_BYTES);
            dst_l1 += take * ROW_BYTES;
            rem -= take;
            ++c;
            off = 0;
            avail = per_h_in;
        }
    };

    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
    auto zero_rows = [&](uint32_t dst_l1, uint32_t count) {
        uint32_t rem = count * ROW_BYTES;
        while (rem > 0) {
            const uint32_t take = rem < MEM_ZEROS_SIZE ? rem : MEM_ZEROS_SIZE;
            noc_async_read(zeros_noc_addr, dst_l1, take);
            dst_l1 += take;
            rem -= take;
        }
    };

    uint32_t res_tmp_addr = 0;
    uint32_t cur_rc = 0xFFFFFFFFu, cur_rtr = 0xFFFFFFFFu;
    if constexpr (READ_RES_TILE == 1) {
        res_tmp_addr = get_write_ptr(cb_res_tmp);
    }

    constexpr uint32_t BLK_START = 1u - RISC_ID; // NCRISC (1) starts at blk 0 immediately; BRISC (0) starts at blk 1 after weight mcast
    uint32_t p = p_start + (BLK_START * 32);
    uint32_t oy_cur = p / W_out;
    uint32_t ox_cur = p - oy_cur * W_out;
    const int32_t dW = static_cast<int32_t>(DIL * W);
    const int32_t dI = static_cast<int32_t>(DIL);

    for (uint32_t blk = BLK_START; blk < n_blk; blk += 2) {
        const bool fast_s1 = (STRIDE == 1)
            && (p + 32 <= total_out)
            && (ox_cur + 32 <= W_out)
            && ((CROP >= DIL) || (ox_cur >= DIL && ox_cur + 32 + DIL <= W && oy_cur >= DIL && oy_cur + DIL < H));
        const bool fast_s2_d2 = (STRIDE == 2 && DIL == 2)
            && (p + 32 <= total_out)
            && (ox_cur + 32 <= W_out)
            && (ox_cur >= 1) && ((ox_cur + 31) * 2 + 2 < W)
            && (oy_cur >= 1) && (oy_cur * 2 + 2 < H);

        cb_reserve_back(cb_in_rm, IN_TILES);
        uint32_t blk_base = get_write_ptr(cb_in_rm);
        if (fast_s1) {
            const int32_t p_i = static_cast<int32_t>((oy_cur + CROP) * W + (ox_cur + CROP));
            for (int32_t ky = -1; ky <= 1; ++ky) {
                const int32_t row_p = p_i + ky * dW;
                const uint32_t t0 = blk_base + static_cast<uint32_t>((ky + 1) * 3) * TAP_BYTES;
                const uint32_t t1 = t0 + TAP_BYTES;
                const uint32_t t2 = t1 + TAP_BYTES;
                read_contig(static_cast<uint32_t>(row_p - dI),      32, t0);
                read_contig(static_cast<uint32_t>(row_p + 32 - dI), DIL, t1 + (32u - DIL) * ROW_BYTES);
                read_contig(static_cast<uint32_t>(row_p + 32),      DIL, t2 + (32u - DIL) * ROW_BYTES);
            }
            noc_async_read_barrier();
            for (int32_t ky = -1; ky <= 1; ++ky) {
                const uint32_t t0 = blk_base + static_cast<uint32_t>((ky + 1) * 3) * TAP_BYTES;
                const uint32_t t1 = t0 + TAP_BYTES;
                const uint32_t t2 = t1 + TAP_BYTES;
                noc_async_read(get_noc_addr(t0 + DIL * ROW_BYTES),        t1, (32u - DIL) * ROW_BYTES);
                noc_async_read(get_noc_addr(t0 + (2u * DIL) * ROW_BYTES), t2, (32u - 2u * DIL) * ROW_BYTES);
                noc_async_read(get_noc_addr(t1 + (32u - DIL) * ROW_BYTES), t2 + (32u - 2u * DIL) * ROW_BYTES, DIL * ROW_BYTES);
            }
        } else if (fast_s2_d2) {
            // For stride=2, dil=2, taps kx=-1,0,+1 shift by 2 input pixels = 1 output step.
            // Read only 34 unique even pixels per row (102 reads instead of 288), then local-NOC copy overlaps.
            const uint32_t base_p = (oy_cur << 1) * W + (ox_cur << 1);
            for (int32_t ky = -1; ky <= 1; ++ky) {
                const uint32_t row_p = static_cast<uint32_t>(static_cast<int32_t>(base_p) + ky * dW);
                const uint32_t t_m1 = blk_base + static_cast<uint32_t>((ky + 1) * 3) * TAP_BYTES;
                const uint32_t t_0  = t_m1 + TAP_BYTES;
                const uint32_t t_p1 = t_0  + TAP_BYTES;
                for (uint32_t i = 0; i < 32; ++i) {
                    read_contig(row_p - 2u + (i << 1), 1, t_m1 + i * ROW_BYTES);
                }
                read_contig(row_p + 62u, 1, t_0  + 31u * ROW_BYTES);
                read_contig(row_p + 64u, 1, t_p1 + 31u * ROW_BYTES);
            }
            noc_async_read_barrier();
            for (int32_t ky = -1; ky <= 1; ++ky) {
                const uint32_t t_m1 = blk_base + static_cast<uint32_t>((ky + 1) * 3) * TAP_BYTES;
                const uint32_t t_0  = t_m1 + TAP_BYTES;
                const uint32_t t_p1 = t_0  + TAP_BYTES;
                noc_async_read(get_noc_addr(t_m1 + ROW_BYTES),      t_0,                   31u * ROW_BYTES);
                noc_async_read(get_noc_addr(t_m1 + 2u * ROW_BYTES), t_p1,                  30u * ROW_BYTES);
                noc_async_read(get_noc_addr(t_0  + 31u * ROW_BYTES), t_p1 + 30u * ROW_BYTES, ROW_BYTES);
            }
        } else {
            uint32_t tap_i = 0;
            for (int32_t ky = -1; ky <= 1; ++ky) {
                for (int32_t kx = -1; kx <= 1; ++kx) {
                    uint32_t dst_base = blk_base + tap_i * TAP_BYTES;
                    ++tap_i;
                    uint32_t oy = oy_cur;
                    uint32_t ox = ox_cur;
                    uint32_t i = 0;
                    while (i < 32) {
                        if (p + i >= total_out) {
                            zero_rows(dst_base + i * ROW_BYTES, 32 - i);
                            break;
                        }
                        if constexpr (STRIDE == 1) {
                            const uint32_t row_rem = W_out - ox;
                            const uint32_t seg = (32 - i) < row_rem ? (32 - i) : row_rem;
                            const int32_t iy = static_cast<int32_t>(oy + CROP) + ky * dI;
                            if (iy < 0 || iy >= static_cast<int32_t>(H)) {
                                zero_rows(dst_base + i * ROW_BYTES, seg);
                            } else {
                                const int32_t ix0 = static_cast<int32_t>(ox + CROP) + kx * dI;
                                const int32_t ix1 = ix0 + static_cast<int32_t>(seg);
                                const int32_t v0 = ix0 < 0 ? 0 : ix0;
                                const int32_t v1 = ix1 > static_cast<int32_t>(W) ? static_cast<int32_t>(W) : ix1;
                                if (v0 > ix0) zero_rows(dst_base + i * ROW_BYTES, static_cast<uint32_t>(v0 - ix0));
                                if (v1 > v0) {
                                    const uint32_t off_in_seg = static_cast<uint32_t>(v0 - ix0);
                                    const uint32_t src_p = static_cast<uint32_t>(iy) * W + static_cast<uint32_t>(v0);
                                    read_contig(src_p, static_cast<uint32_t>(v1 - v0), dst_base + (i + off_in_seg) * ROW_BYTES);
                                }
                                if (ix1 > v1) {
                                    const uint32_t off_in_seg = static_cast<uint32_t>(v1 - ix0);
                                    zero_rows(dst_base + (i + off_in_seg) * ROW_BYTES, static_cast<uint32_t>(ix1 - v1));
                                }
                            }
                            i += seg;
                            ox += seg;
                            if (ox == W_out) { ox = 0; ++oy; }
                        } else {
                            const int32_t iy = static_cast<int32_t>(oy << 1) + ky * dI;
                            const int32_t ix = static_cast<int32_t>(ox << 1) + kx * dI;
                            if (iy < 0 || iy >= static_cast<int32_t>(H) || ix < 0 || ix >= static_cast<int32_t>(W)) {
                                zero_rows(dst_base + i * ROW_BYTES, 1);
                            } else {
                                read_contig(static_cast<uint32_t>(iy) * W + static_cast<uint32_t>(ix), 1, dst_base + i * ROW_BYTES);
                            }
                            ++i;
                            if (++ox == W_out) { ox = 0; ++oy; }
                        }
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in_rm, IN_TILES);

        if constexpr (READ_RES_TILE == 1) {
            cb_reserve_back(cb_res_rm, Nt);
            const uint32_t res_dst_base = get_write_ptr(cb_res_rm);
            uint32_t oy = oy_cur;
            uint32_t ox = ox_cur;
            for (uint32_t i = 0; i < 32; ++i) {
                uint64_t* dst = reinterpret_cast<uint64_t*>(res_dst_base + i * RES_ROW_BYTES);
                if (p + i >= total_out) {
                    const uint32_t n64 = RES_ROW_BYTES >> 3;
                    for (uint32_t j = 0; j < n64; ++j) dst[j] = 0;
                    continue;
                }
                const uint32_t pin = (oy + CROP) * W + (ox + CROP);
                const uint32_t sc = pin / per_h_res;
                const uint32_t sl = pin - sc * per_h_res;
                const uint32_t tr = sl >> 5;
                const uint32_t rt = sl & 31u;
                if (sc != cur_rc || tr != cur_rtr) {
                    const uint32_t xy = get_common_arg_val<uint32_t>(res_xy_off + sc);
                    noc_async_read(get_noc_addr(xy >> 16, xy & 0xFFFFu, res_addr + tr * RES_TROW_B), res_tmp_addr, RES_TROW_B);
                    noc_async_read_barrier();
                    cur_rc = sc;
                    cur_rtr = tr;
                }
                const uint32_t fr = rt >> 4;
                const uint32_t rf = rt & 15u;
                for (uint32_t ct = 0; ct < Nt; ++ct) {
                    const uint32_t tb = res_tmp_addr + ct * 2048u;
                    const uint64_t* f0 = reinterpret_cast<const uint64_t*>(tb + (fr * 2u)      * 512u + rf * 32u);
                    const uint64_t* f1 = reinterpret_cast<const uint64_t*>(tb + (fr * 2u + 1u) * 512u + rf * 32u);
                    dst[0] = f0[0]; dst[1] = f0[1]; dst[2] = f0[2]; dst[3] = f0[3];
                    dst[4] = f1[0]; dst[5] = f1[1]; dst[6] = f1[2]; dst[7] = f1[3];
                    dst += 8;
                }
                if (++ox == W_out) { ox = 0; ++oy; }
            }
            cb_push_back(cb_res_rm, Nt);
        }

        p += 64;
        ox_cur += 64;
        while (ox_cur >= W_out) {
            ox_cur -= W_out;
            ++oy_cur;
        }
    }
}
