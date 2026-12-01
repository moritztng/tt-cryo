// proj_rot reader. Per orientation group (nb <= OB consecutive orientations of one particle): read their 6 PF-scaled
// rotation coefficients and fill 6*nb broadcast tiles in cb_c.
// Per 1024-pixel chunk: read the chunk's pixel x, y tiles (cb_xy) and (when DIRECT) the particle's NG*NA image pages
// (cb_a) ONCE for all nb orientations in the group. Then per orientation b in 0..nb-1: wait for compute's floor(x,y,z) /
// raw xp / r2 tiles; build each pixel's base-voxel index on the RISC-V from the float bits; gather the 64 B corner
// brick per pixel; scatter it into 16 corner tiles, zeroing pixels outside the radius and negating the imaginary
// corners of Friedel-flipped pixels (xp < 0): exact, since lerp(-a, -b, f) == -lerp(a, b, f) in IEEE.
#include "api/dataflow/dataflow_api.h"

namespace {
inline int32_t f2i(uint32_t b) {  // b = bits of an integer-valued float with |v| < 2^23
    const uint32_t a = b & 0x7fffffffu;
    if (a < 0x3f800000u) return 0;
    const uint32_t e = (a >> 23) - 127u;
    const int32_t m = int32_t(((a & 0x7fffffu) | 0x800000u) >> (23u - e));
    return (b >> 31) ? -m : m;
}
}  // namespace

void kernel_main() {
    constexpr auto tab_args = TensorAccessorArgs<0>();
    constexpr auto pix_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr auto rot_args = TensorAccessorArgs<pix_args.next_compile_time_args_offset()>();
    constexpr auto img_args = TensorAccessorArgs<rot_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = img_args.next_compile_time_args_offset();
    constexpr uint32_t NC = get_compile_time_arg_val(base);
    constexpr uint32_t LIM = get_compile_time_arg_val(base + 1);   // bits of float(maxR2 + 1)
    constexpr int32_t XS = get_compile_time_arg_val(base + 2);
    constexpr int32_t YS = get_compile_time_arg_val(base + 3);
    constexpr int32_t ZS = get_compile_time_arg_val(base + 4);
    constexpr int32_t IY = get_compile_time_arg_val(base + 5);     // -initY
    constexpr int32_t IZ = get_compile_time_arg_val(base + 6);
    constexpr uint32_t DIRECT = get_compile_time_arg_val(base + 7);
    constexpr uint32_t OB = get_compile_time_arg_val(base + 8);    // max same-particle orientations grouped per chunk
    constexpr uint32_t CA_PRE = get_compile_time_arg_val(base + 9); // 1 when cb_a is double-buffered in OB>1
    constexpr uint32_t cb_v = 0, cb_c = 6, cb_xy = 7, cb_i = 8, cb_stage = 3, cb_rot = 9, cb_flag = 12, cb_a = 13;
    constexpr uint32_t PAGE = 4096, BRICK = 64;

    const auto s_tab = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(0), BRICK);
    const auto s_pix = TensorAccessor(pix_args, get_common_arg_val<uint32_t>(1), PAGE);
    const auto s_rot = TensorAccessor(rot_args, get_common_arg_val<uint32_t>(2), 32);
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NA = DIRECT ? 2 * T + 1 : 0;                           // T translations, a runtime argument
    const uint32_t S = get_arg_val<uint32_t>(3);                           // image pages per chunk in the tensor, >= NA
    const uint32_t NG = NA ? get_arg_val<uint32_t>(4) : 0;
    const uint32_t GS = get_arg_val<uint32_t>(5);                          // pages from one group to the next in a chunk
    const uint32_t TL = NA ? get_arg_val<uint32_t>(6) : 0;                 // translations per group in the tensor, or 0
    const uint32_t n_runs = get_arg_val<uint32_t>(7);

    const uint32_t stg_l1 = get_write_ptr(cb_stage);
    const uint32_t* stg_p = reinterpret_cast<const uint32_t*>(stg_l1);
    const uint32_t rot_l1 = get_write_ptr(cb_rot);
    const uint32_t* rot_p = reinterpret_cast<const uint32_t*>(rot_l1);
    volatile tt_l1_ptr uint32_t* mbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot_l1 + 32);
    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    uint32_t seq = 0;
    uint8_t* flag = reinterpret_cast<uint8_t*>(get_write_ptr(cb_flag));
    uint32_t* last_page = reinterpret_cast<uint32_t*>(get_write_ptr(cb_flag) + 1024);
    uint64_t bank_base[8];
    for (uint32_t b = 0; b < 8; ++b) bank_base[b] = s_tab.get_noc_addr(b);
    const bool fast_bank =
        (s_tab.get_noc_addr(8) == bank_base[0] + BRICK) && (s_tab.get_noc_addr(15) == bank_base[7] + BRICK);

    const auto images_dual_at = [&](uint32_t g, uint32_t a0, uint32_t ap, uint32_t tg) {
        const auto s_img = TensorAccessor(img_args, get_common_arg_val<uint32_t>(3 + g), PAGE);
        mbox[0] = ap;
        mbox[1] = a0;
        mbox[2] = tg;
        asm volatile("" ::: "memory");
        *sem_go = ++seq;
        if (TL) {
            const uint32_t half = tg >> 1;
            if (g == 0) noc_async_read_page(a0 + 2 * NG * TL, s_img, ap);
            for (uint32_t t = 0; t < half; ++t) {
                noc_async_read_page(a0 + g * TL + t, s_img, ap + (2 * t + 1) * PAGE);
                noc_async_read_page(a0 + (NG + g) * TL + t, s_img, ap + (2 * t + 2) * PAGE);
            }
        } else {
            const uint32_t na_g = 2 * tg + 1;
            const uint32_t j0 = g ? 1 : 0;
            const uint32_t mid = j0 + ((na_g - j0) >> 1);
            for (uint32_t j = j0; j < mid; ++j) noc_async_read_page(a0 + j, s_img, ap + j * PAGE);
        }
        noc_async_read_barrier();
        while (*sem_done != seq) {}
        asm volatile("" ::: "memory");
    };

    const auto images_dual = [&](uint32_t g, uint32_t a0, uint32_t tg) {
        cb_reserve_back(cb_a, NA);
        images_dual_at(g, a0, get_write_ptr(cb_a), tg);
        cb_push_back(cb_a, NA);
    };

    uint32_t o_cur = o0;
    for (uint32_t r = 0; r < n_runs; ++r) {
        const uint32_t rlen = get_arg_val<uint32_t>(8 + r);
        const uint32_t r_ni = DIRECT ? get_arg_val<uint32_t>(16 + r) : 0;
        uint32_t ng_r = (DIRECT && T) ? ((r_ni + T - 1) / T) : 0;
        if (ng_r > NG) ng_r = NG;
        for (uint32_t off = 0; off < rlen; off += OB) {
            const uint32_t nb = (rlen - off < OB) ? (rlen - off) : OB;
            cb_reserve_back(cb_c, 6 * OB);
            uint32_t* c_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_c));
            uint32_t part = 0;
            for (uint32_t b = 0; b < nb; ++b) {
                noc_async_read_page(o_cur + b, s_rot, rot_l1);
                noc_async_read_barrier();
                asm volatile("" ::: "memory");
                if (b == 0 && NA) part = uint32_t(f2i(rot_p[6]));
                uint32_t* c = c_base + ((6 * b) << 10);
                for (uint32_t j = 0; j < 6; ++j) {
                    const uint32_t v = rot_p[j];
                    uint32_t* cj = c + (j << 10);
                    for (uint32_t k = 0; k < 1024; k += 8) {
                        cj[k] = v; cj[k + 1] = v; cj[k + 2] = v; cj[k + 3] = v;
                        cj[k + 4] = v; cj[k + 5] = v; cj[k + 6] = v; cj[k + 7] = v;
                    }
                }
            }
            asm volatile("" ::: "memory");
            cb_push_back(cb_c, 6 * OB);

            cb_reserve_back(cb_xy, 2);
            const uint32_t xy0 = get_write_ptr(cb_xy);
            noc_async_read_page(0, s_pix, xy0);
            noc_async_read_page(1, s_pix, xy0 + PAGE);
            noc_async_read_barrier();
            cb_push_back(cb_xy, 2);

            for (uint32_t ch = 0; ch < NC; ++ch) {
                if (ch + 1 < NC) {
                    cb_reserve_back(cb_xy, 2);
                    const uint32_t xy = get_write_ptr(cb_xy);
                    noc_async_read_page(2 * (ch + 1), s_pix, xy);
                    noc_async_read_page(2 * (ch + 1) + 1, s_pix, xy + PAGE);
                    noc_async_read_barrier();
                    cb_push_back(cb_xy, 2);
                }
                if (OB > 1 && DIRECT && CA_PRE) {
                    cb_reserve_back(cb_a, NG * NA);
                    const uint32_t ap0 = get_write_ptr(cb_a);
                    for (uint32_t g = 0; g < ng_r; ++g) {
                        const uint32_t rem = r_ni - g * T;
                        const uint32_t tg = rem < T ? rem : T;
                        images_dual_at(g, (part * NC + ch) * S + g * GS, ap0 + g * NA * PAGE, tg);
                    }
                    cb_push_back(cb_a, NG * NA);
                }

                for (uint32_t b = 0; b < nb; ++b) {
                    cb_wait_front(cb_i, 5);
                    cb_reserve_back(cb_v, 16);
                    const uint32_t rd_i = get_read_ptr(cb_i);
                    const uint32_t wr_v = get_write_ptr(cb_v);
                    mbox[0] = rd_i;
                    mbox[1] = wr_v;
                    asm volatile("" ::: "memory");
                    *sem_go = ++seq;

                    const int32_t* in0 = reinterpret_cast<const int32_t*>(rd_i);
                    const int32_t* in1 = in0 + 1024;
                    const int32_t* in2 = in0 + 2048;
                    const uint32_t* in3 = reinterpret_cast<const uint32_t*>(rd_i) + 3072;
                    const uint32_t* in4 = in3 + 1024;
                    uint32_t* v0 = reinterpret_cast<uint32_t*>(wr_v);

                    const auto issue_chunk = [&](uint32_t q) {
                        noc_async_read_set_trid((q & 3u) + 1);
                        const uint32_t k0 = q << 6, k1 = k0 + 64;
                        uint32_t sp = stg_l1 + (k0 << 6);
                        if (fast_bank) {
                            for (uint32_t k = k0; k < k1; ++k, sp += BRICK) {
                                if (in4[k] >= LIM) {
                                    flag[k] = 2;
                                    if constexpr (OB > 1) { if (b == 0) last_page[k] = 0xffffffffu; }
                                    continue;
                                }
                                flag[k] = (in3[k] > 0x80000000u) ? 1 : 0;
                                int32_t xi = in0[k], yi = in1[k] + IY, zi = in2[k] + IZ;
                                if (xi > XS - 2) xi = XS - 2;
                                if (yi < 0) yi = 0; else if (yi > YS - 2) yi = YS - 2;
                                if (zi < 0) zi = 0; else if (zi > ZS - 2) zi = ZS - 2;
                                const uint32_t page = uint32_t((zi * YS + yi) * XS + xi);
                                if constexpr (OB > 1) {
                                    if (b > 0 && page == last_page[k]) continue;
                                    last_page[k] = page;
                                }
                                const uint64_t addr = bank_base[page & 7u] + ((uint64_t)(page >> 3) << 6);
                                noc_async_read_one_packet(addr, sp, BRICK);
                            }
                        } else {
                            for (uint32_t k = k0; k < k1; ++k, sp += BRICK) {
                                if (in4[k] >= LIM) {
                                    flag[k] = 2;
                                    if constexpr (OB > 1) { if (b == 0) last_page[k] = 0xffffffffu; }
                                    continue;
                                }
                                flag[k] = (in3[k] > 0x80000000u) ? 1 : 0;
                                int32_t xi = in0[k], yi = in1[k] + IY, zi = in2[k] + IZ;
                                if (xi > XS - 2) xi = XS - 2;
                                if (yi < 0) yi = 0; else if (yi > YS - 2) yi = YS - 2;
                                if (zi < 0) zi = 0; else if (zi > ZS - 2) zi = ZS - 2;
                                const uint32_t page = uint32_t((zi * YS + yi) * XS + xi);
                                if constexpr (OB > 1) {
                                    if (b > 0 && page == last_page[k]) continue;
                                    last_page[k] = page;
                                }
                                noc_async_read_one_packet(s_tab.get_noc_addr(page), sp, BRICK);
                            }
                        }
                    };
                    const auto finish_chunk = [&](uint32_t q) {
                        noc_async_read_barrier_with_trid((q & 3u) + 1);
                        asm volatile("" ::: "memory");
                        const uint32_t k0 = q << 6, k1 = k0 + 64;
                        for (uint32_t k = k0; k < k1; ++k) {
                            const uint8_t f = flag[k];
                            uint32_t* p = v0 + k;
                            if (f == 0) {
                                const uint32_t* bk = stg_p + (k << 4);
                                uint32_t b0 = bk[0], b1 = bk[1], b2 = bk[2], b3 = bk[3];
                                uint32_t b4 = bk[4], b5 = bk[5], b6 = bk[6], b7 = bk[7];
                                *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                                *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7; p += 1024;
                                b0 = bk[8]; b1 = bk[9]; b2 = bk[10]; b3 = bk[11];
                                b4 = bk[12]; b5 = bk[13]; b6 = bk[14]; b7 = bk[15];
                                *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                                *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7;
                            } else if (f == 1) {
                                const uint32_t* bk = stg_p + (k << 4);
                                const uint32_t sgn = 0x80000000u;
                                uint32_t b0 = bk[0], b1 = bk[1] ^ sgn, b2 = bk[2], b3 = bk[3] ^ sgn;
                                uint32_t b4 = bk[4], b5 = bk[5] ^ sgn, b6 = bk[6], b7 = bk[7] ^ sgn;
                                *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                                *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7; p += 1024;
                                b0 = bk[8]; b1 = bk[9] ^ sgn; b2 = bk[10]; b3 = bk[11] ^ sgn;
                                b4 = bk[12]; b5 = bk[13] ^ sgn; b6 = bk[14]; b7 = bk[15] ^ sgn;
                                *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                                *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7;
                            } else {
                                *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024;
                                *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024;
                                *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024;
                                *p = 0; p += 1024; *p = 0; p += 1024; *p = 0; p += 1024; *p = 0;
                            }
                        }
                    };

                    issue_chunk(0);
                    issue_chunk(1);
                    for (uint32_t q = 2; q < 8; ++q) {
                        finish_chunk(q - 2);
                        issue_chunk(q);
                    }
                    noc_async_read_set_trid(0);
                    finish_chunk(6);
                    finish_chunk(7);
                    while (*sem_done != seq) {}
                    asm volatile("" ::: "memory");
                    cb_pop_front(cb_i, 5);
                    cb_push_back(cb_v, 16);
                    if (OB == 1 && DIRECT) {
                        for (uint32_t g = 0; g < ng_r; ++g) {
                            const uint32_t rem = r_ni - g * T;
                            const uint32_t tg = rem < T ? rem : T;
                            images_dual(g, (part * NC + ch) * S + g * GS, tg);
                        }
                    } else if (OB > 1 && !CA_PRE && b == 0 && DIRECT) {
                        cb_reserve_back(cb_a, NG * NA);
                        const uint32_t ap0 = get_write_ptr(cb_a);
                        for (uint32_t g = 0; g < ng_r; ++g) {
                            const uint32_t rem = r_ni - g * T;
                            const uint32_t tg = rem < T ? rem : T;
                            images_dual_at(g, (part * NC + ch) * S + g * GS, ap0 + g * NA * PAGE, tg);
                        }
                        cb_push_back(cb_a, NG * NA);
                    }
                }
            }
            o_cur += nb;
        }
    }
}
