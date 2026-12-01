// proj_rot writer: also assists reader with pixels 512..1023 of each chunk's corner gather + L1 transpose on NOC 1.
// Output: orientation o, chunk c -> pages 2 (o NC + c) (re) and + 1 (im) of the fp32 [2 O NC, 1024] output.
// T > 0 (the direct squared difference): orientation o -> pages o T .. o T + T - 1 of the fp32 [O T, 1024] output, the
// lane sums of translation t. FOLD: the 1,024 lane sums of a translation are added here instead, exactly, as a
// 64-bit integer in units of 2^-40 (32-bit halves; the lanes are non-negative float32), and orientation o is one
// 256 B page of the uint32 [O, 64] output: words 2 t, 2 t + 1 = low, high half, word 63 != 0 if a lane was negative,
// not finite or 8,192 and more (the sum would not fit). NG groups of T translations: output row (o NG + g) T + t, and
// with FOLD orientation o is one page of 64 NG words, 64 per group.
// FOLD = 2: the lanes are added per shell instead (lane k belongs to shell map[k] < SP - 1, the uint32 [1, 1024] second
// tensor; with a shell per run of lanes these are the shell sums RELION's wavg keeps), and (o, g, t) is one page of the
// uint32 [O NG T, 2 SP] output: words 2 s, 2 s + 1 = shell s, the last word the same flag.
#include "api/dataflow/dataflow_api.h"

namespace {
inline int32_t f2i(uint32_t b) {
    const uint32_t a = b & 0x7fffffffu;
    if (a < 0x3f800000u) return 0;
    const uint32_t e = (a >> 23) - 127u;
    const int32_t m = int32_t(((a & 0x7fffffu) | 0x800000u) >> (23u - e));
    return (b >> 31) ? -m : m;
}
inline int32_t f2u(uint32_t b) {
    if (b < 0x3f800000u) return 0;
    const uint32_t e = (b >> 23) - 127u;
    return int32_t(((b & 0x7fffffu) | 0x800000u) >> (23u - e));
}
}  // namespace

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto m_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto tab_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = tab_args.next_compile_time_args_offset();
    constexpr uint32_t NC = get_compile_time_arg_val(base);
    constexpr uint32_t DIRECT = get_compile_time_arg_val(base + 1);
    constexpr uint32_t FOLD = get_compile_time_arg_val(base + 2);
    constexpr uint32_t SP = get_compile_time_arg_val(base + 3);
    constexpr uint32_t LIM = get_compile_time_arg_val(base + 4);
    constexpr int32_t XS = get_compile_time_arg_val(base + 5);
    constexpr int32_t YS = get_compile_time_arg_val(base + 6);
    constexpr int32_t ZS = get_compile_time_arg_val(base + 7);
    constexpr int32_t IY = get_compile_time_arg_val(base + 8);
    constexpr int32_t IZ = get_compile_time_arg_val(base + 9);
    constexpr uint32_t cb_stage = 3, cb_rot = 9, cb_flag = 12, cb_out = 16, cb_fold = 18, cb_map = 19;
    constexpr uint32_t PAGE = 4096, BRICK = 64, ROW = 8 * SP;

    const auto s_tab = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(2), BRICK);
    const uint32_t stg_l1 = get_write_ptr(cb_stage);
    const uint32_t* stg_p = reinterpret_cast<const uint32_t*>(stg_l1);
    const uint32_t rot_l1 = get_write_ptr(cb_rot);
    volatile tt_l1_ptr uint32_t* mbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot_l1 + 32);
    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    uint8_t* flag = reinterpret_cast<uint8_t*>(get_write_ptr(cb_flag));
    const uint32_t* flag4 = reinterpret_cast<const uint32_t*>(flag);
    uint32_t seq = 0;
    uint64_t bank_base[8];
    for (uint32_t b = 0; b < 8; ++b) bank_base[b] = s_tab.get_noc_addr(b);
    const bool fast_bank =
        (s_tab.get_noc_addr(8) == bank_base[0] + BRICK) && (s_tab.get_noc_addr(15) == bank_base[7] + BRICK);

    const uint32_t* map = nullptr;
    if (FOLD == 2) {
        const uint32_t ml1 = get_write_ptr(cb_map);
        noc_async_read_page(0, TensorAccessor(m_args, get_common_arg_val<uint32_t>(1), PAGE), ml1);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        map = reinterpret_cast<const uint32_t*>(ml1);
    }
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t no = get_arg_val<uint32_t>(1);
    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NG = DIRECT ? get_arg_val<uint32_t>(4) : 1;
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), FOLD == 2 ? ROW : FOLD ? 256 * NG : PAGE);

    for (uint32_t o = o0; o < o0 + no; ++o) {
        for (uint32_t ch = 0; ch < NC; ++ch) {
            ++seq;
            while (*sem_go != seq) {}
            asm volatile("" ::: "memory");
            const uint32_t rd_i = mbox[0];
            const uint32_t wr_v = mbox[1];
            const uint32_t* in0 = reinterpret_cast<const uint32_t*>(rd_i);
            const uint32_t* in1 = in0 + 1024;
            const uint32_t* in2 = in0 + 2048;
            const uint32_t* in3 = in0 + 3072;
            const uint32_t* in4 = in0 + 4096;
            uint32_t sp = stg_l1 + 512 * BRICK;
            for (uint32_t k = 512; k < 1024; ++k, sp += BRICK) {
                if (in4[k] >= LIM) {
                    flag[k] = 2;
                    continue;
                }
                flag[k] = (in3[k] > 0x80000000u) ? 1 : 0;
                int32_t xi = f2u(in0[k]), yi = f2i(in1[k]) + IY, zi = f2i(in2[k]) + IZ;
                if (xi > XS - 2) xi = XS - 2;
                if (yi < 0) yi = 0; else if (yi > YS - 2) yi = YS - 2;
                if (zi < 0) zi = 0; else if (zi > ZS - 2) zi = ZS - 2;
                const uint32_t page = uint32_t((zi * YS + yi) * XS + xi);
                const uint64_t addr = fast_bank ? (bank_base[page & 7u] + ((uint64_t)(page >> 3) << 6)) : s_tab.get_noc_addr(page);
                noc_async_read(addr, sp, BRICK);
            }
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
            uint32_t* v0 = reinterpret_cast<uint32_t*>(wr_v);
            constexpr uint32_t sgn = 0x80000000u;
            for (uint32_t k = 512; k < 1024; k += 8) {
                const uint32_t f4a = flag4[k >> 2], f4b = flag4[(k >> 2) + 1];
                if (f4a == 0u && f4b == 0u) {
                    const uint32_t* b0 = stg_p + (k << 4);
                    uint32_t* p = v0 + k;
                    for (uint32_t jj = 0; jj < 16; ++jj) {
                        const uint32_t j = (jj + 8u) & 15u;
                        uint32_t* pj = p + (j << 10);
                        pj[0] = b0[j]; pj[1] = b0[j + 16]; pj[2] = b0[j + 32]; pj[3] = b0[j + 48];
                        pj[4] = b0[j + 64]; pj[5] = b0[j + 80]; pj[6] = b0[j + 96]; pj[7] = b0[j + 112];
                    }
                } else if (f4a == 0x01010101u && f4b == 0x01010101u) {
                    const uint32_t* b0 = stg_p + (k << 4);
                    uint32_t* p = v0 + k;
                    for (uint32_t jj = 0; jj < 16; jj += 2) {
                        const uint32_t j = (jj + 8u) & 15u;
                        uint32_t* pj = p + (j << 10);
                        pj[0] = b0[j]; pj[1] = b0[j + 16]; pj[2] = b0[j + 32]; pj[3] = b0[j + 48];
                        pj[4] = b0[j + 64]; pj[5] = b0[j + 80]; pj[6] = b0[j + 96]; pj[7] = b0[j + 112];
                        pj[1024] = b0[j + 1] ^ sgn; pj[1025] = b0[j + 17] ^ sgn; pj[1026] = b0[j + 33] ^ sgn; pj[1027] = b0[j + 49] ^ sgn;
                        pj[1028] = b0[j + 65] ^ sgn; pj[1029] = b0[j + 81] ^ sgn; pj[1030] = b0[j + 97] ^ sgn; pj[1031] = b0[j + 113] ^ sgn;
                    }
                } else if (f4a == 0x02020202u && f4b == 0x02020202u) {
                    uint32_t* p = v0 + k;
                    for (uint32_t j = 0; j < 16; ++j, p += 1024) {
                        p[0] = 0; p[1] = 0; p[2] = 0; p[3] = 0;
                        p[4] = 0; p[5] = 0; p[6] = 0; p[7] = 0;
                    }
                } else {
                    for (uint32_t q = 0; q < 8; ++q) {
                        const uint8_t f = flag[k + q];
                        uint32_t* pq = v0 + k + q;
                        if (f == 0) {
                            const uint32_t* b = stg_p + ((k + q) << 4);
                            for (uint32_t j = 0; j < 16; ++j, pq += 1024) *pq = b[j];
                        } else if (f == 1) {
                            const uint32_t* b = stg_p + ((k + q) << 4);
                            for (uint32_t j = 0; j < 16; j += 2, pq += 2048) {
                                *pq = b[j]; pq[1024] = b[j + 1] ^ sgn;
                            }
                        } else {
                            for (uint32_t j = 0; j < 16; ++j, pq += 1024) *pq = 0;
                        }
                    }
                }
            }
            asm volatile("" ::: "memory");
            *sem_done = seq;

            if (!T) {
                const uint32_t u = o * NC + ch;
                cb_wait_front(cb_out, 2);
                const uint32_t rd = get_read_ptr(cb_out);
                noc_async_write_page(2 * u, so, rd);
                noc_async_write_page(2 * u + 1, so, rd + PAGE);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 2);
            }
        }
        if (T) {
            for (uint32_t g = 0; g < NG; ++g) {
                const uint32_t u = o * NG + g;
                cb_wait_front(cb_out, T);
                const uint32_t rd = get_read_ptr(cb_out);
                if (FOLD) {
                    asm volatile("" ::: "memory");
                    const uint32_t* in = reinterpret_cast<const uint32_t*>(rd);
                    const uint32_t fl1 = get_write_ptr(cb_fold) + (FOLD == 2 ? 0 : 256 * g);
                    uint32_t* f = reinterpret_cast<uint32_t*>(fl1);
                    uint32_t bad = 0;
                    for (uint32_t t = 0; t < T; ++t) {
                        uint32_t* a = FOLD == 2 ? f + t * 2 * SP : f + 2 * t;
                        for (uint32_t s = 0; FOLD == 2 && s < 2 * SP; ++s) a[s] = 0;
                        uint32_t lo = 0, hi = 0;
                        const uint32_t* in_t = in + (t << 10);
                        for (uint32_t k = 0; k < 1024; ++k) {
                            const uint32_t b = in_t[k];
                            if ((b << 1) == 0) continue;
                            const uint32_t e = b >> 23;
                            if (e > 139) {
                                bad = 1;
                                continue;
                            }
                            const uint32_t m = (b & 0x7fffffu) | 0x800000u;
                            uint32_t al, ah = 0;
                            if (e >= 110) {
                                const uint32_t sh = e - 110;
                                al = m << sh;
                                ah = sh > 8 ? m >> (32 - sh) : 0;
                            } else if (e > 86) {
                                al = m >> (110 - e);
                            } else {
                                continue;
                            }
                            if (FOLD == 2) {
                                const uint32_t s = map[k] << 1;
                                const uint32_t l = a[s] + al;
                                a[s] = l;
                                a[s + 1] = a[s + 1] + ah + (l < al ? 1 : 0);
                            } else {
                                lo += al;
                                hi += ah + (lo < al ? 1 : 0);
                            }
                        }
                        if (FOLD == 2) {
                            a[2 * SP - 1] = bad;
                            asm volatile("" ::: "memory");
                            noc_async_write_page(u * T + t, so, fl1 + t * ROW);
                        } else {
                            a[0] = lo;
                            a[1] = hi;
                        }
                    }
                    if (FOLD != 2) {
                        f[63] = bad;
                        asm volatile("" ::: "memory");
                        if (g + 1 == NG) noc_async_write_page(o, so, get_write_ptr(cb_fold));
                    }
                } else {
                    for (uint32_t t = 0; t < T; ++t) noc_async_write_page(u * T + t, so, rd + t * PAGE);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, T);
            }
        }
    }
    noc_async_write_barrier();
}
