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
    const int32_t e = int32_t(a >> 23) - 127;
    const int32_t m = int32_t((a & 0x7fffffu) | 0x800000u) >> (23 - e);
    return (b >> 31) ? -m : m;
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
    uint32_t seq = 0;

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
            uint32_t* v0 = reinterpret_cast<uint32_t*>(wr_v);

            const uint32_t stg0 = stg_l1 + 512 * BRICK;
            const uint32_t stg1 = stg_l1 + 576 * BRICK;
            const uint32_t* p0 = stg_p + (512 << 4);
            const uint32_t* p1 = stg_p + (576 << 4);

            auto issue_64 = [&](uint32_t k0, uint32_t sp) {
                for (uint32_t k = k0; k < k0 + 64; ++k, sp += BRICK) {
                    if (in4[k] >= LIM) {
                        flag[k] = 2;
                        continue;
                    }
                    const uint32_t xb = in3[k];
                    flag[k] = ((xb >> 31) && (xb & 0x7fffffffu)) ? 1 : 0;
                    int32_t xi = f2i(in0[k]), yi = f2i(in1[k]) + IY, zi = f2i(in2[k]) + IZ;
                    xi = xi < 0 ? 0 : (xi > XS - 2 ? XS - 2 : xi);
                    yi = yi < 0 ? 0 : (yi > YS - 2 ? YS - 2 : yi);
                    zi = zi < 0 ? 0 : (zi > ZS - 2 ? ZS - 2 : zi);
                    noc_async_read_one_packet(s_tab.get_noc_addr(uint32_t((zi * YS + yi) * XS + xi)), sp, BRICK);
                }
            };
            auto transpose_64 = [&](uint32_t k0, const uint32_t* buf_p) {
                for (uint32_t i = 0; i < 64; ++i) {
                    const uint32_t k = k0 + i;
                    const uint8_t f = flag[k];
                    uint32_t* p = v0 + k;
                    if (f == 0) {
                        const uint32_t* b = buf_p + (i << 4);
                        uint32_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
                        uint32_t b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];
                        *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                        *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7; p += 1024;
                        b0 = b[8]; b1 = b[9]; b2 = b[10]; b3 = b[11];
                        b4 = b[12]; b5 = b[13]; b6 = b[14]; b7 = b[15];
                        *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                        *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7;
                    } else if (f == 1) {
                        const uint32_t* b = buf_p + (i << 4);
                        const uint32_t sgn = 0x80000000u;
                        uint32_t b0 = b[0], b1 = b[1] ^ sgn, b2 = b[2], b3 = b[3] ^ sgn;
                        uint32_t b4 = b[4], b5 = b[5] ^ sgn, b6 = b[6], b7 = b[7] ^ sgn;
                        *p = b0; p += 1024; *p = b1; p += 1024; *p = b2; p += 1024; *p = b3; p += 1024;
                        *p = b4; p += 1024; *p = b5; p += 1024; *p = b6; p += 1024; *p = b7; p += 1024;
                        b0 = b[8]; b1 = b[9] ^ sgn; b2 = b[10]; b3 = b[11] ^ sgn;
                        b4 = b[12]; b5 = b[13] ^ sgn; b6 = b[14]; b7 = b[15] ^ sgn;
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

            issue_64(512, stg0);
            for (uint32_t b = 0; b < 8; ++b) {
                noc_async_read_barrier();
                asm volatile("" ::: "memory");
                if (b + 1 < 8) issue_64(512 + ((b + 1) << 6), (b & 1) ? stg0 : stg1);
                transpose_64(512 + (b << 6), (b & 1) ? p1 : p0);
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
                        const uint32_t* in_t = in + (t << 10);
                        if constexpr (FOLD == 2) {
                            uint32_t* a = f + t * 2 * SP;
                            for (uint32_t s = 0; s < 2 * SP; ++s) a[s] = 0;
                            uint32_t cur_s = map[0] << 1;
                            uint32_t slo = 0, shi = 0;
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
                                const uint32_t s = map[k] << 1;
                                if (s != cur_s) {
                                    if (slo | shi) {
                                        const uint32_t l = a[cur_s] + slo;
                                        a[cur_s] = l;
                                        a[cur_s + 1] += shi + (l < slo ? 1 : 0);
                                    }
                                    cur_s = s;
                                    slo = al;
                                    shi = ah;
                                } else {
                                    slo += al;
                                    shi += ah + (slo < al ? 1 : 0);
                                }
                            }
                            if (slo | shi) {
                                const uint32_t l = a[cur_s] + slo;
                                a[cur_s] = l;
                                a[cur_s + 1] += shi + (l < slo ? 1 : 0);
                            }
                            a[2 * SP - 1] = bad;
                            asm volatile("" ::: "memory");
                            noc_async_write_page(u * T + t, so, fl1 + t * ROW);
                        } else {
                            uint32_t* a = f + 2 * t;
                            uint32_t lo = 0, hi = 0;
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
                                lo += al;
                                hi += ah + (lo < al ? 1 : 0);
                            }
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
