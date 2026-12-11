// proj_rot_blk16 writer: 64-slot direct-mapped 5x5x5 block-scaled uint16 L1 cache (32 KB) for pixels 512..1023,
// plus emit_direct for FOLD = 0, 1, 2, 3, 4.
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t clz32(uint32_t x) {
    uint32_t n = 0;
    if ((x & 0xffff0000u) == 0u) { n += 16; x <<= 16; }
    if ((x & 0xff000000u) == 0u) { n += 8;  x <<= 8; }
    if ((x & 0xf0000000u) == 0u) { n += 4;  x <<= 4; }
    if ((x & 0xc0000000u) == 0u) { n += 2;  x <<= 2; }
    if ((x & 0x80000000u) == 0u) { n += 1; }
    return n;
}
inline uint32_t u64_to_f32_m40(uint32_t lo, uint32_t hi) {
    if ((lo | hi) == 0u) return 0u;
    uint32_t msb, mant;
    if (hi != 0u) {
        msb = 63u - clz32(hi);
        const uint32_t sh = msb - 23u;
        if (sh > 32u) {
            const uint32_t s = sh - 32u;
            mant = hi >> s;
            const uint32_t rem = hi & ((1u << s) - 1u);
            const uint32_t half = 1u << (s - 1u);
            if (rem > half || (rem == half && (lo != 0u || (mant & 1u)))) mant++;
        } else if (sh == 32u) {
            mant = hi;
            if (lo > 0x80000000u || (lo == 0x80000000u && (mant & 1u))) mant++;
        } else {
            mant = (hi << (32u - sh)) | (lo >> sh);
            const uint32_t rem = lo & ((1u << sh) - 1u);
            const uint32_t half = 1u << (sh - 1u);
            if (rem > half || (rem == half && (mant & 1u))) mant++;
        }
    } else {
        msb = 31u - clz32(lo);
        if (msb > 23u) {
            const uint32_t sh = msb - 23u;
            mant = lo >> sh;
            const uint32_t rem = lo & ((1u << sh) - 1u);
            const uint32_t half = 1u << (sh - 1u);
            if (rem > half || (rem == half && (mant & 1u))) mant++;
        } else {
            mant = lo << (23u - msb);
        }
    }
    if (mant >= 0x01000000u) {
        mant >>= 1;
        msb++;
    }
    return ((msb + 87u) << 23) | (mant & 0x7fffffu);
}
}  // namespace

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto m_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto tab_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto img_args = TensorAccessorArgs<tab_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = img_args.next_compile_time_args_offset();
    constexpr uint32_t DIRECT = get_compile_time_arg_val(base);
    constexpr uint32_t FOLD = get_compile_time_arg_val(base + 1);
    constexpr uint32_t OB = get_compile_time_arg_val(base + 2);
    constexpr uint32_t CA_PRE = get_compile_time_arg_val(base + 3);
    constexpr uint32_t cb_stage = 3, cb_rot = 9, cb_out = 16, cb_fold = 18, cb_map = 19, cb_fin = 20, cb_fout = 21;
    constexpr uint32_t PAGE = 4096, BLK_BYTES = 512;

    const auto s_tab = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(2), BLK_BYTES);
    const uint32_t NC = get_common_arg_val<uint32_t>(3);
    const uint32_t SP = get_common_arg_val<uint32_t>(4);
    const uint32_t BX = get_common_arg_val<uint32_t>(5);
    const uint32_t BY = get_common_arg_val<uint32_t>(6);
    const uint32_t ROW = (FOLD == 3) ? (4 * SP) : (8 * SP);

    const uint32_t stg_base = get_write_ptr(cb_stage) + 131072u;  // writer owns [32KB..64KB)
    const uint32_t* stg_p = reinterpret_cast<const uint32_t*>(stg_base);
    const uint32_t rot_l1 = get_write_ptr(cb_rot);
    volatile tt_l1_ptr uint32_t* mbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot_l1 + 32);
    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    uint32_t seq = 0;

    uint64_t bank_base[8];
    for (uint32_t b = 0; b < 8; ++b) bank_base[b] = s_tab.get_noc_addr(b);
    const bool fast_bank =
        (s_tab.get_noc_addr(8) == bank_base[0] + BLK_BYTES) && (s_tab.get_noc_addr(15) == bank_base[7] + BLK_BYTES);

    uint32_t tag[256];
    for (uint32_t i = 0; i < 256; ++i) tag[i] = 0xffffffffu;
    uint16_t pend_k[128];
    uint16_t pend_loc[128];

    const uint32_t* map = nullptr;
    if constexpr (FOLD == 2 || FOLD == 3) {
        const uint32_t ml1 = get_write_ptr(cb_map);
        noc_async_read_page(0, TensorAccessor(m_args, get_common_arg_val<uint32_t>(1), PAGE), ml1);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        map = reinterpret_cast<const uint32_t*>(ml1);
    }
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NG = DIRECT ? get_arg_val<uint32_t>(4) : 1;
    const uint32_t TL = DIRECT ? get_arg_val<uint32_t>(6) : 0;
    const uint32_t n_runs = get_arg_val<uint32_t>(7);
    const auto so = TensorAccessor(
        o_args, get_common_arg_val<uint32_t>(0),
        (FOLD == 4) ? 64 * NG : (FOLD == 2 || FOLD == 3) ? ROW : FOLD ? 256 * NG : PAGE);

    const auto emit_direct = [&](uint32_t o, uint32_t r_ni, uint32_t ng_r) {
        if constexpr (FOLD == 2 || FOLD == 3) {
            const uint32_t fl1 = get_write_ptr(cb_fold);
            uint32_t* f = reinterpret_cast<uint32_t*>(fl1);
            for (uint32_t g = 0; g < ng_r; ++g) {
                const uint32_t rem = r_ni - g * T;
                const uint32_t tg = rem < T ? rem : T;
                const uint32_t u = o * NG + g;
                for (uint32_t t = 0; t < tg; ++t) {
                    cb_wait_front(cb_out, 1);
                    const uint32_t rd = get_read_ptr(cb_out);
                    asm volatile("" ::: "memory");
                    const uint32_t* in_t = reinterpret_cast<const uint32_t*>(rd);
                    uint32_t bad = 0;
                    uint32_t* a = (FOLD == 3) ? (f + T * SP) : (f + t * 2 * SP);
                    const uint32_t acc_words = (FOLD == 3) ? (2 * (SP - 3)) : (2 * SP);
                    for (uint32_t s = 0; s < acc_words; ++s) a[s] = 0;
                    uint32_t cur_s = map[0] << 1;
                    uint32_t slo = 0, shi = 0;
                    for (uint32_t k = 0; k < 1024; ++k) {
                        const uint32_t s = map[k] << 1;
                        if (s != cur_s) {
                            if (slo | shi) {
                                const uint32_t l = a[cur_s] + slo;
                                a[cur_s] = l;
                                a[cur_s + 1] = a[cur_s + 1] + shi + (l < slo ? 1u : 0u);
                                slo = 0;
                                shi = 0;
                            }
                            cur_s = s;
                        }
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
                        slo += al;
                        shi += ah + (slo < al ? 1u : 0u);
                    }
                    if (slo | shi) {
                        const uint32_t l = a[cur_s] + slo;
                        a[cur_s] = l;
                        a[cur_s + 1] = a[cur_s + 1] + shi + (l < slo ? 1u : 0u);
                    }
                    if constexpr (FOLD == 3) {
                        uint32_t* out_row = f + t * SP;
                        uint32_t tot_lo = 0, tot_hi = 0;
                        for (uint32_t s = 0; s < SP - 3; ++s) {
                            const uint32_t lo = a[2 * s];
                            const uint32_t hi = a[2 * s + 1];
                            tot_lo += lo;
                            tot_hi += hi + (tot_lo < lo ? 1u : 0u);
                            out_row[s] = u64_to_f32_m40(lo, hi);
                        }
                        out_row[SP - 3] = tot_lo;
                        out_row[SP - 2] = tot_hi;
                        out_row[SP - 1] = bad;
                    } else {
                        a[2 * SP - 1] = bad;
                    }
                    asm volatile("" ::: "memory");
                    noc_async_write_page(u * T + t, so, fl1 + t * ROW);
                    cb_pop_front(cb_out, 1);
                }
                noc_async_writes_flushed();
            }
        } else if constexpr (FOLD == 4) {
            const uint32_t fl0 = get_write_ptr(cb_fold);
            uint32_t* f = reinterpret_cast<uint32_t*>(fl0);
            const uint32_t tot_n = (r_ni < NG * T) ? r_ni : (NG * T);
            for (uint32_t idx = 0; idx < tot_n; idx += 8) {
                const uint32_t k = (tot_n - idx < 8) ? (tot_n - idx) : 8;
                cb_reserve_back(cb_fin, 8);
                const uint32_t fin_l1 = get_write_ptr(cb_fin);
                for (uint32_t i = 0; i < k; ++i) {
                    cb_wait_front(cb_out, 1);
                    const uint32_t src_tile = get_read_ptr(cb_out);
                    for (uint32_t s = 0; s < 8; ++s) {
                        noc_async_read(get_noc_addr(src_tile + s * 512), fin_l1 + s * PAGE + i * 512, 512);
                    }
                    noc_async_read_barrier();
                    cb_pop_front(cb_out, 1);
                }
                cb_push_back(cb_fin, 8);

                cb_wait_front(cb_fout, 1);
                const uint32_t fout_l1 = get_read_ptr(cb_fout);
                cb_reserve_back(cb_fin, 8);
                const uint32_t fin2_l1 = get_write_ptr(cb_fin);
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t dst_tile = fin2_l1 + c * PAGE;
                    for (uint32_t i = 0; i < k; ++i) {
                        noc_async_read(get_noc_addr(fout_l1 + i * 512 + c * 128), dst_tile + i * 128, 128);
                    }
                }
                noc_async_read_barrier();
                cb_pop_front(cb_fout, 1);
                cb_push_back(cb_fin, 8);

                cb_wait_front(cb_fout, 1);
                const uint32_t* red = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_fout));
                asm volatile("" ::: "memory");
                for (uint32_t i = 0; i < k; ++i) {
                    const uint32_t* row = red + i * 32;
                    uint32_t lo = 0, hi = 0, ovf = 0;
                    for (uint32_t j = 0; j < 32; ++j) {
                        const uint32_t b = row[j];
                        if ((b << 1) == 0u) continue;
                        const uint32_t e = b >> 23;
                        if (e > 139u || (b >> 31)) {
                            ovf = 1u;
                            break;
                        }
                        const uint32_t m = (b & 0x7fffffu) | 0x800000u;
                        uint32_t al, ah = 0;
                        if (e >= 110u) {
                            const uint32_t sh = e - 110u;
                            al = m << sh;
                            ah = sh > 8u ? (m >> (32u - sh)) : 0u;
                        } else if (e > 86u) {
                            al = m >> (110u - e);
                        } else {
                            continue;
                        }
                        lo += al;
                        hi += ah + (lo < al ? 1u : 0u);
                    }
                    if (!ovf) {
                        f[idx + i] = u64_to_f32_m40(lo, hi);
                    } else {
                        const float* frow = reinterpret_cast<const float*>(row);
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (uint32_t j = 0; j < 32; j += 4) {
                            s0 += frow[j]; s1 += frow[j + 1]; s2 += frow[j + 2]; s3 += frow[j + 3];
                        }
                        float tot = (s0 + s1) + (s2 + s3);
                        union { float fv; uint32_t uv; } u;
                        u.fv = tot;
                        f[idx + i] = u.uv;
                    }
                }
                cb_pop_front(cb_fout, 1);
            }
            asm volatile("" ::: "memory");
            noc_async_write_page(o, so, fl0);
            noc_async_writes_flushed();
        } else if constexpr (FOLD == 1) {
            const uint32_t fl0 = get_write_ptr(cb_fold);
            for (uint32_t g = 0; g < ng_r; ++g) {
                const uint32_t rem = r_ni - g * T;
                const uint32_t tg = rem < T ? rem : T;
                uint32_t* f = reinterpret_cast<uint32_t*>(fl0 + 256 * g);
                uint32_t bad = 0;
                for (uint32_t t = 0; t < tg; ++t) {
                    cb_wait_front(cb_out, 1);
                    const uint32_t rd = get_read_ptr(cb_out);
                    asm volatile("" ::: "memory");
                    const uint32_t* in_t = reinterpret_cast<const uint32_t*>(rd);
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
                        hi += ah + (lo < al ? 1u : 0u);
                    }
                    a[0] = lo;
                    a[1] = hi;
                    cb_pop_front(cb_out, 1);
                }
                f[63] = bad;
            }
            for (uint32_t g = ng_r; g < NG; ++g) {
                uint32_t* f = reinterpret_cast<uint32_t*>(fl0 + 256 * g);
                f[63] = 0;
            }
            asm volatile("" ::: "memory");
            noc_async_write_page(o, so, fl0);
            noc_async_writes_flushed();
        } else {
            for (uint32_t g = 0; g < ng_r; ++g) {
                const uint32_t rem = r_ni - g * T;
                const uint32_t tg = rem < T ? rem : T;
                const uint32_t u = o * NG + g;
                for (uint32_t t = 0; t < tg; ++t) {
                    cb_wait_front(cb_out, 1);
                    const uint32_t rd = get_read_ptr(cb_out);
                    noc_async_write_page(u * T + t, so, rd);
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, 1);
                }
            }
        }
    };

    uint32_t o_cur = o0;
    for (uint32_t r = 0; r < n_runs; ++r) {
        const uint32_t rlen = get_arg_val<uint32_t>(8 + r);
        const uint32_t r_ni = DIRECT ? get_arg_val<uint32_t>(16 + r) : 0;
        uint32_t ng_r = (DIRECT && T) ? ((r_ni + T - 1) / T) : 0;
        if (ng_r > NG) ng_r = NG;
        for (uint32_t off = 0; off < rlen; off += OB) {
            const uint32_t nb = (rlen - off < OB) ? (rlen - off) : OB;
            for (uint32_t ch = 0; ch < NC; ++ch) {
                if (OB > 1 && DIRECT && CA_PRE) {
                    for (uint32_t g = 0; g < ng_r; ++g) {
                        ++seq;
                        while (*sem_go != seq) {}
                        asm volatile("" ::: "memory");
                        const uint32_t ap = mbox[0];
                        const uint32_t a0 = mbox[1];
                        const uint32_t tg = mbox[2];
                        const auto s_img = TensorAccessor(img_args, get_common_arg_val<uint32_t>(7 + g), PAGE);
                        if (TL) {
                            const uint32_t half = tg >> 1;
                            for (uint32_t t = half; t < tg; ++t) {
                                noc_async_read_page(a0 + g * TL + t, s_img, ap + (2 * t + 1) * PAGE);
                                noc_async_read_page(a0 + (NG + g) * TL + t, s_img, ap + (2 * t + 2) * PAGE);
                            }
                        } else {
                            const uint32_t na_g = 2 * tg + 1;
                            const uint32_t j0 = g ? 1 : 0;
                            const uint32_t mid = j0 + ((na_g - j0) >> 1);
                            for (uint32_t j = mid; j < na_g; ++j) noc_async_read_page(a0 + j, s_img, ap + j * PAGE);
                        }
                        noc_async_read_barrier();
                        asm volatile("" ::: "memory");
                        *sem_done = seq;
                    }
                }
                for (uint32_t b = 0; b < nb; ++b) {
                    ++seq;
                    while (*sem_go != seq) {}
                    asm volatile("" ::: "memory");
                    const uint32_t rd_i = mbox[0];
                    const uint32_t wr_v = mbox[1];
                    const uint32_t wr_sc = mbox[2];
                    const uint32_t* in_p = reinterpret_cast<const uint32_t*>(rd_i);
                    uint32_t* v0 = reinterpret_cast<uint32_t*>(wr_v);
                    uint32_t* sc0 = reinterpret_cast<uint32_t*>(wr_sc);

                    uint32_t n_pend = 0;
                    uint32_t n_dirty = 0;
                    uint8_t dirty_slots[128];
                    const uint32_t* last_blk = nullptr;
                    uint32_t last_key = 0xffffffffu;
                    uint32_t last_sc = 0u;
                    const auto flush_pend = [&]() {
                        if (!n_pend) return;
                        noc_async_read_barrier();
                        asm volatile("" ::: "memory");
                        for (uint32_t d = 0; d < n_dirty; ++d) tag[dirty_slots[d]] &= 0x7fffffffu;
                        n_dirty = 0;
                        for (uint32_t i = 0; i < n_pend; ++i) {
                            const uint32_t raw_k = pend_k[i];
                            const uint32_t kk = raw_k & 0x7fffu;
                            const uint32_t loc = pend_loc[i];
                            const uint32_t sl = loc >> 7;
                            const uint32_t of = loc & 127u;
                            const uint32_t* blk = stg_p + (sl << 7);
                            const uint32_t* c = blk + of;
                            const uint32_t c0 = c[0], c1 = c[1], c2 = c[5], c3 = c[6];
                            const uint32_t c4 = c[25], c5 = c[26], c6 = c[30], c7 = c[31];
                            const uint32_t sc = blk[125] | ((raw_k & 0x8000u) << 16);
                            uint32_t* p = v0 + kk;
                            *p = c0; p += 1024; *p = c1; p += 1024;
                            *p = c2; p += 1024; *p = c3; p += 1024;
                            *p = c4; p += 1024; *p = c5; p += 1024;
                            *p = c6; p += 1024; *p = c7;
                            sc0[kk] = sc;
                        }
                        n_pend = 0;
                        last_key = 0xffffffffu;
                    };

                    for (uint32_t k = 512; k < 1024; ++k) {
                        const uint32_t pk = in_p[k];
                        if (__builtin_expect((int32_t)pk < 0, 0)) {
                            sc0[k] = 0u;
                            continue;
                        }
                        const uint32_t sign = (pk << 1) & 0x80000000u;
                        const uint32_t key = (pk >> 2) & 0x0ff3fcffu;
                        const uint32_t dz = (pk >> 20) & 3u;
                        const uint32_t dy = (pk >> 10) & 3u;
                        const uint32_t dx = pk & 3u;
                        const uint32_t zy = (dz << 2) + dz + dy;
                        const uint32_t of = (zy << 2) + zy + dx;
                        if (__builtin_expect(key == last_key, 1)) {
                            const uint32_t* c = last_blk + of;
                            const uint32_t c0 = c[0], c1 = c[1], c2 = c[5], c3 = c[6];
                            const uint32_t c4 = c[25], c5 = c[26], c6 = c[30], c7 = c[31];
                            uint32_t* p = v0 + k;
                            *p = c0; p += 1024; *p = c1; p += 1024;
                            *p = c2; p += 1024; *p = c3; p += 1024;
                            *p = c4; p += 1024; *p = c5; p += 1024;
                            *p = c6; p += 1024; *p = c7;
                            sc0[k] = last_sc | sign;
                            continue;
                        }
                        const uint32_t bx = key & 0xffu;
                        const uint32_t by = (key >> 10) & 0xffu;
                        const uint32_t bz = key >> 20;
                        const uint32_t slot = (bx ^ (by << 3) ^ (bz << 6)) & 255u;
                        if (__builtin_expect(n_pend == 128u, 0)) flush_pend();
                        const uint32_t t = tag[slot];
                        if (__builtin_expect(t == key, 1)) {
                            const uint32_t* blk = stg_p + (slot << 7);
                            const uint32_t sc = blk[125];
                            last_key = key;
                            last_blk = blk;
                            last_sc = sc;
                            const uint32_t* c = blk + of;
                            const uint32_t c0 = c[0], c1 = c[1], c2 = c[5], c3 = c[6];
                            const uint32_t c4 = c[25], c5 = c[26], c6 = c[30], c7 = c[31];
                            uint32_t* p = v0 + k;
                            *p = c0; p += 1024; *p = c1; p += 1024;
                            *p = c2; p += 1024; *p = c3; p += 1024;
                            *p = c4; p += 1024; *p = c5; p += 1024;
                            *p = c6; p += 1024; *p = c7;
                            sc0[k] = sc | sign;
                        } else {
                            const uint16_t pk_k = uint16_t(k | (sign >> 16));
                            if (t == (key | 0x80000000u)) {
                                pend_k[n_pend] = pk_k;
                                pend_loc[n_pend] = uint16_t((slot << 7) | of);
                                ++n_pend;
                            } else {
                                if (t & 0x80000000u) flush_pend();
                                tag[slot] = key | 0x80000000u;
                                dirty_slots[n_dirty++] = uint8_t(slot);
                                const uint32_t blk_page = (bz * BY + by) * BX + bx;
                                const uint64_t addr = fast_bank
                                    ? (bank_base[blk_page & 7u] + ((uint64_t)(blk_page >> 3) << 9))
                                    : s_tab.get_noc_addr(blk_page);
                                noc_async_read_one_packet(addr, stg_base + (slot << 9), BLK_BYTES);
                                pend_k[n_pend] = pk_k;
                                pend_loc[n_pend] = uint16_t((slot << 7) | of);
                                ++n_pend;
                            }
                        }
                    }
                    flush_pend();

                    asm volatile("" ::: "memory");
                    *sem_done = seq;

                    if ((OB == 1 || (!CA_PRE && b == 0)) && DIRECT) {
                        for (uint32_t g = 0; g < ng_r; ++g) {
                            ++seq;
                            while (*sem_go != seq) {}
                            asm volatile("" ::: "memory");
                            const uint32_t ap = mbox[0];
                            const uint32_t a0 = mbox[1];
                            const uint32_t tg = mbox[2];
                            const auto s_img = TensorAccessor(img_args, get_common_arg_val<uint32_t>(7 + g), PAGE);
                            if (TL) {
                                const uint32_t half = tg >> 1;
                                for (uint32_t t = half; t < tg; ++t) {
                                    noc_async_read_page(a0 + g * TL + t, s_img, ap + (2 * t + 1) * PAGE);
                                    noc_async_read_page(a0 + (NG + g) * TL + t, s_img, ap + (2 * t + 2) * PAGE);
                                }
                            } else {
                                const uint32_t na_g = 2 * tg + 1;
                                const uint32_t j0 = g ? 1 : 0;
                                const uint32_t mid = j0 + ((na_g - j0) >> 1);
                                for (uint32_t j = mid; j < na_g; ++j) noc_async_read_page(a0 + j, s_img, ap + j * PAGE);
                            }
                            noc_async_read_barrier();
                            asm volatile("" ::: "memory");
                            *sem_done = seq;
                        }
                    }

                    if (!T) {
                        const uint32_t u = (o_cur + b) * NC + ch;
                        cb_wait_front(cb_out, 2);
                        const uint32_t rd = get_read_ptr(cb_out);
                        noc_async_write_page(2 * u, so, rd);
                        noc_async_write_page(2 * u + 1, so, rd + PAGE);
                        noc_async_writes_flushed();
                        cb_pop_front(cb_out, 2);
                    } else if (ch + 1 == NC) {
                        emit_direct(o_cur + b, r_ni, ng_r);
                    }
                }
            }
            o_cur += nb;
        }
    }
    noc_async_write_barrier();
}
