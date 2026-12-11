// proj_rot_blk16 reader: 64-slot direct-mapped 5x5x5 block-scaled uint16 L1 cache (32 KB),
// reading 1 packed uint32 coord tile (cb_i) and writing 8 complex-packed corner tiles (cb_v) + 1 scale tile (cb_sc).
#include "api/dataflow/dataflow_api.h"

namespace {
inline int32_t f2i(uint32_t b) {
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
    constexpr uint32_t DIRECT = get_compile_time_arg_val(base);
    constexpr uint32_t OB = get_compile_time_arg_val(base + 1);
    constexpr uint32_t CA_PRE = get_compile_time_arg_val(base + 2);
    constexpr uint32_t cb_v = 0, cb_sc = 2, cb_stage = 3, cb_c = 6, cb_xy = 7, cb_i = 8, cb_rot = 9, cb_a = 13;
    constexpr uint32_t PAGE = 4096, BLK_BYTES = 512;

    const auto s_tab = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(0), BLK_BYTES);
    const auto s_pix = TensorAccessor(pix_args, get_common_arg_val<uint32_t>(1), PAGE);
    const auto s_rot = TensorAccessor(rot_args, get_common_arg_val<uint32_t>(2), 32);
    const uint32_t NC = get_common_arg_val<uint32_t>(3);
    const uint32_t BX = get_common_arg_val<uint32_t>(4);
    const uint32_t BY = get_common_arg_val<uint32_t>(5);
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NA = DIRECT ? 2 * T + 1 : 0;
    const uint32_t S = get_arg_val<uint32_t>(3);
    const uint32_t NG = NA ? get_arg_val<uint32_t>(4) : 0;
    const uint32_t GS = get_arg_val<uint32_t>(5);
    const uint32_t TL = NA ? get_arg_val<uint32_t>(6) : 0;
    const uint32_t n_runs = get_arg_val<uint32_t>(7);

    const uint32_t stg_base = get_write_ptr(cb_stage);  // reader owns [0..32KB)
    const uint32_t* stg_p = reinterpret_cast<const uint32_t*>(stg_base);
    const uint32_t rot_l1 = get_write_ptr(cb_rot);
    const uint32_t* rot_p = reinterpret_cast<const uint32_t*>(rot_l1);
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

    const auto images_dual_at = [&](uint32_t g, uint32_t a0, uint32_t ap, uint32_t tg) {
        const auto s_img = TensorAccessor(img_args, get_common_arg_val<uint32_t>(6 + g), PAGE);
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

    volatile tt_l1_ptr uint32_t* sem_rot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    *sem_rot = get_write_ptr(cb_c);
    asm volatile("" ::: "memory");

    uint32_t o_cur = o0;
    for (uint32_t r = 0; r < n_runs; ++r) {
        const uint32_t rlen = get_arg_val<uint32_t>(8 + r);
        const uint32_t r_ni = DIRECT ? get_arg_val<uint32_t>(16 + r) : 0;
        uint32_t ng_r = (DIRECT && T) ? ((r_ni + T - 1) / T) : 0;
        if (ng_r > NG) ng_r = NG;
        for (uint32_t off = 0; off < rlen; off += OB) {
            const uint32_t nb = (rlen - off < OB) ? (rlen - off) : OB;
            cb_reserve_back(cb_c, OB);
            const uint32_t c_l1 = get_write_ptr(cb_c);
            for (uint32_t b = 0; b < nb; ++b) {
                noc_async_read_page(o_cur + b, s_rot, c_l1 + b * 64u);
            }
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
            uint32_t part = 0;
            if (NA) part = uint32_t(f2i(reinterpret_cast<const uint32_t*>(c_l1)[6]));
            cb_push_back(cb_c, OB);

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
                    cb_wait_front(cb_i, 1);
                    cb_reserve_back(cb_v, 8);
                    cb_reserve_back(cb_sc, 1);
                    const uint32_t rd_i = get_read_ptr(cb_i);
                    const uint32_t wr_v = get_write_ptr(cb_v);
                    const uint32_t wr_sc = get_write_ptr(cb_sc);
                    mbox[0] = rd_i;
                    mbox[1] = wr_v;
                    mbox[2] = wr_sc;
                    asm volatile("" ::: "memory");
                    *sem_go = ++seq;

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

                    for (uint32_t k = 0; k < 512; ++k) {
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

                    while (*sem_done != seq) {}
                    asm volatile("" ::: "memory");
                    cb_pop_front(cb_i, 1);
                    cb_push_back(cb_v, 8);
                    cb_push_back(cb_sc, 1);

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
