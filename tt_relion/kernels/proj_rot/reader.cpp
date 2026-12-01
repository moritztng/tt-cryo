// proj_rot reader. Per orientation: read its 6 PF-scaled rotation coefficients and fill 6 broadcast tiles for compute.
// Per 1024-pixel chunk: read the chunk's pixel x, y tiles; wait for compute's floor(x, y, z) / raw xp / r2 tiles; build
// each pixel's base-voxel index on the RISC-V from the float bits (floors are small integers, r2 >= 0 compares as uint);
// gather the 64 B corner brick per pixel; scatter it into 16 corner tiles, zeroing pixels outside the radius and negating
// the imaginary corners of Friedel-flipped pixels (xp < 0): exact, since lerp(-a, -b, f) == -lerp(a, b, f) in IEEE.
// NA > 0 (the direct squared difference): the seventh word of an orientation's row names its particle, and per chunk
// that particle's NA image pages (sqrt(w), then re, im per translation, already times sqrt(w)) go to compute as well.
// NG groups of translations come as NG image tensors of one shape (GS = 0) or as one tensor whose S pages per chunk
// hold them GS pages apart: the first group's pages are read before the gather, the others after it, while compute
// lerps (cb_a holds two groups, and compute takes none before the corners).
// TL > 0: one tensor whose chunk holds every group's re pages (TL a group), then every group's im pages, then the one
// sqrt(w) page; compute gets them in the order above.
#include "api/dataflow/dataflow_api.h"

namespace {
inline int32_t f2i(uint32_t b) {  // b = bits of an integer-valued float with |v| < 2^23
    const uint32_t a = b & 0x7fffffffu;
    if (a < 0x3f800000u) return 0;
    const uint32_t e = (a >> 23) - 127u;
    const int32_t m = int32_t(((a & 0x7fffffu) | 0x800000u) >> (23u - e));
    return (b >> 31) ? -m : m;
}
inline int32_t f2u(uint32_t b) {  // non-negative integer-valued float (q_x >= 0)
    if (b < 0x3f800000u) return 0;
    const uint32_t e = (b >> 23) - 127u;
    return int32_t(((b & 0x7fffffu) | 0x800000u) >> (23u - e));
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
    constexpr uint32_t cb_v = 0, cb_c = 6, cb_xy = 7, cb_i = 8, cb_stage = 3, cb_rot = 9, cb_flag = 12, cb_a = 13;
    constexpr uint32_t PAGE = 4096, BRICK = 64;

    const auto s_tab = TensorAccessor(tab_args, get_common_arg_val<uint32_t>(0), BRICK);
    const auto s_pix = TensorAccessor(pix_args, get_common_arg_val<uint32_t>(1), PAGE);
    const auto s_rot = TensorAccessor(rot_args, get_common_arg_val<uint32_t>(2), 32);
    const uint32_t o0 = get_arg_val<uint32_t>(0);
    const uint32_t no = get_arg_val<uint32_t>(1);
    const uint32_t NA = DIRECT ? 2 * get_arg_val<uint32_t>(2) + 1 : 0;     // T translations, a runtime argument
    const uint32_t S = get_arg_val<uint32_t>(3);                           // image pages per chunk in the tensor, >= NA
    const uint32_t NG = NA ? get_arg_val<uint32_t>(4) : 0;
    const uint32_t GS = get_arg_val<uint32_t>(5);                          // pages from one group to the next in a chunk
    const uint32_t TL = NA ? get_arg_val<uint32_t>(6) : 0;                 // translations per group in the tensor, or 0
    const auto issue_images = [&](uint32_t g, uint32_t a0) {
        const auto s_img = TensorAccessor(img_args, get_common_arg_val<uint32_t>(3 + g), PAGE);
        cb_reserve_back(cb_a, NA);
        const uint32_t ap = get_write_ptr(cb_a);
        if (TL) {
            if (g == 0) noc_async_read_page(a0 + 2 * NG * TL, s_img, ap);
            for (uint32_t t = 0; 2 * t + 1 < NA; ++t) {
                noc_async_read_page(a0 + g * TL + t, s_img, ap + (2 * t + 1) * PAGE);
                noc_async_read_page(a0 + (NG + g) * TL + t, s_img, ap + (2 * t + 2) * PAGE);
            }
        } else {
            for (uint32_t j = (g ? 1 : 0); j < NA; ++j) noc_async_read_page(a0 + j, s_img, ap + j * PAGE);
        }
    };

    const uint32_t stg_l1 = get_write_ptr(cb_stage);
    const uint32_t* stg_p = reinterpret_cast<const uint32_t*>(stg_l1);
    const uint32_t rot_l1 = get_write_ptr(cb_rot);
    const uint32_t* rot_p = reinterpret_cast<const uint32_t*>(rot_l1);
    volatile tt_l1_ptr uint32_t* mbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot_l1 + 32);
    volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    uint32_t seq = 0;
    // per pixel: 0 = normal, 1 = Friedel-flipped, 2 = outside the radius (L1 scratch CB, not the small RISC-V stack)
    uint8_t* flag = reinterpret_cast<uint8_t*>(get_write_ptr(cb_flag));
    const uint32_t* flag4 = reinterpret_cast<const uint32_t*>(flag);
    uint64_t bank_base[8];
    for (uint32_t b = 0; b < 8; ++b) bank_base[b] = s_tab.get_noc_addr(b);
    const bool fast_bank =
        (s_tab.get_noc_addr(8) == bank_base[0] + BRICK) && (s_tab.get_noc_addr(15) == bank_base[7] + BRICK);

    for (uint32_t o = o0; o < o0 + no; ++o) {
        noc_async_read_page(o, s_rot, rot_l1);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        cb_reserve_back(cb_c, 6);
        uint32_t* c = reinterpret_cast<uint32_t*>(get_write_ptr(cb_c));
        for (uint32_t j = 0; j < 6; ++j) {
            const uint32_t v = rot_p[j];
            uint32_t* cj = c + (j << 10);
            for (uint32_t k = 0; k < 1024; k += 8) {
                cj[k] = v; cj[k + 1] = v; cj[k + 2] = v; cj[k + 3] = v;
                cj[k + 4] = v; cj[k + 5] = v; cj[k + 6] = v; cj[k + 7] = v;
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(cb_c, 6);
        const uint32_t part = NA ? uint32_t(f2i(rot_p[6])) : 0;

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

            cb_wait_front(cb_i, 5);
            cb_reserve_back(cb_v, 16);
            const uint32_t rd_i = get_read_ptr(cb_i);
            const uint32_t wr_v = get_write_ptr(cb_v);
            mbox[0] = rd_i;
            mbox[1] = wr_v;
            asm volatile("" ::: "memory");
            *sem_go = ++seq;

            const uint32_t* in0 = reinterpret_cast<const uint32_t*>(rd_i);
            const uint32_t* in1 = in0 + 1024;
            const uint32_t* in2 = in0 + 2048;
            const uint32_t* in3 = in0 + 3072;
            const uint32_t* in4 = in0 + 4096;
            uint32_t sp = stg_l1;
            for (uint32_t k = 0; k < 512; ++k, sp += BRICK) {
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
            // Overlap group-0 image page reads with s_tab brick reads under one NOC barrier
            if (NG) issue_images(0, (part * NC + ch) * S);
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
            if (NG) cb_push_back(cb_a, NA);

            uint32_t* v0 = reinterpret_cast<uint32_t*>(wr_v);
            constexpr uint32_t sgn = 0x80000000u;
            for (uint32_t k = 0; k < 512; k += 8) {
                const uint32_t f4a = flag4[k >> 2], f4b = flag4[(k >> 2) + 1];
                if (f4a == 0u && f4b == 0u) {
                    const uint32_t* b0 = stg_p + (k << 4);
                    uint32_t* p = v0 + k;
                    for (uint32_t j = 0; j < 16; ++j, p += 1024) {
                        p[0] = b0[j]; p[1] = b0[j + 16]; p[2] = b0[j + 32]; p[3] = b0[j + 48];
                        p[4] = b0[j + 64]; p[5] = b0[j + 80]; p[6] = b0[j + 96]; p[7] = b0[j + 112];
                    }
                } else if (f4a == 0x01010101u && f4b == 0x01010101u) {
                    const uint32_t* b0 = stg_p + (k << 4);
                    uint32_t* p = v0 + k;
                    for (uint32_t j = 0; j < 16; j += 2, p += 2048) {
                        p[0] = b0[j]; p[1] = b0[j + 16]; p[2] = b0[j + 32]; p[3] = b0[j + 48];
                        p[4] = b0[j + 64]; p[5] = b0[j + 80]; p[6] = b0[j + 96]; p[7] = b0[j + 112];
                        p[1024] = b0[j + 1] ^ sgn; p[1025] = b0[j + 17] ^ sgn; p[1026] = b0[j + 33] ^ sgn; p[1027] = b0[j + 49] ^ sgn;
                        p[1028] = b0[j + 65] ^ sgn; p[1029] = b0[j + 81] ^ sgn; p[1030] = b0[j + 97] ^ sgn; p[1031] = b0[j + 113] ^ sgn;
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
            while (*sem_done != seq) {}
            asm volatile("" ::: "memory");
            cb_pop_front(cb_i, 5);
            cb_push_back(cb_v, 16);
            for (uint32_t g = 1; g < NG; ++g) {
                issue_images(g, (part * NC + ch) * S + g * GS);
                noc_async_read_barrier();
                cb_push_back(cb_a, NA);
            }
        }
    }
}
