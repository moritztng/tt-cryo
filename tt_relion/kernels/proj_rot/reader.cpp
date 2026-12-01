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
    const int32_t e = int32_t(a >> 23) - 127;
    const int32_t m = int32_t((a & 0x7fffffu) | 0x800000u) >> (23 - e);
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
    constexpr uint32_t AHEAD = get_compile_time_arg_val(base + 8);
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
    const auto images = [&](uint32_t g, uint32_t a0) {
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
            for (uint32_t j = 0; j < NA; ++j) noc_async_read_page(a0 + j, s_img, ap + j * PAGE);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, NA);
    };

    const auto read_xy = [&](uint32_t ch) {
        cb_reserve_back(cb_xy, 2);
        const uint32_t xy = get_write_ptr(cb_xy);
        noc_async_read_page(2 * ch, s_pix, xy);
        noc_async_read_page(2 * ch + 1, s_pix, xy + PAGE);
        noc_async_read_barrier();
        cb_push_back(cb_xy, 2);
    };

    const uint32_t stg_l1 = get_write_ptr(cb_stage);
    const uint32_t rot_l1 = get_write_ptr(cb_rot);
    volatile tt_l1_ptr uint32_t* rot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rot_l1);
    // per pixel: 0 = normal, 1 = Friedel-flipped, 2 = outside the radius (L1 scratch CB, not the small RISC-V stack)
    uint8_t* __restrict__ flag = reinterpret_cast<uint8_t*>(get_write_ptr(cb_flag));

    for (uint32_t o = o0; o < o0 + no; ++o) {
        noc_async_read_page(o, s_rot, rot_l1);
        noc_async_read_barrier();
        cb_reserve_back(cb_c, 6);
        uint32_t* __restrict__ c = reinterpret_cast<uint32_t*>(get_write_ptr(cb_c));
        for (uint32_t j = 0; j < 6; ++j) {
            const uint32_t v = rot[j];
            uint32_t* cj = c + j * 1024;
            for (uint32_t k = 0; k < 1024; k += 4) {
                cj[k] = v;
                cj[k + 1] = v;
                cj[k + 2] = v;
                cj[k + 3] = v;
            }
        }
        cb_push_back(cb_c, 6);
        const uint32_t part = NA ? uint32_t(f2i(rot[6])) : 0;
        if (AHEAD && NC) read_xy(0);
        for (uint32_t ch = 0; ch < NC; ++ch) {
            if (!AHEAD) read_xy(ch);
            else if (ch + 1 < NC) read_xy(ch + 1);

            cb_wait_front(cb_i, 5);
            const uint32_t* __restrict__ in = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_i));
            uint32_t sp = stg_l1;
            for (uint32_t k = 0; k < 1024; ++k, sp += BRICK) {
                if (in[4 * 1024 + k] >= LIM) {
                    flag[k] = 2;
                    continue;
                }
                const uint32_t xb = in[3 * 1024 + k];
                flag[k] = ((xb >> 31) && (xb & 0x7fffffffu)) ? 1 : 0;
                int32_t xi = f2i(in[k]), yi = f2i(in[1024 + k]) + IY, zi = f2i(in[2048 + k]) + IZ;
                xi = xi < 0 ? 0 : (xi > XS - 2 ? XS - 2 : xi);
                yi = yi < 0 ? 0 : (yi > YS - 2 ? YS - 2 : yi);
                zi = zi < 0 ? 0 : (zi > ZS - 2 ? ZS - 2 : zi);
                noc_async_read(s_tab.get_noc_addr(uint32_t((zi * YS + yi) * XS + xi)), sp, BRICK);
            }
            noc_async_read_barrier();
            cb_pop_front(cb_i, 5);
            cb_reserve_back(cb_v, 16);
            const uint32_t* __restrict__ stg = reinterpret_cast<const uint32_t*>(stg_l1);
            uint32_t* __restrict__ v = reinterpret_cast<uint32_t*>(get_write_ptr(cb_v));
            for (uint32_t k = 0; k < 1024; ++k) {
                const uint32_t* b = stg + 16 * k;
                const uint8_t f = flag[k];
                if (f == 0) {
                    const uint32_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];
                    v[0 * 1024 + k] = b0; v[1 * 1024 + k] = b1; v[2 * 1024 + k] = b2; v[3 * 1024 + k] = b3;
                    v[4 * 1024 + k] = b4; v[5 * 1024 + k] = b5; v[6 * 1024 + k] = b6; v[7 * 1024 + k] = b7;
                    const uint32_t b8 = b[8], b9 = b[9], b10 = b[10], b11 = b[11], b12 = b[12], b13 = b[13], b14 = b[14], b15 = b[15];
                    v[8 * 1024 + k] = b8; v[9 * 1024 + k] = b9; v[10 * 1024 + k] = b10; v[11 * 1024 + k] = b11;
                    v[12 * 1024 + k] = b12; v[13 * 1024 + k] = b13; v[14 * 1024 + k] = b14; v[15 * 1024 + k] = b15;
                } else if (f == 1) {
                    const uint32_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];
                    v[0 * 1024 + k] = b0; v[1 * 1024 + k] = b1 ^ 0x80000000u; v[2 * 1024 + k] = b2; v[3 * 1024 + k] = b3 ^ 0x80000000u;
                    v[4 * 1024 + k] = b4; v[5 * 1024 + k] = b5 ^ 0x80000000u; v[6 * 1024 + k] = b6; v[7 * 1024 + k] = b7 ^ 0x80000000u;
                    const uint32_t b8 = b[8], b9 = b[9], b10 = b[10], b11 = b[11], b12 = b[12], b13 = b[13], b14 = b[14], b15 = b[15];
                    v[8 * 1024 + k] = b8; v[9 * 1024 + k] = b9 ^ 0x80000000u; v[10 * 1024 + k] = b10; v[11 * 1024 + k] = b11 ^ 0x80000000u;
                    v[12 * 1024 + k] = b12; v[13 * 1024 + k] = b13 ^ 0x80000000u; v[14 * 1024 + k] = b14; v[15 * 1024 + k] = b15 ^ 0x80000000u;
                } else {
                    for (uint32_t j = 0; j < 16; ++j) v[j * 1024 + k] = 0;
                }
            }
            cb_push_back(cb_v, 16);
            for (uint32_t g = 0; g < NG; ++g) images(g, (part * NC + ch) * S + g * GS);
        }
    }
}
