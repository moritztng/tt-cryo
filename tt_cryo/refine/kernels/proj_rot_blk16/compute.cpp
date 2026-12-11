// proj_rot_blk16 compute:
// - coords() packs clamped (xi, yi, zi) + out-of-radius sentinel into 1 uint32 tile (cb_i) and pushes Friedel flag cb_q.
// - lerps() unpacks 8 complex-packed uint32 corner tiles (cb_v: (im_u16 << 16) | re_u16) + 1 fp32 scale tile (cb_sc)
//   + Friedel flag (cb_q), computes exact fp32 trilinear lerp scaled by block scale, and outputs Re/Im to cb_b/cb_out.
// - d2() + FOLD=4 identical to proj_rot_fused.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/rounding.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "dev_mem_map.h"

static float g_xs_max = 0.0f;
static float g_ys_max = 0.0f;
static float g_zs_max = 0.0f;
static int32_t g_xs_i = 0;
static int32_t g_ys_i = 0;
static int32_t g_zs_i = 0;
static float g_iy_f = 0.0f;
static float g_iz_f = 0.0f;
static float g_lim_f = 0.0f;
static uint32_t g_rot_base = 0;
static float g_e0 = 0.0f, g_e1 = 0.0f, g_e2 = 0.0f, g_e3 = 0.0f, g_e4 = 0.0f, g_e5 = 0.0f;

inline void init_coord_params(uint32_t xs_max, uint32_t ys_max, uint32_t zs_max,
                              uint32_t iy_u, uint32_t iz_u, uint32_t lim_bits) {
    g_xs_max = static_cast<float>(xs_max);
    g_ys_max = static_cast<float>(ys_max);
    g_zs_max = static_cast<float>(zs_max);
    g_xs_i = static_cast<int32_t>(xs_max);
    g_ys_i = static_cast<int32_t>(ys_max);
    g_zs_i = static_cast<int32_t>(zs_max);
    g_iy_f = static_cast<float>(static_cast<int32_t>(iy_u));
    g_iz_f = static_cast<float>(static_cast<int32_t>(iz_u));
    union { uint32_t u; float f; } c;
    c.u = lim_bits;
    g_lim_f = c.f;
}

inline void load_rot_b(uint32_t b) {
    if (!g_rot_base) {
        auto* mb = reinterpret_cast<volatile mailboxes_t*>(MEM_MAILBOX_BASE);
        uint32_t rd = mb->launch_msg_rd_ptr;
        uint32_t base = mb->launch[rd].kernel_config.kernel_config_base[0];
        uint32_t off = mb->launch[rd].kernel_config.sem_offset[0];
        g_rot_base = *reinterpret_cast<volatile uint32_t*>(base + off + 2u * 16u);
    }
    const volatile float* rp = reinterpret_cast<const volatile float*>(g_rot_base + b * 64u);
    g_e0 = rp[0]; g_e1 = rp[1];
    g_e2 = rp[2]; g_e3 = rp[3];
    g_e4 = rp[4]; g_e5 = rp[5];
}

__attribute__((noinline)) void sfpu_rot_face() {
    // Input:  dst[0]=x, dst[1]=y
    // Output: dst[0]=px, dst[1]=py, dst[2]=pz
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat y = sfpi::dst_reg[1 * S];
        sfpi::dst_reg[2 * S] = x * g_e4 + y * g_e5;
        sfpi::dst_reg[1 * S] = x * g_e2 + y * g_e3;
        sfpi::dst_reg[0]     = x * g_e0 + y * g_e1;
        sfpi::dst_reg++;
    }
}

__attribute__((noinline)) void sfpu_coords_post_face() {
    // Input:  dst[0]=px, dst[1]=py, dst[2]=pz
    // Output: dst[0]=fx, dst[1]=fy, dst[2]=fz, dst[3]=packed u32 (xi | yi<<10 | zi<<20 | neg<<30 | oob<<31)
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat px = sfpi::dst_reg[0];
        sfpi::vFloat py = sfpi::dst_reg[1 * S];
        sfpi::vFloat pz = sfpi::dst_reg[2 * S];
        sfpi::vUInt pk = 0u;
        {
            sfpi::vFloat r2 = px * px + py * py + pz * pz;
            v_if (r2 >= g_lim_f) { pk = sfpi::vUInt(0x80000000u); } v_endif;
        }
        v_if (px < 0.0f) {
            px = -px;
            py = -py;
            pz = -pz;
            pk |= sfpi::vUInt(0x40000000u);
        } v_endif;

        sfpi::vUInt of = 0u;
        {
            sfpi::vFloat v = px;
            v_if (v > g_xs_max) { v = g_xs_max; } v_endif;
            sfpi::vInt ix = sfpi::float_to_int16(v, sfpi::RoundMode::NearestEven);
            sfpi::vFloat fx = sfpi::int32_to_float(ix, 0);
            v_if (fx > v) {
                fx = fx - 1.0f;
                ix = ix - 1;
            } v_endif;
            sfpi::dst_reg[0] = px - fx;
            sfpi::vUInt ux = sfpi::vUInt(ix);
            of = ux & 3u;
            pk |= (ux >> 2) << 7;
        }
        {
            sfpi::vFloat a = sfpi::abs(py);
            v_if (a > 1024.0f) { a = 1024.0f; } v_endif;
            sfpi::vInt ia = sfpi::float_to_int16(a, sfpi::RoundMode::NearestEven);
            sfpi::vFloat fa = sfpi::int32_to_float(ia, 0);
            v_if (fa > a) { fa = fa - 1.0f; } v_endif;
            sfpi::vFloat fl = fa;
            v_if (py < 0.0f) {
                fl = -fa;
                v_if (fa != a) { fl = fl - 1.0f; } v_endif;
            } v_endif;
            sfpi::dst_reg[1 * S] = py - fl;
            sfpi::vFloat iy_f = fl + g_iy_f;
            v_if (iy_f < 0.0f) { iy_f = 0.0f; } v_endif;
            v_if (iy_f > g_ys_max) { iy_f = g_ys_max; } v_endif;
            sfpi::vUInt uy = sfpi::vUInt(sfpi::float_to_int16(iy_f, sfpi::RoundMode::NearestEven));
            sfpi::vUInt dy = uy & 3u;
            of += (dy << 2) + dy;
            pk |= (uy >> 2) << 14;
        }
        {
            sfpi::vFloat a = sfpi::abs(pz);
            v_if (a > 1024.0f) { a = 1024.0f; } v_endif;
            sfpi::vInt ia = sfpi::float_to_int16(a, sfpi::RoundMode::NearestEven);
            sfpi::vFloat fa = sfpi::int32_to_float(ia, 0);
            v_if (fa > a) { fa = fa - 1.0f; } v_endif;
            sfpi::vFloat fl = fa;
            v_if (pz < 0.0f) {
                fl = -fa;
                v_if (fa != a) { fl = fl - 1.0f; } v_endif;
            } v_endif;
            sfpi::dst_reg[2 * S] = pz - fl;
            sfpi::vFloat iz_f = fl + g_iz_f;
            v_if (iz_f < 0.0f) { iz_f = 0.0f; } v_endif;
            v_if (iz_f > g_zs_max) { iz_f = g_zs_max; } v_endif;
            sfpi::vUInt uz = sfpi::vUInt(sfpi::float_to_int16(iz_f, sfpi::RoundMode::NearestEven));
            sfpi::vUInt dz = uz & 3u;
            of += (dz << 4) + (dz << 3) + dz;
            pk |= (uz >> 2) << 21;
        }
        sfpi::dst_reg[3 * S] = pk | of;
        sfpi::dst_reg++;
    }
}

template <uint32_t P, uint32_t O>
inline void sfpu_unpack_lerp_u16_face() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vUInt ua = sfpi::dst_reg[0];
        sfpi::vUInt ub = sfpi::dst_reg[1 * S];
        if constexpr (P == 0) {
            ua = ua & 0xffffu;
            ub = ub & 0xffffu;
        } else {
            ua = ua >> 16;
            ub = ub >> 16;
        }
        sfpi::vFloat a = sfpi::int32_to_float(sfpi::vInt(ua), 0);
        sfpi::vFloat b = sfpi::int32_to_float(sfpi::vInt(ub), 0);
        sfpi::vFloat f = sfpi::dst_reg[2 * S];
        sfpi::vFloat diff = b - a;
        sfpi::dst_reg[O * S] = diff * f + a;
        sfpi::dst_reg++;
    }
}

template <uint32_t A, uint32_t B, uint32_t F, uint32_t O>
inline void sfpu_lerp_exact_face() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat a = sfpi::dst_reg[A * S];
        sfpi::vFloat b = sfpi::dst_reg[B * S];
        sfpi::vFloat f = sfpi::dst_reg[F * S];
        sfpi::vFloat diff = b - a;
        sfpi::dst_reg[O * S] = diff * f + a;
        sfpi::dst_reg++;
    }
}

template <uint32_t P>
inline void sfpu_lerp_scale_face() {
    // dst[0]=y0, dst[1]=y1, dst[2]=fz, dst[3]=signed scale (sign bit = Friedel flip)
    // P==0 (Re): multiply by |sc|; P==1 (Im): multiply by sc directly
    constexpr uint32_t S = 32;
    const sfpi::vFloat bias = 32768.0f;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1 * S];
        sfpi::vFloat f = sfpi::dst_reg[2 * S];
        sfpi::vFloat sc = sfpi::dst_reg[3 * S];
        if constexpr (P == 0) {
            sc = sfpi::abs(sc);
        }
        sfpi::vFloat diff = b - a;
        sfpi::vFloat v = (diff * f + a) - bias;
        sfpi::dst_reg[0] = v * sc;
        sfpi::dst_reg++;
    }
}

inline void sfpu_d2_exact_face() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat dr = sfpi::dst_reg[0] - sfpi::dst_reg[2 * S];
        sfpi::vFloat di = sfpi::dst_reg[1 * S] - sfpi::dst_reg[3 * S];
        sfpi::dst_reg[0] = dr * dr + di * di;
        sfpi::dst_reg++;
    }
}

inline void sfpu_add01_face() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1 * S];
        sfpi::dst_reg[0] = a + b;
        sfpi::dst_reg++;
    }
}

inline void sfpu_mul2_face() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat g = sfpi::dst_reg[2 * S];
        sfpi::dst_reg[0] = sfpi::dst_reg[0] * g;
        sfpi::dst_reg[1 * S] = sfpi::dst_reg[1 * S] * g;
        sfpi::dst_reg++;
    }
}
#endif

ALWI void coords_rot_fused_tile(uint32_t b) {
    MATH((load_rot_b(b)));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_rot_face, 0, VectorMode::RC)));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_coords_post_face, 0, VectorMode::RC)));
}
template <uint32_t P, uint32_t O>
ALWI void unpack_lerp_u16_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_unpack_lerp_u16_face<P, O>, 0, VectorMode::RC)));
}
template <uint32_t A, uint32_t B, uint32_t F, uint32_t O>
ALWI void lerp_fused_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_lerp_exact_face<A, B, F, O>, 0, VectorMode::RC)));
}
template <uint32_t P>
ALWI void lerp_scale_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_lerp_scale_face<P>, 0, VectorMode::RC)));
}
ALWI void d2_fused_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_d2_exact_face, 0, VectorMode::RC)));
}
ALWI void add01_fused_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_add01_face, 0, VectorMode::RC)));
}
ALWI void mul_gb_fused_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_mul2_face, 0, VectorMode::RC)));
}

namespace {
constexpr uint32_t cb_v = 0, cb_f = 1, cb_sc = 2, cb_y = 5, cb_c = 6, cb_xy = 7, cb_i = 8, cb_p = 10, cb_q = 11, cb_qf = 12,
                   cb_a = 13, cb_gb = 14, cb_acc = 15, cb_out = 16, cb_b = 17, cb_fin = 20, cb_fout = 21;

inline void cp(uint32_t cb, uint32_t t, uint32_t d) {
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, t, d);
}

inline void coords(uint32_t b, bool own_xy) {
    if (own_xy) cb_wait_front(cb_xy, 2);
    cb_reserve_back(cb_f, 3);
    cb_reserve_back(cb_i, 1);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_xy);
    copy_tile(cb_xy, 0, 0);
    copy_tile(cb_xy, 1, 1);
    coords_rot_fused_tile(b);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    pack_tile(1, cb_f);
    pack_tile(2, cb_f);
    pack_reconfig_data_format(cb_i);
    pack_tile(3, cb_i);
    pack_reconfig_data_format(cb_f);
    tile_regs_release();

    if (own_xy) cb_pop_front(cb_xy, 2);
    cb_push_back(cb_f, 3);
    cb_push_back(cb_i, 1);
}

inline void lerps(uint32_t cb_o) {
    cb_wait_front(cb_v, 8);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_f, 3);
    cb_reserve_back(cb_o, 2);
    for (uint32_t P = 0; P < 2; ++P) {
        cb_reserve_back(cb_y, 2);
        for (uint32_t z = 0; z < 2; ++z) {
            const uint32_t base = 4 * z;
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_v);
            copy_tile(cb_v, base + 0, 0);
            copy_tile(cb_v, base + 1, 1);
            copy_tile(cb_f, 0, 2);
            if (P == 0) unpack_lerp_u16_tile<0, 3>();
            else        unpack_lerp_u16_tile<1, 3>();
            copy_tile(cb_v, base + 2, 0);
            copy_tile(cb_v, base + 3, 1);
            if (P == 0) unpack_lerp_u16_tile<0, 1>();
            else        unpack_lerp_u16_tile<1, 1>();
            copy_tile(cb_f, 1, 2);
            lerp_fused_tile<3, 1, 2, 0>();
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_y);
            tile_regs_release();
        }
        cb_push_back(cb_y, 2);
        cb_wait_front(cb_y, 2);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_y);
        copy_tile(cb_y, 0, 0);
        copy_tile(cb_y, 1, 1);
        copy_tile(cb_f, 2, 2);
        copy_tile(cb_sc, 0, 3);
        if (P == 0) lerp_scale_tile<0>();
        else        lerp_scale_tile<1>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_o);
        tile_regs_release();
        cb_pop_front(cb_y, 2);
    }
    cb_push_back(cb_o, 2);
    cb_pop_front(cb_v, 8);
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_f, 3);
}

inline void fold_group_l1() {
    cb_wait_front(cb_fin, 8);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_fin);
    copy_tile(cb_fin, 0, 0);
    add_binary_tile_init();
    for (uint32_t s = 1; s < 8; ++s) {
        copy_tile(cb_fin, s, 1);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_fout, 1);
    pack_tile(0, cb_fout);
    tile_regs_release();
    cb_pop_front(cb_fin, 8);
    cb_push_back(cb_fout, 1);

    cb_wait_front(cb_fin, 8);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_fin);
    copy_tile(cb_fin, 0, 0);
    add_binary_tile_init();
    for (uint32_t s = 1; s < 4; ++s) {
        copy_tile(cb_fin, s, 1);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_fout, 1);
    pack_tile(0, cb_fout);
    tile_regs_release();
    cb_pop_front(cb_fin, 8);
    cb_push_back(cb_fout, 1);
}

template <uint32_t FOLD4>
inline void d2(uint32_t T, uint32_t NG, uint32_t r_ni, bool first, bool last, bool own_a, bool wait_a_grp) {
    const uint32_t NA = 2 * T + 1;
    uint32_t ng_r = (r_ni + T - 1) / T;
    if (ng_r > NG) ng_r = NG;
    cb_wait_front(cb_b, 2);
    if (own_a || wait_a_grp) cb_wait_front(cb_a, NA);
    cb_reserve_back(cb_gb, 2);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_b);
    copy_tile(cb_b, 0, 0);
    copy_tile(cb_b, 1, 1);
    copy_tile(cb_a, 0, 2);
    mul_gb_fused_tile();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gb);
    pack_tile(1, cb_gb);
    tile_regs_release();
    cb_push_back(cb_gb, 2);
    cb_pop_front(cb_b, 2);
    cb_wait_front(cb_gb, 2);
    const uint32_t cb_o = last ? cb_out : cb_acc;
    uint32_t emitted = 0;
    copy_tile_to_dst_init_short(cb_gb);
    for (uint32_t g = 0; g < ng_r; ++g) {
        const uint32_t rem = r_ni - g * T;
        const uint32_t tg = rem < T ? rem : T;
        if (own_a) cb_wait_front(cb_a, NA);
        else if (wait_a_grp && g > 0) cb_wait_front(cb_a, (g + 1) * NA);
        const uint32_t a_off = own_a ? 0 : g * NA;
        for (uint32_t t = 0; t < tg; ++t) {
            if (!first) cb_wait_front(cb_acc, 1);
            cb_reserve_back(cb_o, 1);
            tile_regs_acquire();
            copy_tile(cb_gb, 0, 0);
            copy_tile(cb_gb, 1, 1);
            copy_tile(cb_a, a_off + 1 + 2 * t, 2);
            copy_tile(cb_a, a_off + 2 + 2 * t, 3);
            d2_fused_tile();
            if (!first) {
                copy_tile(cb_acc, 0, 1);
                add01_fused_tile();
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_o);
            tile_regs_release();
            cb_push_back(cb_o, 1);
            if (!first) cb_pop_front(cb_acc, 1);
            if constexpr (FOLD4) {
                if (last) {
                    ++emitted;
                    if (emitted == 8 || (g + 1 == ng_r && t + 1 == tg)) {
                        fold_group_l1();
                        emitted = 0;
                    }
                }
            }
        }
        if (own_a) cb_pop_front(cb_a, NA);
    }
    cb_pop_front(cb_gb, 2);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t AHEAD = get_compile_time_arg_val(0);
    constexpr uint32_t DIRECT = get_compile_time_arg_val(1);
    constexpr uint32_t OB = get_compile_time_arg_val(2);
    constexpr uint32_t FOLD4 = get_compile_time_arg_val(3);
    const uint32_t NC = get_common_arg_val<uint32_t>(0);
    const uint32_t xs_max = get_common_arg_val<uint32_t>(1);
    const uint32_t ys_max = get_common_arg_val<uint32_t>(2);
    const uint32_t zs_max = get_common_arg_val<uint32_t>(3);
    const uint32_t iy_u = get_common_arg_val<uint32_t>(4);
    const uint32_t iz_u = get_common_arg_val<uint32_t>(5);
    const uint32_t lim_bits = get_common_arg_val<uint32_t>(6);
    MATH((init_coord_params(xs_max, ys_max, zs_max, iy_u, iz_u, lim_bits)));

    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NG = DIRECT ? get_arg_val<uint32_t>(4) : 0;
    const uint32_t n_runs = get_arg_val<uint32_t>(7);
    const uint32_t NA = DIRECT ? 2 * T + 1 : 0;
    binary_op_init_common(cb_xy, cb_c, cb_out);
    for (uint32_t r = 0; r < n_runs; ++r) {
        const uint32_t rlen = get_arg_val<uint32_t>(8 + r);
        const uint32_t r_ni = DIRECT ? get_arg_val<uint32_t>(16 + r) : 0;
        for (uint32_t off = 0; off < rlen; off += OB) {
            const uint32_t nb = (rlen - off < OB) ? (rlen - off) : OB;
            cb_wait_front(cb_c, OB);
            if (OB == 1) {
                if (AHEAD) coords(0, true);
                for (uint32_t ch = 0; ch < NC; ++ch) {
                    if (!AHEAD || ch + 1 < NC) coords(0, true);
                    lerps(T ? cb_b : cb_out);
                    if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, true, false);
                }
            } else {
                if (AHEAD) {
                    cb_wait_front(cb_xy, 2);
                    coords(0, false);
                    if (nb == 1) cb_pop_front(cb_xy, 2);
                    for (uint32_t ch = 0; ch < NC; ++ch) {
                        for (uint32_t b = 0; b < nb; ++b) {
                            if (b + 1 < nb) {
                                coords(b + 1, false);
                                if (b + 1 == nb - 1) cb_pop_front(cb_xy, 2);
                            } else if (ch + 1 < NC) {
                                cb_wait_front(cb_xy, 2);
                                coords(0, false);
                                if (nb == 1) cb_pop_front(cb_xy, 2);
                            }
                            lerps(T ? cb_b : cb_out);
                            if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, false, b == 0 && NG);
                        }
                        if (NG) {
                            cb_wait_front(cb_a, NG * NA);
                            cb_pop_front(cb_a, NG * NA);
                        }
                    }
                } else {
                    for (uint32_t ch = 0; ch < NC; ++ch) {
                        cb_wait_front(cb_xy, 2);
                        for (uint32_t b = 0; b < nb; ++b) {
                            coords(b, false);
                            if (b + 1 == nb) cb_pop_front(cb_xy, 2);
                            lerps(T ? cb_b : cb_out);
                            if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, false, b == 0 && NG);
                        }
                        if (NG) {
                            cb_wait_front(cb_a, NG * NA);
                            cb_pop_front(cb_a, NG * NA);
                        }
                    }
                }
            }
            cb_pop_front(cb_c, OB);
        }
    }
}
