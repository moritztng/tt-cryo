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

static float g_xs_max = 0.0f;
static float g_ys_max = 0.0f;
static float g_zs_max = 0.0f;
static float g_iy_f = 0.0f;
static float g_iz_f = 0.0f;
static float g_lim_f = 0.0f;

inline void init_coord_params(uint32_t xs_max, uint32_t ys_max, uint32_t zs_max,
                              uint32_t iy_u, uint32_t iz_u, uint32_t lim_bits) {
    g_xs_max = static_cast<float>(xs_max);
    g_ys_max = static_cast<float>(ys_max);
    g_zs_max = static_cast<float>(zs_max);
    g_iy_f = static_cast<float>(static_cast<int32_t>(iy_u));
    g_iz_f = static_cast<float>(static_cast<int32_t>(iz_u));
    union { uint32_t u; float f; } c;
    c.u = lim_bits;
    g_lim_f = c.f;
}

__attribute__((noinline)) void sfpu_pack_coords_face() {
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v_if (v < 0.0f) { v = 0.0f; } v_endif;
        v_if (v > g_xs_max) { v = g_xs_max; } v_endif;
        sfpi::vUInt pk = sfpi::float_to_int16(v, sfpi::RoundMode::NearestEven);

        v = sfpi::dst_reg[1 * S]; v = v + g_iy_f;
        v_if (v < 0.0f) { v = 0.0f; } v_endif;
        v_if (v > g_ys_max) { v = g_ys_max; } v_endif;
        pk |= (sfpi::float_to_int16(v, sfpi::RoundMode::NearestEven) << 10);

        v = sfpi::dst_reg[2 * S]; v = v + g_iz_f;
        v_if (v < 0.0f) { v = 0.0f; } v_endif;
        v_if (v > g_zs_max) { v = g_zs_max; } v_endif;
        pk |= (sfpi::float_to_int16(v, sfpi::RoundMode::NearestEven) << 20);

        v = sfpi::dst_reg[3 * S];
        v_if (v >= g_lim_f) { pk = sfpi::vUInt(0xffffffffu); } v_endif;
        sfpi::dst_reg[0] = pk;
        sfpi::dst_reg++;
    }
}

template <uint32_t P, uint32_t O>
inline void sfpu_unpack_lerp_u16_face() {
    constexpr uint32_t S = 32;
    const sfpi::vFloat bias = 32768.0f;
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
        sfpi::vFloat a = sfpi::int32_to_float(sfpi::vInt(ua), 0) - bias;
        sfpi::vFloat b = sfpi::int32_to_float(sfpi::vInt(ub), 0) - bias;
        sfpi::vFloat f = sfpi::dst_reg[2 * S];
        sfpi::vFloat diff = b - a;
        sfpi::vFloat prod = diff * f;
        sfpi::dst_reg[O * S] = prod;
        sfpi::dst_reg[O * S] = a + sfpi::dst_reg[O * S];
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
        sfpi::vFloat prod = diff * f;
        sfpi::dst_reg[O * S] = prod;
        sfpi::dst_reg[O * S] = a + sfpi::dst_reg[O * S];
        sfpi::dst_reg++;
    }
}

inline void sfpu_lerp_scale_face() {
    // dst[0]=y0, dst[1]=y1, dst[2]=fz, dst[3]=scale -> dst[0] = (y0 + fz*(y1-y0)) * scale
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[1 * S];
        sfpi::vFloat f = sfpi::dst_reg[2 * S];
        sfpi::vFloat sc = sfpi::dst_reg[3 * S];
        sfpi::vFloat diff = b - a;
        sfpi::vFloat prod = diff * f;
        sfpi::dst_reg[0] = prod;
        sfpi::vFloat v = a + sfpi::dst_reg[0];
        sfpi::dst_reg[0] = v * sc;
        sfpi::dst_reg++;
    }
}

inline void sfpu_friedel_neg_face() {
    // dst[0]=val, dst[1]=q (1.0f if Friedel-flipped else 0.0f) -> dst[0] = q ? -val : val
    constexpr uint32_t S = 32;
    const sfpi::vFloat v_zero = 0.0f;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat q = sfpi::dst_reg[1 * S];
        v_if (q != v_zero) { v = -v; } v_endif;
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

inline void sfpu_d2_exact_face() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat dr = sfpi::dst_reg[0] - sfpi::dst_reg[2 * S];
        sfpi::vFloat di = sfpi::dst_reg[1 * S] - sfpi::dst_reg[3 * S];
        sfpi::vFloat sr = dr * dr;
        sfpi::vFloat si = di * di;
        sfpi::dst_reg[0] = sr; sfpi::dst_reg[1 * S] = si;
        sfpi::dst_reg[0] = sfpi::dst_reg[0] + sfpi::dst_reg[1 * S];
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

ALWI void pack_coords_fused_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_pack_coords_face, 0, VectorMode::RC)));
}
template <uint32_t P, uint32_t O>
ALWI void unpack_lerp_u16_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_unpack_lerp_u16_face<P, O>, 0, VectorMode::RC)));
}
template <uint32_t A, uint32_t B, uint32_t F, uint32_t O>
ALWI void lerp_fused_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_lerp_exact_face<A, B, F, O>, 0, VectorMode::RC)));
}
ALWI void lerp_scale_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_lerp_scale_face, 0, VectorMode::RC)));
}
ALWI void friedel_neg_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_friedel_neg_face, 0, VectorMode::RC)));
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

inline void coords(uint32_t c0, bool own_xy) {
    if (own_xy) cb_wait_front(cb_xy, 2);
    cb_reserve_back(cb_p, 3);
    tile_regs_acquire();
    cp(cb_xy, 0, 0);
    cp(cb_c, c0 + 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 3, 0);
    cp(cb_xy, 1, 2);
    cp(cb_c, c0 + 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    cp(cb_xy, 0, 1);
    cp(cb_c, c0 + 2, 3);
    mul_binary_tile_init();
    mul_binary_tile(1, 3, 1);
    cp(cb_xy, 1, 2);
    cp(cb_c, c0 + 3, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_p);
    pack_tile(1, cb_p);
    tile_regs_release();

    tile_regs_acquire();
    cp(cb_xy, 0, 0);
    cp(cb_c, c0 + 4, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    cp(cb_xy, 1, 1);
    cp(cb_c, c0 + 5, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_p);
    tile_regs_release();
    cb_push_back(cb_p, 3);
    if (own_xy) cb_pop_front(cb_xy, 2);

    cb_wait_front(cb_p, 3);
    cb_reserve_back(cb_q, 1);
    cb_reserve_back(cb_qf, 1);
    cb_reserve_back(cb_y, 4);
    cb_reserve_back(cb_f, 3);
    cb_reserve_back(cb_i, 1);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_p);
    copy_tile(cb_p, 0, 0);
    copy_tile(cb_p, 0, 1);
    ltz_tile_init();
    ltz_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 2);
    add_binary_tile_init();
    add_binary_tile(2, 2, 2);
    sub_binary_tile_init();
    sub_binary_tile(1, 2, 3);
    sub_binary_tile(1, 2, 1);
    rounding_op_tile_init();
    floor_tile(3);
    sub_binary_tile_init();
    sub_binary_tile(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_q);
    pack_tile(0, cb_qf);
    pack_tile(1, cb_f);
    pack_tile(3, cb_y);
    tile_regs_release();
    cb_push_back(cb_q, 1);
    cb_wait_front(cb_q, 1);

    for (uint32_t a = 1; a < 3; ++a) {
        tile_regs_acquire();
        cp(cb_q, 0, 0);
        cp(cb_p, a, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 2);
        add_binary_tile_init();
        add_binary_tile(2, 2, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 3);
        sub_binary_tile(1, 2, 1);
        rounding_op_tile_init();
        floor_tile(3);
        sub_binary_tile_init();
        sub_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_f);
        pack_tile(3, cb_y);
        tile_regs_release();
    }
    cb_push_back(cb_y, 4);
    cb_wait_front(cb_y, 4);

    // Compute r2 = xp^2 + yp^2 + zp^2 into dst[3], copy floor(qx,qy,qz) into dst[0..2], pack uint32 coords to cb_i.
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_p);
    copy_tile(cb_p, 0, 3);
    copy_tile(cb_p, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(3, 1, 3);
    copy_tile(cb_p, 1, 1);
    copy_tile(cb_p, 1, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(3, 1, 3);
    copy_tile(cb_p, 2, 1);
    copy_tile(cb_p, 2, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(3, 1, 3);
    copy_tile_to_dst_init_short(cb_y);
    copy_tile(cb_y, 0, 0);
    copy_tile(cb_y, 1, 1);
    copy_tile(cb_y, 2, 2);
    pack_coords_fused_tile();
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_i);
    pack_tile(0, cb_i);
    pack_reconfig_data_format(cb_f);
    tile_regs_release();

    cb_pop_front(cb_y, 4);
    cb_pop_front(cb_p, 3);
    cb_pop_front(cb_q, 1);
    cb_push_back(cb_qf, 1);
    cb_push_back(cb_f, 3);
    cb_push_back(cb_i, 1);
}

inline void lerps(uint32_t cb_o) {
    cb_wait_front(cb_v, 8);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_f, 3);
    cb_wait_front(cb_qf, 1);
    cb_reserve_back(cb_o, 2);
    for (uint32_t P = 0; P < 2; ++P) {
        cb_reserve_back(cb_y, 2);
        for (uint32_t z = 0; z < 2; ++z) {
            const uint32_t base = 4 * z;
            tile_regs_acquire();
            copy_tile_to_dst_init_short_with_dt(cb_f, cb_v);
            copy_tile(cb_v, base + 0, 0);
            copy_tile(cb_v, base + 1, 1);
            copy_tile_to_dst_init_short_with_dt(cb_v, cb_f);
            copy_tile(cb_f, 0, 2);
            if (P == 0) unpack_lerp_u16_tile<0, 3>();
            else        unpack_lerp_u16_tile<1, 3>();
            copy_tile_to_dst_init_short_with_dt(cb_f, cb_v);
            copy_tile(cb_v, base + 2, 0);
            copy_tile(cb_v, base + 3, 1);
            if (P == 0) unpack_lerp_u16_tile<0, 1>();
            else        unpack_lerp_u16_tile<1, 1>();
            copy_tile_to_dst_init_short_with_dt(cb_v, cb_f);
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
        lerp_scale_tile();
        if (P == 1) {
            copy_tile_to_dst_init_short(cb_qf);
            copy_tile(cb_qf, 0, 1);
            friedel_neg_tile();
        }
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
    cb_pop_front(cb_qf, 1);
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
inline void d2(uint32_t T, uint32_t NG, uint32_t r_ni, bool first, bool last, bool own_a) {
    const uint32_t NA = 2 * T + 1;
    uint32_t ng_r = (r_ni + T - 1) / T;
    if (ng_r > NG) ng_r = NG;
    cb_wait_front(cb_b, 2);
    if (own_a) cb_wait_front(cb_a, NA);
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
            cb_wait_front(cb_c, 6 * OB);
            if (OB == 1) {
                if (AHEAD) coords(0, true);
                for (uint32_t ch = 0; ch < NC; ++ch) {
                    if (!AHEAD || ch + 1 < NC) coords(0, true);
                    lerps(T ? cb_b : cb_out);
                    if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, true);
                }
            } else {
                for (uint32_t ch = 0; ch < NC; ++ch) {
                    cb_wait_front(cb_xy, 2);
                    if (AHEAD) {
                        coords(0, false);
                        if (nb == 1) cb_pop_front(cb_xy, 2);
                        for (uint32_t b = 0; b < nb; ++b) {
                            if (b + 1 < nb) {
                                coords(6 * (b + 1), false);
                                if (b + 1 == nb - 1) cb_pop_front(cb_xy, 2);
                            }
                            lerps(T ? cb_b : cb_out);
                            if (b == 0 && NG) cb_wait_front(cb_a, NG * NA);
                            if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, false);
                        }
                    } else {
                        for (uint32_t b = 0; b < nb; ++b) {
                            coords(6 * b, false);
                            if (b + 1 == nb) cb_pop_front(cb_xy, 2);
                            lerps(T ? cb_b : cb_out);
                            if (b == 0 && NG) cb_wait_front(cb_a, NG * NA);
                            if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, false);
                        }
                    }
                    if (NG) cb_pop_front(cb_a, NG * NA);
                }
            }
            cb_pop_front(cb_c, 6 * OB);
        }
    }
}
