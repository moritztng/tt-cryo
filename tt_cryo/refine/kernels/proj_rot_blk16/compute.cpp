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

// 1: int8 x-pair corner table (4 corner tiles per pixel tile, bias 128); 0: int16 table (8 tiles, bias 32768).
constexpr uint32_t P8 = get_compile_time_arg_val(4);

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
    g_rot_base = 0u;
}

inline void load_rot_b(uint32_t b, bool sync_rot) {
    if (sync_rot) {
        ckernel::tensix_sync();
    }
    if (!g_rot_base) {
        auto* mb = reinterpret_cast<volatile mailboxes_t*>(MEM_MAILBOX_BASE);
        uint32_t rd = mb->launch_msg_rd_ptr;
        uint32_t base = mb->launch[rd].kernel_config.kernel_config_base[0];
        uint32_t off = mb->launch[rd].kernel_config.sem_offset[0];
        volatile uint32_t* sem_rot = reinterpret_cast<volatile uint32_t*>(base + off + 2u * 16u);
        uint32_t r = 0u;
        while ((r = *sem_rot) == 0u) {}
        asm volatile("fence" ::: "memory");
        g_rot_base = r;
    }
    const volatile float* rp = reinterpret_cast<const volatile float*>(g_rot_base + b * 64u);
    g_e0 = rp[0]; g_e1 = rp[1];
    g_e2 = rp[2]; g_e3 = rp[3];
    g_e4 = rp[4]; g_e5 = rp[5];
}

__attribute__((noinline)) void sfpu_coords_fused_face() {
    // Input:  dst[0]=x, dst[1]=y
    // Output: dst[0]=fx, dst[1]=fy, dst[2]=fz, dst[3]=packed u32 (of | bx<<7 | by<<14 | bz<<21 | neg<<30 | oob<<31)
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat y = sfpi::dst_reg[1 * S];
        sfpi::vFloat px = x * g_e0 + y * g_e1;
        sfpi::vFloat py = x * g_e2 + y * g_e3;
        sfpi::vFloat pz = x * g_e4 + y * g_e5;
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
            sfpi::dst_reg[0] = v - fx;
            sfpi::vUInt ux = sfpi::vUInt(ix);
            of = ux & 3u;
            pk |= (ux >> 2) << 7;
        }
        {
            sfpi::vFloat v = py + g_iy_f;
            v_if (v < 0.0f) { v = 0.0f; } v_endif;
            v_if (v > g_ys_max) { v = g_ys_max; } v_endif;
            sfpi::vInt iy = sfpi::float_to_int16(v, sfpi::RoundMode::NearestEven);
            sfpi::vFloat fy_i = sfpi::int32_to_float(iy, 0);
            v_if (fy_i > v) {
                fy_i = fy_i - 1.0f;
                iy = iy - 1;
            } v_endif;
            sfpi::dst_reg[1 * S] = v - fy_i;
            sfpi::vUInt uy = sfpi::vUInt(iy);
            sfpi::vUInt dy = uy & 3u;
            if constexpr (P8) { of += dy << 2; } else { of += (dy << 2) + dy; }
            pk |= (uy >> 2) << 14;
        }
        {
            sfpi::vFloat v = pz + g_iz_f;
            v_if (v < 0.0f) { v = 0.0f; } v_endif;
            v_if (v > g_zs_max) { v = g_zs_max; } v_endif;
            sfpi::vInt iz = sfpi::float_to_int16(v, sfpi::RoundMode::NearestEven);
            sfpi::vFloat fz_i = sfpi::int32_to_float(iz, 0);
            v_if (fz_i > v) {
                fz_i = fz_i - 1.0f;
                iz = iz - 1;
            } v_endif;
            sfpi::dst_reg[2 * S] = v - fz_i;
            sfpi::vUInt uz = sfpi::vUInt(iz);
            sfpi::vUInt dz = uz & 3u;
            if constexpr (P8) { of += (dz << 4) + (dz << 2); } else { of += (dz << 4) + (dz << 3) + dz; }
            pk |= (uz >> 2) << 21;
        }
        sfpi::dst_reg[3 * S] = pk | of;
        sfpi::dst_reg++;
    }
}

template <uint32_t OR, uint32_t OI>
__attribute__((noinline)) void sfpu_unpack_lerp_both_face() {
    // dst[0]=va, dst[1]=vb, dst[2]=fx -> dst[OR]=re_x, dst[OI]=im_x
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vUInt ua = sfpi::dst_reg[0];
        sfpi::vUInt ub = sfpi::dst_reg[1 * S];
        sfpi::vFloat fx = sfpi::dst_reg[2 * S];
        {
            sfpi::vFloat a = sfpi::int32_to_float(sfpi::vInt(ua & 0xffffu), 0);
            sfpi::vFloat b = sfpi::int32_to_float(sfpi::vInt(ub & 0xffffu), 0);
            sfpi::dst_reg[OR * S] = (b - a) * fx + a;
        }
        {
            sfpi::vFloat a = sfpi::int32_to_float(sfpi::vInt(ua >> 16), 0);
            sfpi::vFloat b = sfpi::int32_to_float(sfpi::vInt(ub >> 16), 0);
            sfpi::dst_reg[OI * S] = (b - a) * fx + a;
        }
        sfpi::dst_reg++;
    }
}

template <uint32_t OR, uint32_t OI>
__attribute__((noinline)) void sfpu_unpack_lerp_y_both_face() {
    // dst[0]=va, dst[1]=vb, dst[2]=fx, dst[3]=fy, dst[OR]=re_x0, dst[OI]=im_x0 -> dst[OR]=re_y, dst[OI]=im_y
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vUInt ua = sfpi::dst_reg[0];
        sfpi::vUInt ub = sfpi::dst_reg[1 * S];
        sfpi::vFloat fx = sfpi::dst_reg[2 * S];
        sfpi::vFloat fy = sfpi::dst_reg[3 * S];
        {
            sfpi::vFloat a = sfpi::int32_to_float(sfpi::vInt(ua & 0xffffu), 0);
            sfpi::vFloat b = sfpi::int32_to_float(sfpi::vInt(ub & 0xffffu), 0);
            sfpi::vFloat x1 = (b - a) * fx + a;
            sfpi::vFloat x0 = sfpi::dst_reg[OR * S];
            sfpi::dst_reg[OR * S] = (x1 - x0) * fy + x0;
        }
        {
            sfpi::vFloat a = sfpi::int32_to_float(sfpi::vInt(ua >> 16), 0);
            sfpi::vFloat b = sfpi::int32_to_float(sfpi::vInt(ub >> 16), 0);
            sfpi::vFloat x1 = (b - a) * fx + a;
            sfpi::vFloat x0 = sfpi::dst_reg[OI * S];
            sfpi::dst_reg[OI * S] = (x1 - x0) * fy + x0;
        }
        sfpi::dst_reg++;
    }
}

template <uint32_t OR, uint32_t OI, bool Y>
__attribute__((noinline)) void sfpu_unpack_lerp_pair_face() {
    // P8: dst[0] = x-pair word (re_x0 | im_x0 << 8 | re_x1 << 16 | im_x1 << 24), dst[2]=fx, dst[3]=fy.
    // !Y: dst[OR], dst[OI] = x-lerp. Y: dst[OR], dst[OI] = y-lerp of the stored x-lerp and this one.
    constexpr uint32_t S = 32;
    for (int d = 0; d < 8; ++d) {
        sfpi::vUInt u = sfpi::dst_reg[0];
        sfpi::vFloat fx = sfpi::dst_reg[2 * S];
        sfpi::vFloat re0 = sfpi::int32_to_float(sfpi::vInt(u & 0xffu), 0);
        sfpi::vFloat re1 = sfpi::int32_to_float(sfpi::vInt((u >> 16) & 0xffu), 0);
        sfpi::vFloat im0 = sfpi::int32_to_float(sfpi::vInt((u >> 8) & 0xffu), 0);
        sfpi::vFloat im1 = sfpi::int32_to_float(sfpi::vInt(u >> 24), 0);
        sfpi::vFloat re = (re1 - re0) * fx + re0;
        sfpi::vFloat im = (im1 - im0) * fx + im0;
        if constexpr (Y) {
            sfpi::vFloat fy = sfpi::dst_reg[3 * S];
            sfpi::vFloat r0 = sfpi::dst_reg[OR * S];
            sfpi::vFloat i0 = sfpi::dst_reg[OI * S];
            re = (re - r0) * fy + r0;
            im = (im - i0) * fy + i0;
        }
        sfpi::dst_reg[OR * S] = re;
        sfpi::dst_reg[OI * S] = im;
        sfpi::dst_reg++;
    }
}

__attribute__((noinline)) void sfpu_lerp_z_scale_both_face() {
    // dst[4]=re_y0, dst[5]=im_y0, dst[6]=re_y1, dst[7]=im_y1, dst[2]=fz, dst[3]=sc -> dst[0]=re_out, dst[1]=im_out
    constexpr uint32_t S = 32;
    const sfpi::vFloat bias = P8 ? 128.0f : 32768.0f;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat fz = sfpi::dst_reg[2 * S];
        sfpi::vFloat sc = sfpi::dst_reg[3 * S];
        {
            sfpi::vFloat y0 = sfpi::dst_reg[4 * S];
            sfpi::vFloat y1 = sfpi::dst_reg[6 * S];
            sfpi::vFloat v = ((y1 - y0) * fz + y0) - bias;
            sfpi::dst_reg[0] = v * sfpi::abs(sc);
        }
        {
            sfpi::vFloat y0 = sfpi::dst_reg[5 * S];
            sfpi::vFloat y1 = sfpi::dst_reg[7 * S];
            sfpi::vFloat v = ((y1 - y0) * fz + y0) - bias;
            sfpi::dst_reg[1 * S] = v * sc;
        }
        sfpi::dst_reg++;
    }
}

template <uint32_t K, bool ACC>
__attribute__((noinline)) void sfpu_d2_batched_face() {
    // Disjoint DST slots to avoid UnpackToDestFp32 vs SFPU WAR hazards on shared slots:
    // dst[6]=gb_re, dst[7]=gb_im; K==0: a=(2,3)->dst[0]; K==1: a=(4,5)->dst[1].
    constexpr uint32_t S = 32;
    constexpr uint32_t AR = 2 + 2 * K;
    constexpr uint32_t AI = 3 + 2 * K;
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat dr = sfpi::dst_reg[6 * S] - sfpi::dst_reg[AR * S];
        sfpi::vFloat di = sfpi::dst_reg[7 * S] - sfpi::dst_reg[AI * S];
        sfpi::vFloat d2v = dr * dr + di * di;
        if constexpr (ACC) {
            sfpi::dst_reg[K * S] = sfpi::dst_reg[K * S] + d2v;
        } else {
            sfpi::dst_reg[K * S] = d2v;
        }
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

ALWI void coords_rot_fused_tile(uint32_t b, bool sync_rot) {
    MATH((load_rot_b(b, sync_rot)));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_coords_fused_face, 0, VectorMode::RC)));
}
template <uint32_t OR, uint32_t OI>
ALWI void unpack_lerp_both_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_unpack_lerp_both_face<OR, OI>, 0, VectorMode::RC)));
}
template <uint32_t OR, uint32_t OI>
ALWI void unpack_lerp_y_both_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_unpack_lerp_y_both_face<OR, OI>, 0, VectorMode::RC)));
}
template <uint32_t OR, uint32_t OI, bool Y>
ALWI void unpack_lerp_pair_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_unpack_lerp_pair_face<OR, OI, Y>, 0, VectorMode::RC)));
}
ALWI void lerp_z_scale_both_tile() {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_lerp_z_scale_both_face, 0, VectorMode::RC)));
}
template <bool ACC>
ALWI void d2_batched_tile(uint32_t k) {
    if (k == 0)      MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_d2_batched_face<0, ACC>, 0, VectorMode::RC)));
    else             MATH((_llk_math_eltwise_unary_sfpu_params_<false>(sfpu_d2_batched_face<1, ACC>, 0, VectorMode::RC)));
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

inline void coords(uint32_t b, bool own_xy, bool sync_rot = false) {
    if (own_xy) cb_wait_front(cb_xy, 2);
    cb_reserve_back(cb_f, 3);
    cb_reserve_back(cb_i, 1);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_xy);
    copy_tile(cb_xy, 0, 0);
    copy_tile(cb_xy, 1, 1);
    coords_rot_fused_tile(b, sync_rot);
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
    cb_wait_front(cb_v, P8 ? 4 : 8);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_f, 3);
    cb_reserve_back(cb_o, 2);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_v);
    copy_tile(cb_f, 0, 2);
    copy_tile(cb_f, 1, 3);
    if constexpr (P8) {
        copy_tile(cb_v, 0, 0);
        unpack_lerp_pair_tile<4, 5, false>();
        copy_tile(cb_v, 1, 0);
        unpack_lerp_pair_tile<4, 5, true>();
        copy_tile(cb_v, 2, 0);
        unpack_lerp_pair_tile<6, 7, false>();
        copy_tile(cb_v, 3, 0);
        unpack_lerp_pair_tile<6, 7, true>();
    } else {
        copy_tile(cb_v, 0, 0);
        copy_tile(cb_v, 1, 1);
        unpack_lerp_both_tile<4, 5>();
        copy_tile(cb_v, 2, 0);
        copy_tile(cb_v, 3, 1);
        unpack_lerp_y_both_tile<4, 5>();
        copy_tile(cb_v, 4, 0);
        copy_tile(cb_v, 5, 1);
        unpack_lerp_both_tile<6, 7>();
        copy_tile(cb_v, 6, 0);
        copy_tile(cb_v, 7, 1);
        unpack_lerp_y_both_tile<6, 7>();
    }
    copy_tile(cb_f, 2, 2);
    copy_tile(cb_sc, 0, 3);
    lerp_z_scale_both_tile();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_o);
    pack_tile(1, cb_o);
    tile_regs_release();
    cb_push_back(cb_o, 2);
    cb_pop_front(cb_v, P8 ? 4 : 8);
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
inline void d2(uint32_t T, uint32_t NG, uint32_t r_ni, bool first, bool last, bool own_a, bool wait_a_grp,
               uint32_t acc_cap, uint32_t out_cap, uint32_t& acc_rd, uint32_t& acc_wr, uint32_t& out_wr) {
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
    uint32_t& o_wr = last ? out_wr : acc_wr;
    const uint32_t o_cap = last ? out_cap : acc_cap;
    uint32_t emitted = 0;
    copy_tile_to_dst_init_short(cb_gb);
    for (uint32_t g = 0; g < ng_r; ++g) {
        const uint32_t rem = r_ni - g * T;
        const uint32_t tg = rem < T ? rem : T;
        if (own_a) cb_wait_front(cb_a, NA);
        else if (wait_a_grp && g > 0) cb_wait_front(cb_a, (g + 1) * NA);
        const uint32_t a_off = own_a ? 0 : g * NA;
        uint32_t t = 0;
        while (t < tg) {
            uint32_t K = (tg - t >= 2) ? 2 : 1;
            if (K == 2) {
                if (!first && acc_rd + 2 > acc_cap) K = 1;
                if (o_wr + 2 > o_cap) K = 1;
                if constexpr (FOLD4) {
                    if (last && emitted + 2 > 8) K = 1;
                }
            }
            if (!first) cb_wait_front(cb_acc, K);
            cb_reserve_back(cb_o, K);
            tile_regs_acquire();
            copy_tile(cb_gb, 0, 6);
            copy_tile(cb_gb, 1, 7);
            copy_tile(cb_a, a_off + 1 + 2 * t, 2);
            copy_tile(cb_a, a_off + 2 + 2 * t, 3);
            if (K == 2) {
                copy_tile(cb_a, a_off + 3 + 2 * t, 4);
                copy_tile(cb_a, a_off + 4 + 2 * t, 5);
                if (!first) {
                    copy_tile(cb_acc, 0, 0);
                    copy_tile(cb_acc, 1, 1);
                    d2_batched_tile<true>(0);
                    d2_batched_tile<true>(1);
                } else {
                    d2_batched_tile<false>(0);
                    d2_batched_tile<false>(1);
                }
            } else {
                if (!first) {
                    copy_tile(cb_acc, 0, 0);
                    d2_batched_tile<true>(0);
                } else {
                    d2_batched_tile<false>(0);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_o);
            if (K == 2) pack_tile(1, cb_o);
            tile_regs_release();
            cb_push_back(cb_o, K);
            o_wr += K;
            if (o_wr >= o_cap) o_wr -= o_cap;
            if (!first) {
                cb_pop_front(cb_acc, K);
                acc_rd += K;
                if (acc_rd >= acc_cap) acc_rd -= acc_cap;
            }
            t += K;
            if constexpr (FOLD4) {
                if (last) {
                    emitted += K;
                    if (emitted == 8 || (g + 1 == ng_r && t == tg)) {
                        fold_group_l1();
                        copy_tile_to_dst_init_short(cb_gb);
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
    const uint32_t acc_cap = (OB > 1) ? ((OB * NG + 1) * T) : (((NG + 1 > 2) ? (NG + 1) : 2) * T);
    const uint32_t out_cap = FOLD4 ? 8u : (2u * T);
    uint32_t acc_rd = 0, acc_wr = 0, out_wr = 0;
    binary_op_init_common(cb_xy, cb_c, cb_out);
    for (uint32_t r = 0; r < n_runs; ++r) {
        const uint32_t rlen = get_arg_val<uint32_t>(8 + r);
        const uint32_t r_ni = DIRECT ? get_arg_val<uint32_t>(16 + r) : 0;
        for (uint32_t off = 0; off < rlen; off += OB) {
            const uint32_t nb = (rlen - off < OB) ? (rlen - off) : OB;
            cb_wait_front(cb_c, OB);
            if (OB == 1) {
                if (AHEAD) coords(0, true, true);
                for (uint32_t ch = 0; ch < NC; ++ch) {
                    if (!AHEAD || ch + 1 < NC) coords(0, true, !AHEAD && ch == 0);
                    lerps(T ? cb_b : cb_out);
                    if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, true, false,
                                     acc_cap, out_cap, acc_rd, acc_wr, out_wr);
                }
            } else {
                if (AHEAD) {
                    cb_wait_front(cb_xy, 2);
                    coords(0, false, true);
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
                            if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, false, b == 0 && NG,
                                             acc_cap, out_cap, acc_rd, acc_wr, out_wr);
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
                            coords(b, false, ch == 0 && b == 0);
                            if (b + 1 == nb) cb_pop_front(cb_xy, 2);
                            lerps(T ? cb_b : cb_out);
                            if (T) d2<FOLD4>(T, NG, r_ni, ch == 0, ch + 1 == NC, false, b == 0 && NG,
                                             acc_cap, out_cap, acc_rd, acc_wr, out_wr);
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
