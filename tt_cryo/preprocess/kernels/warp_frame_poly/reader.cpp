// Polynomial 2D bilinear frame warp reader (bf16 ROW_MAJOR (H,W) -> 6 bf16 TILE CBs for FPU/SFPU blend).
// Pure 32-bit fixed-point Q15.16 coordinates + 16-row L1 row cache + row-hoisted fast path + unrolled 32-bit loads.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void build_q10_bf16_lut(uint16_t* lut) {
    lut[0] = 0u;
    for (uint32_t i = 1u; i < 1024u; ++i) {
        const uint32_t b = 31u - (uint32_t)__builtin_clz(i);
        const uint32_t mant = (i << (23u - b)) & 0x7FFFFFu;
        const uint32_t f32 = ((117u + b) << 23u) | mant;
        const uint32_t lsb = (f32 >> 16u) & 1u;
        lut[i] = (uint16_t)((f32 + 0x7FFFu + lsb) >> 16u);
    }
}

static FORCE_INLINE void load_pair_16(const uint16_t* __restrict__ src, uint32_t* __restrict__ dst0, uint32_t* __restrict__ dst1) {
    if ((reinterpret_cast<uintptr_t>(src) & 2u) == 0u) {
        const uint32_t* __restrict__ s32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t c0 = s32[0], c1 = s32[1], c2 = s32[2], c3 = s32[3];
        uint32_t c4 = s32[4], c5 = s32[5], c6 = s32[6], c7 = s32[7], c8 = s32[8];
        dst0[0] = c0; dst1[0] = (c0 >> 16) | (c1 << 16);
        dst0[1] = c1; dst1[1] = (c1 >> 16) | (c2 << 16);
        dst0[2] = c2; dst1[2] = (c2 >> 16) | (c3 << 16);
        dst0[3] = c3; dst1[3] = (c3 >> 16) | (c4 << 16);
        dst0[4] = c4; dst1[4] = (c4 >> 16) | (c5 << 16);
        dst0[5] = c5; dst1[5] = (c5 >> 16) | (c6 << 16);
        dst0[6] = c6; dst1[6] = (c6 >> 16) | (c7 << 16);
        dst0[7] = c7; dst1[7] = (c7 >> 16) | (c8 << 16);
    } else {
        const uint32_t* __restrict__ s32 = reinterpret_cast<const uint32_t*>(src + 1u);
        uint32_t prev = (uint32_t)src[0];
        uint32_t c0 = s32[0], c1 = s32[1], c2 = s32[2], c3 = s32[3];
        uint32_t c4 = s32[4], c5 = s32[5], c6 = s32[6], c7 = s32[7];
        dst0[0] = prev | (c0 << 16);        dst1[0] = c0;
        dst0[1] = (c0 >> 16) | (c1 << 16);  dst1[1] = c1;
        dst0[2] = (c1 >> 16) | (c2 << 16);  dst1[2] = c2;
        dst0[3] = (c2 >> 16) | (c3 << 16);  dst1[3] = c3;
        dst0[4] = (c3 >> 16) | (c4 << 16);  dst1[4] = c4;
        dst0[5] = (c4 >> 16) | (c5 << 16);  dst1[5] = c5;
        dst0[6] = (c5 >> 16) | (c6 << 16);  dst1[6] = c6;
        dst0[7] = (c6 >> 16) | (c7 << 16);  dst1[7] = c7;
    }
}

static FORCE_INLINE void fill_8(uint32_t* __restrict__ dst, uint32_t val) {
    dst[0] = val; dst[1] = val; dst[2] = val; dst[3] = val;
    dst[4] = val; dst[5] = val; dst[6] = val; dst[7] = val;
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t W1 = get_compile_time_arg_val(2);
    constexpr uint32_t W2 = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();

    constexpr uint32_t WT1 = W1 >> 5;
    constexpr uint32_t WT2 = W2 >> 5;
    constexpr uint32_t ROW_BYTES = W * 2u;
    constexpr uint32_t CACHE_SLOTS = 16u;
    constexpr uint32_t CACHE_MASK = CACHE_SLOTS - 1u;
    constexpr int32_t HALF_H = (int32_t)(H >> 1);
    constexpr int32_t HALF_W = (int32_t)(W >> 1);
    constexpr int32_t MAX_X_Q16 = (int32_t)(W - 1u) << 16;
    constexpr int32_t MAX_Y_Q16 = (int32_t)(H - 1u) << 16;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const int32_t a0_q16 = (int32_t)get_common_arg_val<uint32_t>(1);
    const int32_t a1_q20 = (int32_t)get_common_arg_val<uint32_t>(2);
    const int32_t a2_q20 = (int32_t)get_common_arg_val<uint32_t>(3);
    const int32_t a3_q30 = (int32_t)get_common_arg_val<uint32_t>(4);
    const int32_t a4_q30 = (int32_t)get_common_arg_val<uint32_t>(5);
    const int32_t a5_q30 = (int32_t)get_common_arg_val<uint32_t>(6);
    const int32_t b0_q16 = (int32_t)get_common_arg_val<uint32_t>(7);
    const int32_t b1_q20 = (int32_t)get_common_arg_val<uint32_t>(8);
    const int32_t b2_q20 = (int32_t)get_common_arg_val<uint32_t>(9);
    const int32_t b3_q30 = (int32_t)get_common_arg_val<uint32_t>(10);
    const int32_t b4_q30 = (int32_t)get_common_arg_val<uint32_t>(11);
    const int32_t b5_q30 = (int32_t)get_common_arg_val<uint32_t>(12);

    const uint32_t y_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0u) return;

    const auto s_in = TensorAccessor(src_args, src_addr, ROW_BYTES);

    cb_reserve_back(6, 1);
    uint16_t* const lut = reinterpret_cast<uint16_t*>(get_write_ptr(6));
    build_q10_bf16_lut(lut);

    cb_reserve_back(7, CACHE_SLOTS);
    const uint32_t cache_base = get_write_ptr(7);
    int32_t cache_tag[CACHE_SLOTS];
    for (uint32_t i = 0u; i < CACHE_SLOTS; ++i) cache_tag[i] = -1;

    int32_t last_y0 = -1;
    const uint16_t* last_r0 = nullptr;
    const uint16_t* last_r1 = nullptr;

    auto get_row_pair = [&](uint32_t y0, const uint16_t*& out_r0, const uint16_t*& out_r1) {
        if ((int32_t)y0 == last_y0) {
            out_r0 = last_r0;
            out_r1 = last_r1;
            return;
        }
        const uint32_t y1 = (y0 + 1u < H) ? (y0 + 1u) : (H - 1u);
        const uint32_t s0 = y0 & CACHE_MASK;
        const uint32_t s1 = y1 & CACHE_MASK;
        const uint32_t a0 = cache_base + s0 * ROW_BYTES;
        const uint32_t a1 = cache_base + s1 * ROW_BYTES;
        bool issued = false;
        if (cache_tag[s0] != (int32_t)y0) {
            noc_async_read_page(y0, s_in, a0);
            cache_tag[s0] = (int32_t)y0;
            issued = true;
        }
        if (y1 != y0 && cache_tag[s1] != (int32_t)y1) {
            noc_async_read_page(y1, s_in, a1);
            cache_tag[s1] = (int32_t)y1;
            issued = true;
        }
        if (issued) {
            noc_async_read_barrier();
        }
        last_y0 = (int32_t)y0;
        last_r0 = reinterpret_cast<const uint16_t*>(a0);
        last_r1 = (y1 == y0) ? last_r0 : reinterpret_cast<const uint16_t*>(a1);
        out_r0 = last_r0;
        out_r1 = last_r1;
    };

    for (uint32_t ry = 0u; ry < n_rows; ++ry) {
        const uint32_t y = y_start + ry;
        const int32_t v = (int32_t)y - HALF_H;
        const int32_t vv_s8 = (v * v) >> 8;
        const int32_t row_ax_q16 = a0_q16 + ((a2_q20 * v) >> 4) + ((a5_q30 * vv_s8) >> 6);
        const int32_t row_bx_q20 = a1_q20 + ((a4_q30 * v) >> 10);
        const int32_t row_ay_q16 = b0_q16 + ((b2_q20 * v) >> 4) + ((b5_q30 * vv_s8) >> 6);
        const int32_t row_by_q20 = b1_q20 + ((b4_q30 * v) >> 10);

        // Pre-check row-level constant y0 and linear slope bounds for ultra-fast inner loop
        const int32_t u_l = -HALF_W;
        const int32_t u_r = (int32_t)(W - 1u) - HALF_W;
        const int32_t sy_l = ((int32_t)y << 16) - (row_ay_q16 + ((row_by_q20 * u_l) >> 4) + ((b3_q30 * ((u_l * u_l) >> 8)) >> 6));
        const int32_t sy_m = ((int32_t)y << 16) - row_ay_q16;
        const int32_t sy_r = ((int32_t)y << 16) - (row_ay_q16 + ((row_by_q20 * u_r) >> 4) + ((b3_q30 * ((u_r * u_r) >> 8)) >> 6));
        const bool row_const_y0 = (sy_l >= 0 && sy_l <= MAX_Y_Q16 && sy_m >= 0 && sy_m <= MAX_Y_Q16 && sy_r >= 0 && sy_r <= MAX_Y_Q16 &&
                                   ((sy_l >> 16) == (sy_m >> 16)) && ((sy_l >> 16) == (sy_r >> 16)));
        const uint16_t* row_r0 = nullptr;
        const uint16_t* row_r1 = nullptr;
        if (row_const_y0) {
            get_row_pair((uint32_t)(sy_l >> 16), row_r0, row_r1);
        }

        // Precompute constant step for 16-px segment when quadratic terms are tiny
        const int32_t step_sx_mid = (1 << 16) - (row_bx_q20 >> 4);
        const int32_t step_sy_mid = -(row_by_q20 >> 4);

        for (uint32_t tr = 0u; tr < WT1; ++tr) {
            for (uint32_t tc = 0u; tc < WT2; ++tc) {
                cb_reserve_back(0, 1);
                cb_reserve_back(1, 1);
                cb_reserve_back(2, 1);
                cb_reserve_back(3, 1);
                cb_reserve_back(4, 1);
                cb_reserve_back(5, 1);

                uint32_t* const t00 = reinterpret_cast<uint32_t*>(get_write_ptr(0));
                uint32_t* const t01 = reinterpret_cast<uint32_t*>(get_write_ptr(1));
                uint32_t* const t10 = reinterpret_cast<uint32_t*>(get_write_ptr(2));
                uint32_t* const t11 = reinterpret_cast<uint32_t*>(get_write_ptr(3));
                uint32_t* const tfx = reinterpret_cast<uint32_t*>(get_write_ptr(4));
                uint32_t* const tfy = reinterpret_cast<uint32_t*>(get_write_ptr(5));

                for (uint32_t face = 0u; face < 4u; ++face) {
                    const uint32_t f_r = face >> 1;
                    const uint32_t f_c = face & 1u;
                    const uint32_t r_base = (tr << 5) + (f_r << 4);
                    const uint32_t c_base = (tc << 5) + (f_c << 4);
                    const uint32_t f_off32 = face << 7;

                    uint32_t x_base = r_base * W2 + c_base;
                    for (uint32_t rf = 0u; rf < 16u; ++rf, x_base += W2) {
                        const int32_t u0 = (int32_t)x_base - HALF_W;
                        const int32_t uu_s8 = (u0 * u0) >> 8;
                        const int32_t dx0_q16 = row_ax_q16 + ((row_bx_q20 * u0) >> 4) + ((a3_q30 * uu_s8) >> 6);
                        const int32_t dy0_q16 = row_ay_q16 + ((row_by_q20 * u0) >> 4) + ((b3_q30 * uu_s8) >> 6);
                        int32_t sx = ((int32_t)x_base << 16) - dx0_q16;
                        int32_t sy = ((int32_t)y << 16) - dy0_q16;
                        const int32_t step_sx = step_sx_mid - ((a3_q30 * (2 * u0 + 15)) >> 14);
                        const int32_t step_sy = step_sy_mid - ((b3_q30 * (2 * u0 + 15)) >> 14);

                        const uint32_t out_off32 = f_off32 + (rf << 3);
                        uint32_t* const p00 = t00 + out_off32;
                        uint32_t* const p01 = t01 + out_off32;
                        uint32_t* const p10 = t10 + out_off32;
                        uint32_t* const p11 = t11 + out_off32;
                        uint32_t* const pfx = tfx + out_off32;
                        uint32_t* const pfy = tfy + out_off32;

                        const int32_t sx_end = sx + 15 * step_sx;
                        const int32_t sy_end = sy + 15 * step_sy;
                        const bool x_in = (sx >= 0 && sx < MAX_X_Q16 && sx_end >= 0 && sx_end < MAX_X_Q16);

                        if (row_const_y0 && x_in) {
                            const uint32_t x0_start = (uint32_t)(sx >> 16);
                            if (x0_start + 15u == (uint32_t)(sx_end >> 16)) {
                                load_pair_16(row_r0 + x0_start, p00, p01);
                                load_pair_16(row_r1 + x0_start, p10, p11);

                                if (((sx >> 9) & 127u) == ((sx_end >> 9) & 127u)) {
                                    const uint32_t fxa0 = (uint32_t)lut[((sx + 8 * step_sx) >> 6) & 1023u];
                                    fill_8(pfx, fxa0 | (fxa0 << 16));
                                } else {
                                    int32_t tx = sx;
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        const uint32_t fa = lut[(tx >> 6) & 1023u];
                                        tx += step_sx;
                                        const uint32_t fb = lut[(tx >> 6) & 1023u];
                                        tx += step_sx;
                                        pfx[k] = fa | (fb << 16);
                                    }
                                }
                                if (((sy >> 9) & 127u) == ((sy_end >> 9) & 127u)) {
                                    const uint32_t fya0 = (uint32_t)lut[((sy + 8 * step_sy) >> 6) & 1023u];
                                    fill_8(pfy, fya0 | (fya0 << 16));
                                } else {
                                    int32_t ty = sy;
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        const uint32_t fa = lut[(ty >> 6) & 1023u];
                                        ty += step_sy;
                                        const uint32_t fb = lut[(ty >> 6) & 1023u];
                                        ty += step_sy;
                                        pfy[k] = fa | (fb << 16);
                                    }
                                }
                            } else {
                                for (uint32_t k = 0u; k < 8u; ++k) {
                                    const uint32_t xa = (uint32_t)(sx >> 16);
                                    const uint32_t fxa = lut[(sx >> 6) & 1023u];
                                    const uint32_t fya = lut[(sy >> 6) & 1023u];
                                    sx += step_sx;
                                    sy += step_sy;
                                    const uint32_t xb = (uint32_t)(sx >> 16);
                                    const uint32_t fxb = lut[(sx >> 6) & 1023u];
                                    const uint32_t fyb = lut[(sy >> 6) & 1023u];
                                    sx += step_sx;
                                    sy += step_sy;

                                    p00[k] = (uint32_t)row_r0[xa] | ((uint32_t)row_r0[xb] << 16);
                                    p01[k] = (uint32_t)row_r0[xa + 1u] | ((uint32_t)row_r0[xb + 1u] << 16);
                                    p10[k] = (uint32_t)row_r1[xa] | ((uint32_t)row_r1[xb] << 16);
                                    p11[k] = (uint32_t)row_r1[xa + 1u] | ((uint32_t)row_r1[xb + 1u] << 16);
                                    pfx[k] = fxa | (fxb << 16);
                                    pfy[k] = fya | (fyb << 16);
                                }
                            }
                        } else if (x_in && sy >= 0 && sy <= MAX_Y_Q16 && sy_end >= 0 && sy_end <= MAX_Y_Q16 && ((sy >> 16) == (sy_end >> 16))) {
                            const uint32_t y0 = (uint32_t)(sy >> 16);
                            const uint16_t* r0;
                            const uint16_t* r1;
                            get_row_pair(y0, r0, r1);
                            const uint32_t x0_start = (uint32_t)(sx >> 16);
                            if (x0_start + 15u == (uint32_t)(sx_end >> 16)) {
                                load_pair_16(r0 + x0_start, p00, p01);
                                load_pair_16(r1 + x0_start, p10, p11);
                                if (((sx >> 9) & 127u) == ((sx_end >> 9) & 127u)) {
                                    const uint32_t fxa0 = (uint32_t)lut[((sx + 8 * step_sx) >> 6) & 1023u];
                                    fill_8(pfx, fxa0 | (fxa0 << 16));
                                } else {
                                    int32_t tx = sx;
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        const uint32_t fa = lut[(tx >> 6) & 1023u];
                                        tx += step_sx;
                                        const uint32_t fb = lut[(tx >> 6) & 1023u];
                                        tx += step_sx;
                                        pfx[k] = fa | (fb << 16);
                                    }
                                }
                                if (((sy >> 9) & 127u) == ((sy_end >> 9) & 127u)) {
                                    const uint32_t fya0 = (uint32_t)lut[((sy + 8 * step_sy) >> 6) & 1023u];
                                    fill_8(pfy, fya0 | (fya0 << 16));
                                } else {
                                    int32_t ty = sy;
                                    for (uint32_t k = 0u; k < 8u; ++k) {
                                        const uint32_t fa = lut[(ty >> 6) & 1023u];
                                        ty += step_sy;
                                        const uint32_t fb = lut[(ty >> 6) & 1023u];
                                        ty += step_sy;
                                        pfy[k] = fa | (fb << 16);
                                    }
                                }
                            } else {
                                for (uint32_t k = 0u; k < 8u; ++k) {
                                    const uint32_t xa = (uint32_t)(sx >> 16);
                                    const uint32_t fxa = lut[(sx >> 6) & 1023u];
                                    const uint32_t fya = lut[(sy >> 6) & 1023u];
                                    sx += step_sx;
                                    sy += step_sy;
                                    const uint32_t xb = (uint32_t)(sx >> 16);
                                    const uint32_t fxb = lut[(sx >> 6) & 1023u];
                                    const uint32_t fyb = lut[(sy >> 6) & 1023u];
                                    sx += step_sx;
                                    sy += step_sy;

                                    p00[k] = (uint32_t)r0[xa] | ((uint32_t)r0[xb] << 16);
                                    p01[k] = (uint32_t)r0[xa + 1u] | ((uint32_t)r0[xb + 1u] << 16);
                                    p10[k] = (uint32_t)r1[xa] | ((uint32_t)r1[xb] << 16);
                                    p11[k] = (uint32_t)r1[xa + 1u] | ((uint32_t)r1[xb + 1u] << 16);
                                    pfx[k] = fxa | (fxb << 16);
                                    pfy[k] = fya | (fyb << 16);
                                }
                            }
                        } else {
                            uint16_t* const q00 = reinterpret_cast<uint16_t*>(p00);
                            uint16_t* const q01 = reinterpret_cast<uint16_t*>(p01);
                            uint16_t* const q10 = reinterpret_cast<uint16_t*>(p10);
                            uint16_t* const q11 = reinterpret_cast<uint16_t*>(p11);
                            uint16_t* const qfx = reinterpret_cast<uint16_t*>(pfx);
                            uint16_t* const qfy = reinterpret_cast<uint16_t*>(pfy);
                            for (uint32_t k = 0u; k < 16u; ++k) {
                                int32_t csx = sx;
                                if (csx < 0) csx = 0;
                                else if (csx > MAX_X_Q16) csx = MAX_X_Q16;
                                int32_t csy = sy;
                                if (csy < 0) csy = 0;
                                else if (csy > MAX_Y_Q16) csy = MAX_Y_Q16;

                                const uint32_t x0 = (uint32_t)(csx >> 16);
                                const uint32_t y0 = (uint32_t)(csy >> 16);
                                const uint32_t x1 = (x0 + 1u < W) ? (x0 + 1u) : (W - 1u);
                                const uint16_t* r0;
                                const uint16_t* r1;
                                get_row_pair(y0, r0, r1);
                                q00[k] = r0[x0];
                                q01[k] = r0[x1];
                                q10[k] = r1[x0];
                                q11[k] = r1[x1];
                                qfx[k] = lut[(csx >> 6) & 1023u];
                                qfy[k] = lut[(csy >> 6) & 1023u];
                                sx += step_sx;
                                sy += step_sy;
                            }
                        }
                    }
                }

                cb_push_back(0, 1);
                cb_push_back(1, 1);
                cb_push_back(2, 1);
                cb_push_back(3, 1);
                cb_push_back(4, 1);
                cb_push_back(5, 1);
            }
        }
    }
}
