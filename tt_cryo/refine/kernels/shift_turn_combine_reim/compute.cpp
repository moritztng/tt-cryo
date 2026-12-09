// shift_turn_combine_reim compute:
// Computes cos(th) and sin(th) ONCE per (r, q) pair and produces BOTH:
//   A_re = cos(th) * (wr * s_re) - sin(th) * (wi * s_re)
//   A_im = cos(th) * (wi * s_im) + sin(th) * (wr * s_im)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rounding.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_xy = 0, cb_u = 1, cb_par = 2, cb_s = 4, cb_cs = 24, cb_out = 16;
    constexpr uint32_t TWO_PI = 0x40c90fdbu;

    const uint32_t RT = get_common_arg_val<uint32_t>(0);
    const uint32_t KT = get_common_arg_val<uint32_t>(1);
    const uint32_t KPT = get_common_arg_val<uint32_t>(2);
    const uint32_t NBT = get_common_arg_val<uint32_t>(3);
    const uint32_t RT_BLK = get_common_arg_val<uint32_t>(4);
    const uint32_t HAS_S = get_common_arg_val<uint32_t>(5);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const uint32_t KT_HALF = KT / 2;
    const uint32_t Q_TOT = KT_HALF + (KPT - KT);

    init_sfpu(cb_xy, cb_out);

    uint32_t cur_rg = 0xffffffffu;
    uint32_t cur_rlen = 0;
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t rg = u / Q_TOT;
        const uint32_t q = u % Q_TOT;
        const uint32_t rt0 = rg * RT_BLK;
        const uint32_t rlen = (rt0 + RT_BLK <= RT) ? RT_BLK : (RT - rt0);

        if (rg != cur_rg) {
            if (cur_rlen > 0) cb_pop_front(cb_par, 4 * cur_rlen);
            cb_wait_front(cb_par, 4 * rlen);
            cur_rg = rg;
            cur_rlen = rlen;
        }

        if (q >= KT_HALF) {
            for (uint32_t r = 0; r < rlen; ++r) {
                tile_regs_acquire();
                fill_tile_init();
                fill_tile(0, 0.0f);
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, 1);
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
            continue;
        }

        cb_wait_front(cb_xy, 2);
        if (HAS_S) cb_wait_front(cb_s, 2);
        if (NBT == 1) cb_wait_front(cb_u, 2);

        for (uint32_t r = 0; r < rlen; ++r) {
            if (NBT != 1) cb_wait_front(cb_u, 2);

            // Step 1: compute cos(th) -> dst[0], sin(th) -> dst[1] ONCE, stage to L1 cb_cs
            tile_regs_acquire();
            copy_tile_init(cb_xy);  copy_tile(cb_xy, 0, 0);
            copy_tile_init(cb_par); copy_tile(cb_par, 4 * r + 0, 1);
            mul_binary_tile_init(); mul_binary_tile(0, 1, 0);

            copy_tile_init(cb_xy);  copy_tile(cb_xy, 1, 1);
            copy_tile_init(cb_par); copy_tile(cb_par, 4 * r + 1, 2);
            mul_binary_tile_init(); mul_binary_tile(1, 2, 1);

            add_binary_tile_init(); add_binary_tile(0, 1, 0);
            copy_dest_values_init(); copy_dest_values<DataFormat::Float32>(0, 1);
            rounding_op_tile_init(); round_tile(1, 0);
            sub_binary_tile_init(); sub_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init(); mul_unary_tile(0, TWO_PI);

            copy_tile_init(cb_xy);  copy_tile(cb_xy, 0, 1);
            copy_tile_init(cb_par); copy_tile(cb_par, 4 * r + 2, 2);
            mul_binary_tile_init(); mul_binary_tile(1, 2, 1);

            copy_tile_init(cb_xy);  copy_tile(cb_xy, 1, 2);
            copy_tile_init(cb_par); copy_tile(cb_par, 4 * r + 3, 3);
            mul_binary_tile_init(); mul_binary_tile(2, 3, 2);

            add_binary_tile_init(); add_binary_tile(1, 2, 1);
            add_binary_tile(0, 1, 0);

            copy_dest_values_init(); copy_dest_values<DataFormat::Float32>(0, 1);
            cos_tile_init(); cos_tile(0);
            sin_tile_init(); sin_tile(1);

            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_cs, 2);
            pack_tile(0, cb_cs);
            pack_tile(1, cb_cs);
            tile_regs_release();
            cb_push_back(cb_cs, 2);

            // Step 2: A_re = cos * (wr * s_re) - sin * (wi * s_re) and A_im = cos * (wi * s_im) + sin * (wr * s_im)
            cb_wait_front(cb_cs, 2);
            tile_regs_acquire();
            copy_tile_init(cb_cs); copy_tile(cb_cs, 0, 0);  // cos
            copy_tile(cb_cs, 1, 1);                         // sin
            copy_tile_init(cb_u);  copy_tile(cb_u, 0, 2);   // wr
            copy_tile(cb_u, 1, 3);                          // wi
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);  // cos * wr
            mul_binary_tile(1, 3, 1);  // sin * wi
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);  // cos*wr - sin*wi
            if (HAS_S) {
                copy_tile_init(cb_s); copy_tile(cb_s, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            }
            // Now compute A_im into dst[1] using dst[2]=wr, dst[3]=wi!
            copy_tile_init(cb_cs); copy_tile(cb_cs, 0, 1);  // cos
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);  // cos * wi
            copy_tile_init(cb_cs); copy_tile(cb_cs, 1, 3);  // sin
            mul_binary_tile_init();
            mul_binary_tile(3, 2, 3);  // sin * wr
            add_binary_tile_init();
            add_binary_tile(1, 3, 1);  // cos*wi + sin*wr
            if (HAS_S) {
                copy_tile_init(cb_s); copy_tile(cb_s, 1, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 2);
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 2);

            cb_pop_front(cb_cs, 2);
            if (NBT != 1) cb_pop_front(cb_u, 2);
        }

        if (NBT == 1) cb_pop_front(cb_u, 2);
        if (HAS_S) cb_pop_front(cb_s, 2);
        cb_pop_front(cb_xy, 2);
    }
    if (cur_rlen > 0) cb_pop_front(cb_par, 4 * cur_rlen);
}
