// shift_turn_combine compute:
// Exact-in-turns phase shift + combine entirely in 4 fp32 DST regs with zero L1 spills:
//   u = a*x + b*y
//   th = 2*pi*(u - round(u)) + (da*x + db*y)
//   out = cos(th) * U + sin(th) * V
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
    constexpr uint32_t cb_xy = 0, cb_uv = 1, cb_par = 2, cb_out = 16;
    constexpr uint32_t TWO_PI = 0x40c90fdbu;  // float32(2 * pi)

    const uint32_t RT = get_common_arg_val<uint32_t>(0);
    const uint32_t KT = get_common_arg_val<uint32_t>(1);
    const uint32_t KPT = get_common_arg_val<uint32_t>(2);
    const uint32_t NBT = get_common_arg_val<uint32_t>(3);
    const uint32_t RT_BLK = get_common_arg_val<uint32_t>(4);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    init_sfpu(cb_xy, cb_out);

    uint32_t cur_rg = 0xffffffffu;
    uint32_t cur_rlen = 0;
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t rg = u / KPT;
        const uint32_t kt = u % KPT;
        const uint32_t rt0 = rg * RT_BLK;
        const uint32_t rlen = (rt0 + RT_BLK <= RT) ? RT_BLK : (RT - rt0);

        if (rg != cur_rg) {
            if (cur_rlen > 0) {
                cb_pop_front(cb_par, 4 * cur_rlen);
            }
            cb_wait_front(cb_par, 4 * rlen);
            cur_rg = rg;
            cur_rlen = rlen;
        }

        if (kt >= KT) {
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
        if (NBT == 1) cb_wait_front(cb_uv, 2);

        for (uint32_t r = 0; r < rlen; ++r) {
            if (NBT != 1) cb_wait_front(cb_uv, 2);
            tile_regs_acquire();
            // dst[0] = a * x
            copy_tile_init(cb_xy);
            copy_tile(cb_xy, 0, 0);
            copy_tile_init(cb_par);
            copy_tile(cb_par, 4 * r + 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            // dst[1] = b * y
            copy_tile_init(cb_xy);
            copy_tile(cb_xy, 1, 1);
            copy_tile_init(cb_par);
            copy_tile(cb_par, 4 * r + 1, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            // dst[0] = u = a*x + b*y
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            // dst[1] = round(u), dst[0] = 2*pi*(u - round(u))
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            rounding_op_tile_init();
            round_tile(1, 0);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, TWO_PI);
            // dst[1] = da * x
            copy_tile_init(cb_xy);
            copy_tile(cb_xy, 0, 1);
            copy_tile_init(cb_par);
            copy_tile(cb_par, 4 * r + 2, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            // dst[2] = db * y
            copy_tile_init(cb_xy);
            copy_tile(cb_xy, 1, 2);
            copy_tile_init(cb_par);
            copy_tile(cb_par, 4 * r + 3, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            // dst[1] = da*x + db*y, dst[0] = th = 2*pi*f + dl
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
            add_binary_tile(0, 1, 0);
            // dst[0] = cos(th), dst[1] = sin(th)
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            cos_tile_init();
            cos_tile(0);
            sin_tile_init();
            sin_tile(1);
            // dst[2] = U, dst[3] = V -> dst[0] = cos*U + sin*V
            copy_tile_init(cb_uv);
            copy_tile(cb_uv, 0, 2);
            copy_tile(cb_uv, 1, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);

            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(cb_out, 1);
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            if (NBT != 1) cb_pop_front(cb_uv, 2);
        }

        if (NBT == 1) cb_pop_front(cb_uv, 2);
        cb_pop_front(cb_xy, 2);
    }
    if (cur_rlen > 0) {
        cb_pop_front(cb_par, 4 * cur_rlen);
    }
}
