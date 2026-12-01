// direct_pages compute: per (particle p, chunk c) unit, builds W translated (re, im) image tiles
// in fp32 on the SFPU from (x, y, re, im) and per-translation phase scalars (a, b, da, db).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/rounding.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_in = 0, cb_par = 1, cb_cs = 2, cb_out = 16;
    constexpr uint32_t TWO_PI = 0x40c90fdbu;  // float32(2 * pi)

    const uint32_t W = get_common_arg_val<uint32_t>(6);
    const uint32_t nu = get_arg_val<uint32_t>(1);

    unary_op_init_common(cb_in, cb_out);

    for (uint32_t u = 0; u < nu; ++u) {
        cb_wait_front(cb_in, 4);
        cb_wait_front(cb_par, 1);
        const volatile uint32_t* par = reinterpret_cast<const volatile uint32_t*>(get_tile_address(cb_par, 0));
        const uint32_t z_idx = par[4 * W];

        for (uint32_t w = 0; w < W; ++w) {
            if (w == z_idx) {
                cb_reserve_back(cb_out, 2);
                tile_regs_acquire();
                fill_tile_init();
                fill_tile(0, 0.0f);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 2);
                continue;
            }

            const uint32_t a = par[4 * w + 0];
            const uint32_t b = par[4 * w + 1];
            const uint32_t da = par[4 * w + 2];
            const uint32_t db = par[4 * w + 3];

            cb_reserve_back(cb_cs, 2);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_in);
            copy_tile(cb_in, 0, 0);
            copy_tile(cb_in, 1, 1);
            copy_tile(cb_in, 0, 2);
            copy_tile(cb_in, 1, 3);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, a);
            mul_unary_tile(1, b);
            mul_unary_tile(2, da);
            mul_unary_tile(3, db);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            rounding_op_tile_init();
            round_tile(1, 0);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, TWO_PI);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            copy_dest_values_init();
            copy_dest_values<DataFormat::Float32>(0, 1);
            cos_tile_init();
            cos_tile(0);
            sin_tile_init();
            sin_tile(1);
            copy_tile_to_dst_init_short(cb_in);
            copy_tile(cb_in, 2, 2);
            copy_tile(cb_in, 3, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 2);
            mul_binary_tile(1, 3, 3);
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, cb_out);
            pack_tile(0, cb_cs);
            pack_tile(1, cb_cs);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            cb_push_back(cb_cs, 2);

            cb_wait_front(cb_cs, 2);
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_cs);
            copy_tile(cb_cs, 0, 0);
            copy_tile(cb_cs, 1, 1);
            copy_tile_to_dst_init_short(cb_in);
            copy_tile(cb_in, 3, 2);
            copy_tile(cb_in, 2, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_pop_front(cb_cs, 2);
            cb_push_back(cb_out, 1);
        }

        cb_pop_front(cb_par, 1);
        cb_pop_front(cb_in, 4);
    }
}
