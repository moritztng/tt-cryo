#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/trigonometry.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t k_len = get_arg_val<uint32_t>(0);
    if (k_len == 0) return;

    init_sfpu(0, 16);
    cb_wait_front(5, 1); // dz tile stays resident in CB 5

    for (uint32_t i = 0; i < k_len; ++i) {
        cb_wait_front(0, 1); // a
        cb_wait_front(1, 1); // b
        cb_wait_front(2, 1); // s0
        cb_wait_front(3, 1); // c0
        cb_wait_front(4, 1); // alpha

        // Pass 1: dphi = dz * alpha, sd = sin(dphi), cd = cos(dphi),
        //         sa = s0*cd + c0*sd -> CB 24, ca = c0*cd - s0*sd -> CB 25
        cb_reserve_back(24, 1);
        cb_reserve_back(25, 1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(5); copy_tile(5, 0, 0); // dz
        copy_tile_to_dst_init_short(4); copy_tile(4, 0, 1); // alpha
        mul_binary_tile_init();         mul_binary_tile(0, 1, 0); // dst0 = dphi
        copy_tile_to_dst_init_short(5); // dummy? No, copy dst0 via re-mul or just sin/cos:
        // Recompute dphi into dst1 so we have dst0=sin(dphi), dst1=cos(dphi)
        copy_tile_to_dst_init_short(5); copy_tile(5, 0, 1);
        copy_tile_to_dst_init_short(4); copy_tile(4, 0, 2);
        mul_binary_tile_init();         mul_binary_tile(1, 2, 1); // dst1 = dphi
        sin_tile_init();                sin_tile(0);              // dst0 = sd
        cos_tile_init();                cos_tile(1);              // dst1 = cd

        // sa = s0*cd + c0*sd -> dst2
        copy_tile_to_dst_init_short(2); copy_tile(2, 0, 2); // s0
        mul_binary_tile_init();         mul_binary_tile(2, 1, 2); // s0*cd
        copy_tile_to_dst_init_short(3); copy_tile(3, 0, 3); // c0
        mul_binary_tile_init();         mul_binary_tile(3, 0, 3); // c0*sd
        add_binary_tile_init();         add_binary_tile(2, 3, 2); // dst2 = sa

        // ca = c0*cd - s0*sd -> dst3
        copy_tile_to_dst_init_short(3); copy_tile(3, 0, 3); // c0
        mul_binary_tile_init();         mul_binary_tile(3, 1, 3); // c0*cd
        copy_tile_to_dst_init_short(2); copy_tile(2, 0, 1); // s0
        mul_binary_tile_init();         mul_binary_tile(1, 0, 1); // s0*sd
        sub_binary_tile_init();         sub_binary_tile(3, 1, 3); // dst3 = ca

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(2, 24); // sa
        pack_tile(3, 25); // ca
        tile_regs_release();
        cb_push_back(24, 1);
        cb_push_back(25, 1);

        cb_wait_front(24, 1);
        cb_wait_front(25, 1);

        // Pass 2: g1_k = alpha * (a*ca + b*sa*ca), accumulate into CB 26 (or CB 16 on last iter)
        const uint32_t g1_out_cb = (i + 1 == k_len) ? 16 : 26;
        if (i > 0) cb_wait_front(26, 1);
        cb_reserve_back(g1_out_cb, 1);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(0);  copy_tile(0, 0, 0);  // a
        copy_tile_to_dst_init_short(25); copy_tile(25, 0, 1); // ca
        mul_binary_tile_init();          mul_binary_tile(0, 1, 0); // dst0 = a*ca

        copy_tile_to_dst_init_short(1);  copy_tile(1, 0, 2);  // b
        copy_tile_to_dst_init_short(24); copy_tile(24, 0, 3); // sa
        mul_binary_tile_init();          mul_binary_tile(2, 3, 2); // b*sa
        mul_binary_tile_init();          mul_binary_tile(2, 1, 2); // b*sa*ca

        add_binary_tile_init();          add_binary_tile(0, 2, 0); // a*ca + b*sa*ca
        copy_tile_to_dst_init_short(4);  copy_tile(4, 0, 1);  // alpha
        mul_binary_tile_init();          mul_binary_tile(0, 1, 0); // g1_k
        if (i > 0) {
            copy_tile_to_dst_init_short(26); copy_tile(26, 0, 1);
            add_binary_tile_init();          add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, g1_out_cb);
        tile_regs_release();
        if (i > 0) cb_pop_front(26, 1);
        cb_push_back(g1_out_cb, 1);

        // Pass 3: g2_k = alpha^2 * (b*(ca^2 - sa^2) - a*sa), accumulate into CB 27 (or CB 17 on last iter)
        const uint32_t g2_out_cb = (i + 1 == k_len) ? 17 : 27;
        if (i > 0) cb_wait_front(27, 1);
        cb_reserve_back(g2_out_cb, 1);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(25); copy_tile(25, 0, 0); // ca
        mul_binary_tile_init();          mul_binary_tile(0, 0, 0); // ca^2
        copy_tile_to_dst_init_short(24); copy_tile(24, 0, 1); // sa
        mul_binary_tile_init();          mul_binary_tile(1, 1, 2); // sa^2
        sub_binary_tile_init();          sub_binary_tile(0, 2, 0); // ca^2 - sa^2
        copy_tile_to_dst_init_short(1);  copy_tile(1, 0, 2);  // b
        mul_binary_tile_init();          mul_binary_tile(0, 2, 0); // b*(ca^2 - sa^2)

        copy_tile_to_dst_init_short(0);  copy_tile(0, 0, 2);  // a
        mul_binary_tile_init();          mul_binary_tile(2, 1, 2); // a*sa
        sub_binary_tile_init();          sub_binary_tile(0, 2, 0); // b*(ca^2-sa^2) - a*sa

        copy_tile_to_dst_init_short(4);  copy_tile(4, 0, 1);  // alpha
        mul_binary_tile_init();          mul_binary_tile(1, 1, 1); // alpha^2
        mul_binary_tile_init();          mul_binary_tile(0, 1, 0); // g2_k
        if (i > 0) {
            copy_tile_to_dst_init_short(27); copy_tile(27, 0, 1);
            add_binary_tile_init();          add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, g2_out_cb);
        tile_regs_release();
        if (i > 0) cb_pop_front(27, 1);
        cb_push_back(g2_out_cb, 1);

        cb_pop_front(24, 1);
        cb_pop_front(25, 1);
        cb_pop_front(0, 1);
        cb_pop_front(1, 1);
        cb_pop_front(2, 1);
        cb_pop_front(3, 1);
        cb_pop_front(4, 1);
    }

    cb_pop_front(5, 1);
}
