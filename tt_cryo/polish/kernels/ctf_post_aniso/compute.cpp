#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t k_len   = get_arg_val<uint32_t>(0);
    const uint32_t p_tiles = get_arg_val<uint32_t>(1);
    const uint32_t accum   = get_arg_val<uint32_t>(2);

    init_sfpu(0, 16);

    for (uint32_t i = 0; i < k_len; ++i) {
        cb_wait_front(9, 1); // amask stays resident for p_tiles

        for (uint32_t rt = 0; rt < p_tiles; ++rt) {
            const bool has_prev = (accum != 0) || (rt > 0);
            const bool is_last  = (rt + 1 == p_tiles);

            for (uint32_t c = 0; c < 9; ++c) cb_wait_front(c, 1);

            // ctf_a = (-sg)*amask -> CB 10, ctf2_a = ctf_a^2 -> CB 11
            cb_reserve_back(10, 1);
            cb_reserve_back(11, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(8); copy_tile(8, 0, 0);
            negative_tile_init();           negative_tile(0);
            copy_tile_to_dst_init_short(9); copy_tile(9, 0, 1);
            mul_binary_tile_init();         mul_binary_tile(0, 1, 0); // ctf_a
            mul_binary_tile_init();         mul_binary_tile(0, 0, 1); // ctf2_a
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 10);
            pack_tile(1, 11);
            tile_regs_release();
            cb_push_back(10, 1);
            cb_push_back(11, 1);
            cb_wait_front(10, 1);
            cb_wait_front(11, 1);

            // Helper lambda-style blocks:
            // 1) axx(13/16), axy(14/17), ayy(15/18)
            {
                const uint32_t c0 = is_last ? 16 : 13;
                const uint32_t c1 = is_last ? 17 : 14;
                const uint32_t c2 = is_last ? 18 : 15;
                if (has_prev) { if (rt == 0) cb_wait_front(12, 3); else { cb_wait_front(13, 1); cb_wait_front(14, 1); cb_wait_front(15, 1); } }
                cb_reserve_back(c0, 1); cb_reserve_back(c1, 1); cb_reserve_back(c2, 1);

                tile_regs_acquire();
                // axx = ctf2_a * (dxr^2 + dxi^2) -> dst0
                copy_tile_to_dst_init_short(4);  copy_tile(4, 0, 0);
                mul_binary_tile_init();          mul_binary_tile(0, 0, 0);
                copy_tile_to_dst_init_short(5);  copy_tile(5, 0, 1);
                mul_binary_tile_init();          mul_binary_tile(1, 1, 1);
                add_binary_tile_init();          add_binary_tile(0, 1, 0);
                copy_tile_to_dst_init_short(11); copy_tile(11, 0, 3);
                mul_binary_tile_init();          mul_binary_tile(0, 3, 0);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 0, 1); } else { copy_tile_to_dst_init_short(13); copy_tile(13, 0, 1); }
                    add_binary_tile_init();          add_binary_tile(0, 1, 0);
                }

                // axy = ctf2_a * (dxr*dyr + dxi*dyi) -> dst1
                copy_tile_to_dst_init_short(4); copy_tile(4, 0, 1);
                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 2);
                mul_binary_tile_init();         mul_binary_tile(1, 2, 1);
                copy_tile_to_dst_init_short(5); copy_tile(5, 0, 2);
                // need dyi in a reg, temporarily reload ctf2_a after
                copy_tile_to_dst_init_short(7); copy_tile(7, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                add_binary_tile_init();         add_binary_tile(1, 2, 1);
                copy_tile_to_dst_init_short(11); copy_tile(11, 0, 3);
                mul_binary_tile_init();          mul_binary_tile(1, 3, 1);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 1, 2); } else { copy_tile_to_dst_init_short(14); copy_tile(14, 0, 2); }
                    add_binary_tile_init();          add_binary_tile(1, 2, 1);
                }

                // ayy = ctf2_a * (dyr^2 + dyi^2) -> dst2
                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 2);
                mul_binary_tile_init();         mul_binary_tile(2, 2, 2);
                copy_tile_to_dst_init_short(7); copy_tile(7, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(3, 3, 3);
                add_binary_tile_init();         add_binary_tile(2, 3, 2);
                copy_tile_to_dst_init_short(11); copy_tile(11, 0, 3);
                mul_binary_tile_init();          mul_binary_tile(2, 3, 2);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 2, 3); } else { copy_tile_to_dst_init_short(15); copy_tile(15, 0, 3); }
                    add_binary_tile_init();          add_binary_tile(2, 3, 2);
                }

                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c0); pack_tile(1, c1); pack_tile(2, c2);
                tile_regs_release();
                if (has_prev) { if (rt == 0) cb_pop_front(12, 3); else { cb_pop_front(13, 1); cb_pop_front(14, 1); cb_pop_front(15, 1); } }
                cb_push_back(c0, 1); cb_push_back(c1, 1); cb_push_back(c2, 1);
            }

            // 2) bx_r(25/19), bx_i(26/20), bx_ref(27/21)
            {
                const uint32_t c0 = is_last ? 19 : 25;
                const uint32_t c1 = is_last ? 20 : 26;
                const uint32_t c2 = is_last ? 21 : 27;
                if (has_prev) { if (rt == 0) cb_wait_front(12, 3); else { cb_wait_front(25, 1); cb_wait_front(26, 1); cb_wait_front(27, 1); } }
                cb_reserve_back(c0, 1); cb_reserve_back(c1, 1); cb_reserve_back(c2, 1);

                tile_regs_acquire();
                // bx_r = ctf_a * (or*dxr + oi*dxi) -> dst0
                copy_tile_to_dst_init_short(0); copy_tile(0, 0, 0);
                copy_tile_to_dst_init_short(4); copy_tile(4, 0, 1);
                mul_binary_tile_init();         mul_binary_tile(0, 1, 0);
                copy_tile_to_dst_init_short(1); copy_tile(1, 0, 2);
                copy_tile_to_dst_init_short(5); copy_tile(5, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                add_binary_tile_init();         add_binary_tile(0, 2, 0);
                copy_tile_to_dst_init_short(10); copy_tile(10, 0, 1);
                mul_binary_tile_init();          mul_binary_tile(0, 1, 0);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 0, 1); } else { copy_tile_to_dst_init_short(25); copy_tile(25, 0, 1); }
                    add_binary_tile_init();          add_binary_tile(0, 1, 0);
                }

                // bx_i = ctf_a * (oi*dxr - or*dxi) -> dst1
                copy_tile_to_dst_init_short(1); copy_tile(1, 0, 1);
                copy_tile_to_dst_init_short(4); copy_tile(4, 0, 2);
                mul_binary_tile_init();         mul_binary_tile(1, 2, 1);
                copy_tile_to_dst_init_short(0); copy_tile(0, 0, 2);
                copy_tile_to_dst_init_short(5); copy_tile(5, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                sub_binary_tile_init();         sub_binary_tile(1, 2, 1);
                copy_tile_to_dst_init_short(10); copy_tile(10, 0, 2);
                mul_binary_tile_init();          mul_binary_tile(1, 2, 1);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 1, 2); } else { copy_tile_to_dst_init_short(26); copy_tile(26, 0, 2); }
                    add_binary_tile_init();          add_binary_tile(1, 2, 1);
                }

                // bx_ref = ctf2_a * (rr*dxr + ri*dxi) -> dst2
                copy_tile_to_dst_init_short(2); copy_tile(2, 0, 2);
                copy_tile_to_dst_init_short(4); copy_tile(4, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                copy_tile_to_dst_init_short(3); copy_tile(3, 0, 3);
                // multiply ri*dxi using dst3, wait need 2 regs -> pack/reload? No! Store rr*dxr in dst2, load ri into dst3...
                // We need dxi too! Save bx_r/bx_i first? No, we have 4 regs: dst0=bx_r, dst1=bx_i, dst2=rr*dxr, dst3=ri. Only 1 reg left!
                // Split bx_ref into its own tiny tile_regs_acquire!
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c0); pack_tile(1, c1);
                tile_regs_release();

                tile_regs_acquire();
                copy_tile_to_dst_init_short(2); copy_tile(2, 0, 0);
                copy_tile_to_dst_init_short(4); copy_tile(4, 0, 1);
                mul_binary_tile_init();         mul_binary_tile(0, 1, 0);
                copy_tile_to_dst_init_short(3); copy_tile(3, 0, 2);
                copy_tile_to_dst_init_short(5); copy_tile(5, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                add_binary_tile_init();         add_binary_tile(0, 2, 0);
                copy_tile_to_dst_init_short(11); copy_tile(11, 0, 1);
                mul_binary_tile_init();          mul_binary_tile(0, 1, 0);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 2, 1); } else { copy_tile_to_dst_init_short(27); copy_tile(27, 0, 1); }
                    add_binary_tile_init();          add_binary_tile(0, 1, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c2);
                tile_regs_release();

                if (has_prev) { if (rt == 0) cb_pop_front(12, 3); else { cb_pop_front(25, 1); cb_pop_front(26, 1); cb_pop_front(27, 1); } }
                cb_push_back(c0, 1); cb_push_back(c1, 1); cb_push_back(c2, 1);
            }

            // 3) by_r(28/22), by_i(29/23), by_ref(30/24)
            {
                const uint32_t c0 = is_last ? 22 : 28;
                const uint32_t c1 = is_last ? 23 : 29;
                const uint32_t c2 = is_last ? 24 : 30;
                if (has_prev) { if (rt == 0) cb_wait_front(12, 3); else { cb_wait_front(28, 1); cb_wait_front(29, 1); cb_wait_front(30, 1); } }
                cb_reserve_back(c0, 1); cb_reserve_back(c1, 1); cb_reserve_back(c2, 1);

                tile_regs_acquire();
                // by_r = ctf_a * (or*dyr + oi*dyi) -> dst0
                copy_tile_to_dst_init_short(0); copy_tile(0, 0, 0);
                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 1);
                mul_binary_tile_init();         mul_binary_tile(0, 1, 0);
                copy_tile_to_dst_init_short(1); copy_tile(1, 0, 2);
                copy_tile_to_dst_init_short(7); copy_tile(7, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                add_binary_tile_init();         add_binary_tile(0, 2, 0);
                copy_tile_to_dst_init_short(10); copy_tile(10, 0, 1);
                mul_binary_tile_init();          mul_binary_tile(0, 1, 0);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 0, 1); } else { copy_tile_to_dst_init_short(28); copy_tile(28, 0, 1); }
                    add_binary_tile_init();          add_binary_tile(0, 1, 0);
                }

                // by_i = ctf_a * (oi*dyr - or*dyi) -> dst1
                copy_tile_to_dst_init_short(1); copy_tile(1, 0, 1);
                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 2);
                mul_binary_tile_init();         mul_binary_tile(1, 2, 1);
                copy_tile_to_dst_init_short(0); copy_tile(0, 0, 2);
                copy_tile_to_dst_init_short(7); copy_tile(7, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                sub_binary_tile_init();         sub_binary_tile(1, 2, 1);
                copy_tile_to_dst_init_short(10); copy_tile(10, 0, 2);
                mul_binary_tile_init();          mul_binary_tile(1, 2, 1);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 1, 2); } else { copy_tile_to_dst_init_short(29); copy_tile(29, 0, 2); }
                    add_binary_tile_init();          add_binary_tile(1, 2, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c0); pack_tile(1, c1);
                tile_regs_release();

                // by_ref = ctf2_a * (rr*dyr + ri*dyi)
                tile_regs_acquire();
                copy_tile_to_dst_init_short(2); copy_tile(2, 0, 0);
                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 1);
                mul_binary_tile_init();         mul_binary_tile(0, 1, 0);
                copy_tile_to_dst_init_short(3); copy_tile(3, 0, 2);
                copy_tile_to_dst_init_short(7); copy_tile(7, 0, 3);
                mul_binary_tile_init();         mul_binary_tile(2, 3, 2);
                add_binary_tile_init();         add_binary_tile(0, 2, 0);
                copy_tile_to_dst_init_short(11); copy_tile(11, 0, 1);
                mul_binary_tile_init();          mul_binary_tile(0, 1, 0);
                if (has_prev) {
                    if (rt == 0) { copy_tile_to_dst_init_short(12); copy_tile(12, 2, 1); } else { copy_tile_to_dst_init_short(30); copy_tile(30, 0, 1); }
                    add_binary_tile_init();          add_binary_tile(0, 1, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, c2);
                tile_regs_release();

                if (has_prev) { if (rt == 0) cb_pop_front(12, 3); else { cb_pop_front(28, 1); cb_pop_front(29, 1); cb_pop_front(30, 1); } }
                cb_push_back(c0, 1); cb_push_back(c1, 1); cb_push_back(c2, 1);
            }

            cb_pop_front(10, 1);
            cb_pop_front(11, 1);
            for (uint32_t c = 0; c < 9; ++c) cb_pop_front(c, 1);
        }

        cb_pop_front(9, 1);
    }
}
