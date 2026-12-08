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
    const uint32_t do_even = get_arg_val<uint32_t>(3);

    init_sfpu(0, 16);

    for (uint32_t i = 0; i < k_len; ++i) {
        cb_wait_front(8, 1); // mask stays resident for p_tiles

        for (uint32_t rt = 0; rt < p_tiles; ++rt) {
            const bool has_prev = (accum != 0) || (rt > 0);
            const bool is_last  = (rt + 1 == p_tiles);

            cb_wait_front(0, 1); // or
            cb_wait_front(1, 1); // oi
            cb_wait_front(2, 1); // rr
            cb_wait_front(3, 1); // ri
            cb_wait_front(4, 1); // a
            cb_wait_front(5, 1); // b
            cb_wait_front(6, 1); // sg
            cb_wait_front(7, 1); // cg

            // Step 1: im = (oi*rr - or*ri)*mask -> CB 24
            cb_reserve_back(24, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(1); copy_tile(1, 0, 0);
            copy_tile_to_dst_init_short(2); copy_tile(2, 0, 1);
            mul_binary_tile_init();         mul_binary_tile(0, 1, 0); // oi*rr
            copy_tile_to_dst_init_short(0); copy_tile(0, 0, 2);
            copy_tile_to_dst_init_short(3); copy_tile(3, 0, 3);
            mul_binary_tile_init();         mul_binary_tile(2, 3, 2); // or*ri
            sub_binary_tile_init();         sub_binary_tile(0, 2, 0);
            copy_tile_to_dst_init_short(8); copy_tile(8, 0, 1);
            mul_binary_tile_init();         mul_binary_tile(0, 1, 0); // im
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 24);
            tile_regs_release();
            cb_push_back(24, 1);
            cb_wait_front(24, 1);

            // Step 2: odd_re += (-sg)*a, odd_im += (-sg)*im
            const uint32_t cb_o0 = is_last ? 16 : 25;
            const uint32_t cb_o1 = is_last ? 17 : 26;
            const uint32_t p0 = (rt == 0) ? 9 : 25;
            const uint32_t p1 = (rt == 0) ? 10 : 26;
            if (has_prev) { cb_wait_front(p0, 1); cb_wait_front(p1, 1); }
            cb_reserve_back(cb_o0, 1);
            cb_reserve_back(cb_o1, 1);

            tile_regs_acquire();
            copy_tile_to_dst_init_short(6);  copy_tile(6, 0, 2);  // sg
            negative_tile_init();            negative_tile(2);    // dst2 = -sg (ctf)
            copy_tile_to_dst_init_short(4);  copy_tile(4, 0, 0);  // a
            mul_binary_tile_init();          mul_binary_tile(2, 0, 0); // ctf*a
            copy_tile_to_dst_init_short(24); copy_tile(24, 0, 1); // im
            mul_binary_tile_init();          mul_binary_tile(2, 1, 1); // ctf*im
            if (has_prev) {
                copy_tile_to_dst_init_short(p0); copy_tile(p0, 0, 3);
                add_binary_tile_init();          add_binary_tile(0, 3, 0);
                copy_tile_to_dst_init_short(p1); copy_tile(p1, 0, 3);
                add_binary_tile_init();          add_binary_tile(1, 3, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_o0);
            pack_tile(1, cb_o1);
            tile_regs_release();
            if (has_prev) { cb_pop_front(p0, 1); cb_pop_front(p1, 1); }
            cb_push_back(cb_o0, 1);
            cb_push_back(cb_o1, 1);

            if (do_even) {
                // Step 3: h00 += b*sg*sg, h01 += b*sg*cg, h11 += b*cg*cg
                const uint32_t cb_o2 = is_last ? 18 : 27;
                const uint32_t cb_o3 = is_last ? 19 : 28;
                const uint32_t cb_o4 = is_last ? 20 : 29;
                const uint32_t p2 = (rt == 0) ? 11 : 27;
                const uint32_t p3 = (rt == 0) ? 12 : 28;
                const uint32_t p4 = (rt == 0) ? 13 : 29;
                if (has_prev) { cb_wait_front(p2, 1); cb_wait_front(p3, 1); cb_wait_front(p4, 1); }
                cb_reserve_back(cb_o2, 1);
                cb_reserve_back(cb_o3, 1);
                cb_reserve_back(cb_o4, 1);

                tile_regs_acquire();
                copy_tile_to_dst_init_short(5); copy_tile(5, 0, 3); // b
                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 0); // sg
                mul_binary_tile_init();         mul_binary_tile(0, 0, 0); // sg^2
                mul_binary_tile_init();         mul_binary_tile(3, 0, 0); // b*sg^2

                copy_tile_to_dst_init_short(6); copy_tile(6, 0, 1); // sg
                copy_tile_to_dst_init_short(7); copy_tile(7, 0, 2); // cg
                mul_binary_tile_init();         mul_binary_tile(1, 2, 1); // sg*cg
                mul_binary_tile_init();         mul_binary_tile(3, 1, 1); // b*sg*cg

                mul_binary_tile_init();         mul_binary_tile(2, 2, 2); // cg^2
                mul_binary_tile_init();         mul_binary_tile(3, 2, 2); // b*cg^2

                if (has_prev) {
                    copy_tile_to_dst_init_short(p2); copy_tile(p2, 0, 3);
                    add_binary_tile_init();          add_binary_tile(0, 3, 0);
                    copy_tile_to_dst_init_short(p3); copy_tile(p3, 0, 3);
                    add_binary_tile_init();          add_binary_tile(1, 3, 1);
                    copy_tile_to_dst_init_short(p4); copy_tile(p4, 0, 3);
                    add_binary_tile_init();          add_binary_tile(2, 3, 2);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_o2);
                pack_tile(1, cb_o3);
                pack_tile(2, cb_o4);
                tile_regs_release();
                if (has_prev) { cb_pop_front(p2, 1); cb_pop_front(p3, 1); cb_pop_front(p4, 1); }
                cb_push_back(cb_o2, 1);
                cb_push_back(cb_o3, 1);
                cb_push_back(cb_o4, 1);

                // Step 4: g1r += (-cg)*a, g1i += (-cg)*im
                const uint32_t cb_o5 = is_last ? 21 : 30;
                const uint32_t cb_o6 = is_last ? 22 : 31;
                const uint32_t p5 = (rt == 0) ? 14 : 30;
                const uint32_t p6 = (rt == 0) ? 15 : 31;
                if (has_prev) { cb_wait_front(p5, 1); cb_wait_front(p6, 1); }
                cb_reserve_back(cb_o5, 1);
                cb_reserve_back(cb_o6, 1);

                tile_regs_acquire();
                copy_tile_to_dst_init_short(7);  copy_tile(7, 0, 2);  // cg
                negative_tile_init();            negative_tile(2);    // -cg
                copy_tile_to_dst_init_short(4);  copy_tile(4, 0, 0);  // a
                mul_binary_tile_init();          mul_binary_tile(2, 0, 0); // (-cg)*a
                copy_tile_to_dst_init_short(24); copy_tile(24, 0, 1); // im
                mul_binary_tile_init();          mul_binary_tile(2, 1, 1); // (-cg)*im
                if (has_prev) {
                    copy_tile_to_dst_init_short(p5); copy_tile(p5, 0, 3);
                    add_binary_tile_init();          add_binary_tile(0, 3, 0);
                    copy_tile_to_dst_init_short(p6); copy_tile(p6, 0, 3);
                    add_binary_tile_init();          add_binary_tile(1, 3, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_o5);
                pack_tile(1, cb_o6);
                tile_regs_release();
                if (has_prev) { cb_pop_front(p5, 1); cb_pop_front(p6, 1); }
                cb_push_back(cb_o5, 1);
                cb_push_back(cb_o6, 1);
            }

            cb_pop_front(24, 1);
            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
            cb_pop_front(2, 1);
            cb_pop_front(3, 1);
            cb_pop_front(4, 1);
            cb_pop_front(5, 1);
            cb_pop_front(6, 1);
            cb_pop_front(7, 1);
        }

        cb_pop_front(8, 1);
    }
}
