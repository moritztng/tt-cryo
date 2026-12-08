#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t num_t = get_arg_val<uint32_t>(1);
    const uint32_t p_valid = get_arg_val<uint32_t>(2);
    const uint32_t accum_prev = get_arg_val<uint32_t>(3);

    init_sfpu(0, 16);

    for (uint32_t k = 0; k < num_t; ++k) {
        bool has_acc = (accum_prev != 0);
        if (has_acc) {
            cb_wait_front(8, 1);
            cb_wait_front(9, 1);
            cb_reserve_back(12, 1);
            cb_reserve_back(13, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(8);
            copy_tile(8, 0, 0);
            copy_tile_to_dst_init_short(9);
            copy_tile(9, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 12);
            pack_tile(1, 13);
            tile_regs_release();
            cb_pop_front(8, 1);
            cb_pop_front(9, 1);
            cb_push_back(12, 1);
            cb_push_back(13, 1);
        }

        for (uint32_t p = 0; p < p_valid; ++p) {
            cb_wait_front(0, 1); // fr
            cb_wait_front(1, 1); // fi
            cb_wait_front(2, 1); // px_r
            cb_wait_front(3, 1); // px_i
            cb_wait_front(4, 1); // py_r
            cb_wait_front(5, 1); // py_i
            cb_wait_front(6, 1); // ref_r
            cb_wait_front(7, 1); // ref_i

            // Step A: compute al_r, al_i and pack into scratch CBs 10, 11
            cb_reserve_back(10, 1);
            cb_reserve_back(11, 1);
            tile_regs_acquire();
            // dst0 = c = px_r*py_r - px_i*py_i
            copy_tile_to_dst_init_short(2);
            copy_tile(2, 0, 0);
            copy_tile_to_dst_init_short(4);
            copy_tile(4, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_tile_to_dst_init_short(3);
            copy_tile(3, 0, 2);
            copy_tile_to_dst_init_short(5);
            copy_tile(5, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0); // dst0 = c

            // dst1 = s = px_r*py_i + px_i*py_r
            copy_tile_to_dst_init_short(2);
            copy_tile(2, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);
            copy_tile_to_dst_init_short(3);
            copy_tile(3, 0, 2);
            copy_tile_to_dst_init_short(4);
            copy_tile(4, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1); // dst1 = s

            // dst2 = al_r = fr*c - fi*s
            copy_tile_to_dst_init_short(0);
            copy_tile(0, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(2, 0, 2);
            copy_tile_to_dst_init_short(1);
            copy_tile(1, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(3, 1, 3);
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 2); // dst2 = al_r

            // dst0 = al_i = fr*s + fi*c
            copy_tile_to_dst_init_short(1);
            copy_tile(1, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0);
            copy_tile_to_dst_init_short(0);
            copy_tile(0, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0); // dst0 = al_i

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(2, 10);
            pack_tile(0, 11);
            tile_regs_release();
            cb_push_back(10, 1);
            cb_push_back(11, 1);

            // Step B: compute num_p = al_r*ref_r + al_i*ref_i, pow_p = al_r^2 + al_i^2
            cb_wait_front(10, 1);
            cb_wait_front(11, 1);

            tile_regs_acquire();
            // dst0 = al_r * ref_r + al_i * ref_i
            copy_tile_to_dst_init_short(10);
            copy_tile(10, 0, 0);
            copy_tile_to_dst_init_short(6);
            copy_tile(6, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_tile_to_dst_init_short(11);
            copy_tile(11, 0, 2);
            copy_tile_to_dst_init_short(7);
            copy_tile(7, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0); // dst0 = num_p

            // dst1 = al_r^2 + al_i^2
            copy_tile_to_dst_init_short(10);
            copy_tile(10, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 1, 1);
            copy_tile_to_dst_init_short(11);
            copy_tile(11, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(2, 2, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1); // dst1 = pow_p

            if (!has_acc && p == p_valid - 1) {
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(16, 1);
                cb_reserve_back(17, 1);
                pack_tile(0, 16);
                pack_tile(1, 17);
                tile_regs_release();
                cb_push_back(16, 1);
                cb_push_back(17, 1);
            } else if (!has_acc) {
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(12, 1);
                cb_reserve_back(13, 1);
                pack_tile(0, 12);
                pack_tile(1, 13);
                tile_regs_release();
                cb_push_back(12, 1);
                cb_push_back(13, 1);
                has_acc = true;
            } else {
                cb_wait_front(12, 1);
                cb_wait_front(13, 1);
                copy_tile_to_dst_init_short(12);
                copy_tile(12, 0, 2);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                copy_tile_to_dst_init_short(13);
                copy_tile(13, 0, 3);
                add_binary_tile_init();
                add_binary_tile(1, 3, 1);

                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(12, 1);
                cb_pop_front(13, 1);
                const uint32_t out_n_cb = (p == p_valid - 1) ? 16 : 12;
                const uint32_t out_p_cb = (p == p_valid - 1) ? 17 : 13;
                cb_reserve_back(out_n_cb, 1);
                cb_reserve_back(out_p_cb, 1);
                pack_tile(0, out_n_cb);
                pack_tile(1, out_p_cb);
                tile_regs_release();
                cb_push_back(out_n_cb, 1);
                cb_push_back(out_p_cb, 1);
            }

            cb_pop_front(10, 1);
            cb_pop_front(11, 1);
            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
            cb_pop_front(2, 1);
            cb_pop_front(3, 1);
            cb_pop_front(4, 1);
            cb_pop_front(5, 1);
            cb_pop_front(6, 1);
            cb_pop_front(7, 1);
        }
    }
}
