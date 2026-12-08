#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

void kernel_main() {
    const uint32_t num_t = get_arg_val<uint32_t>(1);
    constexpr uint32_t F_FRAMES = get_compile_time_arg_val(0);

    init_sfpu(0, 16);

    for (uint32_t k = 0; k < num_t; ++k) {
        // CBs 12, 13 hold running sum_r, sum_i across frames
        for (uint32_t f = 0; f < F_FRAMES; ++f) {
            cb_wait_front(0, 1); // fr
            cb_wait_front(1, 1); // fi
            cb_wait_front(2, 1); // px_r
            cb_wait_front(3, 1); // px_i
            cb_wait_front(4, 1); // py_r
            cb_wait_front(5, 1); // py_i
            cb_wait_front(6, 1); // dw

            // Phase 1: compute c = px_r*py_r - px_i*py_i, s = px_r*py_i + px_i*py_r
            //          then al_r = (fr*c - fi*s)*dw, al_i = (fr*s + fi*c)*dw
            // Pack c, s into scratch CBs 14, 15? Better: compute al_r, al_i directly in 4 DST regs!
            tile_regs_acquire();
            // dst0 = px_r * py_r - px_i * py_i = c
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

            // dst1 = px_r * py_i + px_i * py_r = s
            copy_tile_to_dst_init_short(2);
            copy_tile(2, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1); // px_r * py_i
            copy_tile_to_dst_init_short(3);
            copy_tile(3, 0, 2);
            copy_tile_to_dst_init_short(4);
            copy_tile(4, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2); // px_i * py_r
            add_binary_tile_init();
            add_binary_tile(1, 2, 1); // dst1 = s

            // dst2 = (fr*c - fi*s) * dw
            copy_tile_to_dst_init_short(0);
            copy_tile(0, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(2, 0, 2); // fr*c
            copy_tile_to_dst_init_short(1);
            copy_tile(1, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(3, 1, 3); // fi*s
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 2); // al_r
            copy_tile_to_dst_init_short(6);
            copy_tile(6, 0, 3); // dw
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2); // al_r * dw

            // dst0 = (fr*s + fi*c) * dw (reuse dst0 after fi*c)
            copy_tile_to_dst_init_short(1);
            copy_tile(1, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0); // fi*c
            copy_tile_to_dst_init_short(0);
            copy_tile(0, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1); // fr*s
            add_binary_tile_init();
            add_binary_tile(0, 1, 0); // al_i
            copy_tile_to_dst_init_short(6);
            copy_tile(6, 0, 3); // dw
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0); // al_i * dw

            tile_regs_commit();
            tile_regs_wait();
            if (f == 0 && F_FRAMES == 1) {
                cb_reserve_back(16, 1);
                cb_reserve_back(17, 1);
                pack_tile(2, 16);
                pack_tile(0, 17);
                tile_regs_release();
                cb_push_back(16, 1);
                cb_push_back(17, 1);
            } else if (f == 0) {
                cb_reserve_back(12, 1);
                cb_reserve_back(13, 1);
                pack_tile(2, 12);
                pack_tile(0, 13);
                tile_regs_release();
                cb_push_back(12, 1);
                cb_push_back(13, 1);
            } else {
                cb_reserve_back(14, 1);
                cb_reserve_back(15, 1);
                pack_tile(2, 14);
                pack_tile(0, 15);
                tile_regs_release();
                cb_push_back(14, 1);
                cb_push_back(15, 1);

                cb_wait_front(12, 1);
                cb_wait_front(13, 1);
                cb_wait_front(14, 1);
                cb_wait_front(15, 1);

                const uint32_t out_r_cb = (f == F_FRAMES - 1) ? 16 : 12;
                const uint32_t out_i_cb = (f == F_FRAMES - 1) ? 17 : 13;
                if (f == F_FRAMES - 1) {
                    cb_reserve_back(16, 1);
                    cb_reserve_back(17, 1);
                }

                tile_regs_acquire();
                copy_tile_to_dst_init_short(12);
                copy_tile(12, 0, 0);
                copy_tile_to_dst_init_short(14);
                copy_tile(14, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);

                copy_tile_to_dst_init_short(13);
                copy_tile(13, 0, 2);
                copy_tile_to_dst_init_short(15);
                copy_tile(15, 0, 3);
                add_binary_tile_init();
                add_binary_tile(2, 3, 2);

                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(12, 1);
                cb_pop_front(13, 1);
                cb_pop_front(14, 1);
                cb_pop_front(15, 1);
                if (f < F_FRAMES - 1) {
                    cb_reserve_back(12, 1);
                    cb_reserve_back(13, 1);
                }
                pack_tile(0, out_r_cb);
                pack_tile(2, out_i_cb);
                tile_regs_release();
                cb_push_back(out_r_cb, 1);
                cb_push_back(out_i_cb, 1);
            }

            cb_pop_front(0, 1);
            cb_pop_front(1, 1);
            cb_pop_front(2, 1);
            cb_pop_front(3, 1);
            cb_pop_front(4, 1);
            cb_pop_front(5, 1);
            cb_pop_front(6, 1);
        }
    }
}
