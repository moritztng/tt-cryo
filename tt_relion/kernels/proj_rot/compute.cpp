// proj_rot compute. Per orientation, cb_c holds 6 broadcast tiles: PF*(e0, e1, e3, e4, e6, e7). Per chunk:
//   p_a = c_2a * x + c_2a+1 * y            (RELION's (e0 x + e1 y) * PF; PF = 2 is exact either way)
//   l = (p_x < 0); q_a = p_a - 2 l p_a     (Friedel flip, exact)
//   floor(q_a) -> cb_i, q_a - floor(q_a) -> cb_f;  raw p_x and r2 = p_x^2 + p_y^2 + p_z^2 -> cb_i (reader masks, flips im)
// then the same 14 fp32 SFPU lerps as proj_lerp on the reader's corner tiles. All arithmetic fp32 on the SFPU.
// T > 0, the direct squared difference: the chunk does not leave the core. cb_a brings the particle's sqrt(w) tile g
// and per translation t its image tiles a_t = g (S_t X) (re, im). d = g ref - a_t, and d_re^2 + d_im^2 is added to
// translation t's accumulator tile, lane by lane, over the orientation's chunks; the last chunk's sums go to the
// writer. Every term is positive, so the float32 lane sums carry the result to the rounding of their own adds.
// NG groups of T translations: cb_a brings each group's tiles in turn (g first in each), the chunk's g ref is made
// once, and cb_acc holds the groups' accumulators in order.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/comp.h"
#include "api/compute/eltwise_unary/rounding.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t cb_v = 0, cb_f = 1, cb_x = 4, cb_y = 5, cb_c = 6, cb_xy = 7, cb_i = 8, cb_p = 10, cb_q = 11,
                   cb_a = 13, cb_gb = 14, cb_acc = 15, cb_out = 16, cb_b = 17;

inline void cp(uint32_t cb, uint32_t t, uint32_t d) {
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, t, d);
}

inline void coords() {
    cb_wait_front(cb_xy, 2);
    cb_reserve_back(cb_p, 3);
    tile_regs_acquire();
    cp(cb_xy, 0, 0);
    cp(cb_c, 0, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 3, 0);
    cp(cb_xy, 1, 2);
    cp(cb_c, 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    cp(cb_xy, 0, 1);
    cp(cb_c, 2, 3);
    mul_binary_tile_init();
    mul_binary_tile(1, 3, 1);
    cp(cb_xy, 1, 2);
    cp(cb_c, 3, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_p);
    pack_tile(1, cb_p);
    tile_regs_release();

    tile_regs_acquire();
    cp(cb_xy, 0, 0);
    cp(cb_c, 4, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    cp(cb_xy, 1, 1);
    cp(cb_c, 5, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_p);
    tile_regs_release();
    cb_push_back(cb_p, 3);
    cb_pop_front(cb_xy, 2);

    cb_wait_front(cb_p, 3);
    cb_reserve_back(cb_q, 1);
    cb_reserve_back(cb_i, 5);
    cb_reserve_back(cb_f, 3);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_p);
    copy_tile(cb_p, 0, 0);
    copy_tile(cb_p, 0, 1);
    ltz_tile_init();
    ltz_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 2);
    add_binary_tile_init();
    add_binary_tile(2, 2, 2);
    sub_binary_tile_init();
    sub_binary_tile(1, 2, 3);
    sub_binary_tile(1, 2, 1);
    rounding_op_tile_init();
    floor_tile(3);
    sub_binary_tile_init();
    sub_binary_tile(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_q);
    pack_tile(1, cb_f);
    pack_tile(3, cb_i);
    tile_regs_release();
    cb_push_back(cb_q, 1);
    cb_wait_front(cb_q, 1);

    for (uint32_t a = 1; a < 3; ++a) {
        tile_regs_acquire();
        cp(cb_q, 0, 0);
        cp(cb_p, a, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 2);
        add_binary_tile_init();
        add_binary_tile(2, 2, 2);
        sub_binary_tile_init();
        sub_binary_tile(1, 2, 3);
        sub_binary_tile(1, 2, 1);
        rounding_op_tile_init();
        floor_tile(3);
        sub_binary_tile_init();
        sub_binary_tile(1, 3, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_f);
        pack_tile(3, cb_i);
        tile_regs_release();
    }
    cb_pop_front(cb_q, 1);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_p);
    copy_tile(cb_p, 0, 0);
    copy_tile(cb_p, 0, 1);
    copy_tile(cb_p, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    copy_tile(cb_p, 1, 2);
    copy_tile(cb_p, 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    copy_tile(cb_p, 2, 2);
    copy_tile(cb_p, 2, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_i);
    pack_tile(1, cb_i);
    tile_regs_release();
    cb_pop_front(cb_p, 3);
    cb_push_back(cb_f, 3);
    cb_push_back(cb_i, 5);
}

inline void lerps(uint32_t cb_o) {
    cb_wait_front(cb_v, 16);
    cb_wait_front(cb_f, 3);
    cb_reserve_back(cb_y, 4);
    for (uint32_t z = 0; z < 2; ++z) {
        for (uint32_t p = 0; p < 2; ++p) {
            const uint32_t base = 8 * z + p;
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_v);
            copy_tile(cb_v, base, 0);
            copy_tile(cb_v, base + 2, 1);
            copy_tile_to_dst_init_short(cb_f);
            copy_tile(cb_f, 0, 2);
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 3);
            copy_tile_to_dst_init_short(cb_v);
            copy_tile(cb_v, base + 4, 0);
            copy_tile(cb_v, base + 6, 1);
            sub_binary_tile_init();
            sub_binary_tile(1, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 1);
            copy_tile_to_dst_init_short(cb_f);
            copy_tile(cb_f, 1, 2);
            sub_binary_tile_init();
            sub_binary_tile(1, 3, 1);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(3, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_y);
            tile_regs_release();
        }
    }
    cb_push_back(cb_y, 4);
    cb_pop_front(cb_v, 16);
    cb_wait_front(cb_y, 4);
    cb_reserve_back(cb_o, 2);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_y);
    copy_tile(cb_y, 0, 0);
    copy_tile(cb_y, 2, 1);
    copy_tile_to_dst_init_short(cb_f);
    copy_tile(cb_f, 2, 2);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 3);
    copy_tile_to_dst_init_short(cb_y);
    copy_tile(cb_y, 1, 0);
    copy_tile(cb_y, 3, 1);
    sub_binary_tile_init();
    sub_binary_tile(1, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(3, cb_o);
    pack_tile(0, cb_o);
    tile_regs_release();
    cb_push_back(cb_o, 2);
    cb_pop_front(cb_y, 4);
    cb_pop_front(cb_f, 3);
}

inline void d2(uint32_t T, uint32_t NG, bool first, bool last) {
    cb_wait_front(cb_b, 2);
    cb_wait_front(cb_a, 2 * T + 1);
    cb_reserve_back(cb_gb, 2);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_b);
    copy_tile(cb_b, 0, 0);
    copy_tile(cb_b, 1, 1);
    cp(cb_a, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    mul_binary_tile(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gb);
    pack_tile(1, cb_gb);
    tile_regs_release();
    cb_push_back(cb_gb, 2);
    cb_pop_front(cb_b, 2);
    cb_wait_front(cb_gb, 2);
    const uint32_t cb_o = last ? cb_out : cb_acc;
    for (uint32_t g = 0; g < NG; ++g) {
        cb_wait_front(cb_a, 2 * T + 1);
        if (!first) cb_wait_front(cb_acc, T);
        cb_reserve_back(cb_o, T);
        for (uint32_t t = 0; t < T; ++t) {
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_gb);
            copy_tile(cb_gb, 0, 0);
            copy_tile(cb_gb, 1, 1);
            copy_tile_to_dst_init_short(cb_a);
            copy_tile(cb_a, 1 + 2 * t, 2);
            copy_tile(cb_a, 2 + 2 * t, 3);
            sub_binary_tile_init();
            sub_binary_tile(0, 2, 0);
            sub_binary_tile(1, 3, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 0, 0);
            mul_binary_tile(1, 1, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            if (!first) {
                cp(cb_acc, t, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_o);
            tile_regs_release();
        }
        cb_push_back(cb_o, T);
        if (!first) cb_pop_front(cb_acc, T);
        cb_pop_front(cb_a, 2 * T + 1);
    }
    cb_pop_front(cb_gb, 2);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    // AHEAD: the coordinates of chunk ch + 1 are made before the lerps of chunk ch, so the reader gathers the next
    // chunk's corners while the SFPU lerps this one (the CBs hold two chunks). The same operations on the same
    // values in another order. 0: one chunk at a time, reader and SFPU taking turns.
    constexpr uint32_t AHEAD = get_compile_time_arg_val(1);
    constexpr uint32_t DIRECT = get_compile_time_arg_val(2);
    const uint32_t no = get_arg_val<uint32_t>(1);
    const uint32_t T = DIRECT ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t NG = DIRECT ? get_arg_val<uint32_t>(4) : 0;
    binary_op_init_common(cb_xy, cb_c, cb_out);
    for (uint32_t o = 0; o < no; ++o) {
        cb_wait_front(cb_c, 6);
        if (AHEAD) coords();
        for (uint32_t ch = 0; ch < NC; ++ch) {
            if (!AHEAD || ch + 1 < NC) coords();
            lerps(T ? cb_b : cb_out);
            if (T) d2(T, NG, ch == 0, ch + 1 == NC);
        }
        cb_pop_front(cb_c, 6);
    }
}
