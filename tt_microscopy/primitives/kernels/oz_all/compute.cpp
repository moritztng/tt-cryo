// oz_all compute: computes all N Ozaki diagonals S_k = sum_{i+j=k} A_i @ B_j^T in L1 (cb_acc) across K runs,
// then runs the exact oz_combine Horner TwoSum epilogue in L1 and packs (hi, lo) directly to cb_hi / cb_lo.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t cb_a = 0, cb_b = 1, cb_e = 2, cb_acc = 24, cb_hi = 16, cb_lo = 17;
inline void ld_acc(uint32_t idx, uint32_t d) {
    copy_tile_to_dst_init_short(cb_acc);
    copy_tile(cb_acc, idx, d);
}
inline void add_t(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
inline void sub_t(uint32_t a, uint32_t b, uint32_t o) { sub_binary_tile_init(); sub_binary_tile(a, b, o); }
}  // namespace

void kernel_main() {
    constexpr uint32_t RB = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t KR = get_compile_time_arg_val(2);
    constexpr uint32_t NRUN = get_compile_time_arg_val(3);
    constexpr uint32_t N = get_compile_time_arg_val(4);
    constexpr uint32_t OG = (NB >= 2) ? 2 : 1;
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    mm_block_init(cb_a, cb_b, cb_acc, 1, OG, 1, KR);

    for (uint32_t u = 0; u < nu; ++u) {
        for (uint32_t run = 0; run < NRUN; ++run) {
            cb_wait_front(cb_a, N * RB * KR);
            for (uint32_t j = 0; j < N; ++j) {
                cb_wait_front(cb_b, KR * NB);
                const bool first = (run == 0 && j == 0);
                if (first) {
                    reconfig_data_format_srca(cb_acc, cb_b);
                    mm_block_init_short(cb_a, cb_b, 1, OG, 1, KR);
                }
                for (uint32_t i = 0; i < N - j; ++i) {
                    const uint32_t k = i + j;
                    for (uint32_t r = 0; r < RB; ++r) {
                        const uint32_t a_off = (i * RB + r) * KR;
                        const uint32_t acc_base = (k * RB + r) * NB;
                        for (uint32_t g = 0; g < NB; g += OG) {
                            tile_regs_acquire();
                            if (!first) {
                                mm_block_init_short(cb_a, cb_b, 1, OG, 1, KR);
                                reconfig_data_format_srca(cb_acc, cb_b);
                            }
                            for (uint32_t kk = 0; kk < KR; ++kk)
                                matmul_block(cb_a, cb_b, a_off + kk, kk * NB + g, 0, 1, OG, 1, KR);
                            if (!first) {
                                reconfig_data_format_srca(cb_b, cb_acc);
                                copy_tile_to_dst_init_short(cb_acc);
                                for (uint32_t t = 0; t < OG; ++t) copy_tile(cb_acc, acc_base + g + t, OG + t);
                                add_binary_tile_init();
                                for (uint32_t t = 0; t < OG; ++t) add_binary_tile(t, OG + t, t);
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t t = 0; t < OG; ++t) pack_tile<true>(t, cb_acc, acc_base + g + t);
                            tile_regs_release();
                        }
                    }
                }
                cb_pop_front(cb_b, KR * NB);
            }
            cb_pop_front(cb_a, N * RB * KR);
        }

        // Epilogue: oz_combine Horner TwoSum over k = 0 .. N-1 in L1
        reconfig_data_format_srca(cb_b, cb_acc);
        constexpr uint32_t L = 1, X = 2;
        for (uint32_t r = 0; r < RB; ++r) {
            for (uint32_t c = 0; c < NB; ++c) {
                const uint32_t rc = r * NB + c;
                cb_wait_front(cb_e, 1);
                tile_regs_acquire();
                uint32_t h = 0, t = 3;
                ld_acc(rc, h);
                sub_t(h, h, L);
                for (uint32_t k = 1; k < N; ++k) {
                    const uint32_t sk = k * RB * NB + rc;
                    add_t(h, h, h);
                    add_t(h, h, h);
                    add_t(L, L, L);
                    add_t(L, L, L);
                    ld_acc(sk, X);
                    add_t(h, X, t);
                    sub_t(t, X, X);
                    sub_t(h, X, h);
                    sub_t(t, X, X);
                    add_t(L, h, L);
                    ld_acc(sk, h);
                    sub_t(h, X, h);
                    add_t(L, h, L);
                    const uint32_t w = h; h = t; t = w;
                }
                copy_tile_to_dst_init_short(cb_e);
                copy_tile(cb_e, 0, X);
                mul_binary_tile_init();
                mul_binary_tile(h, X, h);
                mul_binary_tile(L, X, L);
                tile_regs_commit();
                cb_pop_front(cb_e, 1);
                tile_regs_wait();
                cb_reserve_back(cb_hi, 1);
                cb_reserve_back(cb_lo, 1);
                pack_tile(h, cb_hi);
                pack_tile(L, cb_lo);
                cb_push_back(cb_hi, 1);
                cb_push_back(cb_lo, 1);
                tile_regs_release();
            }
        }
    }
}
