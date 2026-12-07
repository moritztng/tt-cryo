// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A fused 2D complex FFT on Blackhole, as a blocked matmul that never leaves L1.
//
// Both the image and the DFT matrix stay in L1 for the whole transform, so DRAM
// sees one read and one write per image. Uses all 4 fp32 DST accumulators per
// acquire (two adjacent complex output tiles j and j+1) to halve acquire/commit
// /pack sync barriers and reuse the shared LHS tile across both outputs.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr uint32_t cb_f = get_compile_time_arg_val(0);     // Fr, Fi, -Fi interleaved by 3
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);     // Xr, Xi interleaved by 2
    constexpr uint32_t cb_t = get_compile_time_arg_val(2);     // intermediate, same interleave
    constexpr uint32_t cb_o = get_compile_time_arg_val(3);     // output, drained by the writer
    constexpr uint32_t NT = get_compile_time_arg_val(4);       // tiles per side, box / 32
    constexpr uint32_t NIMG = get_compile_time_arg_val(5);     // images per core per launch

    constexpr uint32_t NPOS = NT * NT;          // complex tile positions in one image
    constexpr uint32_t NTILE = 2 * NPOS;        // real tiles in one image

    #define FR(m, j) (3 * ((m) * NT + (j)))
    #define FI(m, j) (3 * ((m) * NT + (j)) + 1)
    #define FN(m, j) (3 * ((m) * NT + (j)) + 2)
    #define XR(i, m) (2 * ((i) * NT + (m)))
    #define XI(i, m) (2 * ((i) * NT + (m)) + 1)

    cb_wait_front(cb_f, 3 * NPOS);              // the DFT matrix, read once per launch

    for (uint32_t img = 0; img < NIMG; ++img) {
        cb_wait_front(cb_x, NTILE);

        // Pass 1: transform along the last axis: T = X . F
        mm_init(cb_x, cb_f, cb_t, 0);
        for (uint32_t i = 0; i < NT; ++i) {
            for (uint32_t j = 0; j < NT; j += 2) {
                cb_reserve_back(cb_t, 4);
                tile_regs_acquire();
                for (uint32_t m = 0; m < NT; ++m) {
                    const uint32_t xr = XR(i, m);
                    const uint32_t xi = XI(i, m);
                    matmul_tiles(cb_x, cb_f, xr, FR(m, j), 0);
                    matmul_tiles(cb_x, cb_f, xi, FN(m, j), 0);
                    matmul_tiles(cb_x, cb_f, xr, FI(m, j), 1);
                    matmul_tiles(cb_x, cb_f, xi, FR(m, j), 1);
                    matmul_tiles(cb_x, cb_f, xr, FR(m, j + 1), 2);
                    matmul_tiles(cb_x, cb_f, xi, FN(m, j + 1), 2);
                    matmul_tiles(cb_x, cb_f, xr, FI(m, j + 1), 3);
                    matmul_tiles(cb_x, cb_f, xi, FR(m, j + 1), 3);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_t);
                pack_tile(1, cb_t);
                pack_tile(2, cb_t);
                pack_tile(3, cb_t);
                tile_regs_release();
                cb_push_back(cb_t, 4);
            }
        }

        // Pass 2: transform along the first axis: Y = F . T (T stays L1-resident)
        cb_wait_front(cb_t, NTILE);
        mm_init(cb_f, cb_t, cb_o, 0);
        for (uint32_t i = 0; i < NT; ++i) {
            for (uint32_t j = 0; j < NT; j += 2) {
                cb_reserve_back(cb_o, 4);
                tile_regs_acquire();
                for (uint32_t m = 0; m < NT; ++m) {
                    const uint32_t fr = FR(i, m);
                    const uint32_t fi = FI(i, m);
                    const uint32_t fn = FN(i, m);
                    matmul_tiles(cb_f, cb_t, fr, XR(m, j), 0);
                    matmul_tiles(cb_f, cb_t, fn, XI(m, j), 0);
                    matmul_tiles(cb_f, cb_t, fi, XR(m, j), 1);
                    matmul_tiles(cb_f, cb_t, fr, XI(m, j), 1);
                    matmul_tiles(cb_f, cb_t, fr, XR(m, j + 1), 2);
                    matmul_tiles(cb_f, cb_t, fn, XI(m, j + 1), 2);
                    matmul_tiles(cb_f, cb_t, fi, XR(m, j + 1), 3);
                    matmul_tiles(cb_f, cb_t, fr, XI(m, j + 1), 3);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_o);
                pack_tile(1, cb_o);
                pack_tile(2, cb_o);
                pack_tile(3, cb_o);
                tile_regs_release();
                cb_push_back(cb_o, 4);
            }
        }
        cb_pop_front(cb_t, NTILE);
        cb_pop_front(cb_x, NTILE);
    }
}
