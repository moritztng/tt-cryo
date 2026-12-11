// SPDX-FileCopyrightText: Copyright (c) 2026 Moritz Thüning
// SPDX-License-Identifier: MIT
//
// 4x4 box downsample reader:
//   src_rm : (H, W) bfloat16 ROW_MAJOR_LAYOUT (H % 64 == 0, W % 128 == 0)
//   Reads 4 source rows per output row, averages each 4x4 block in fixed/fp32
//   via the Compute core (or directly accumulates 4 rows -> 4 CB tiles for FPU),
//   Wait: even simpler & faster! For each output row oy (0..H/4-1):
//     Reads 4 consecutive source rows [4*oy .. 4*oy+3] into L1 scratch CB4 (4 * W * 2 B = 32 KB).
//     For each 1024-pixel output tile (w4 = W/4, 1 tile for W=4096):
//       Packs 4 horizontal/vertical sub-sums? No, 16 pixels per output pixel!
//       To use FPU at full speed without 16 CBs:
//         Reader packs 4x4 -> 4 tiles (cb0..cb3) where each tile holds 4 of the 16 pixels?
//         Wait: summing 4 bf16 numbers in RISCV soft-float is slow, whereas FPU adds 1024 elements in 128 cycles!
//         So we simply push 4 passes of 4 CBs (4 * 4 = 16 tiles) to Compute, and Compute accumulates all 16 in fp32 DST
//         and scales by 0.0625f!
//       And we pack in 4D-FFT TILE_LAYOUT order (face-major, col = (x4 / w2) * w2 + (x4 % w2))?
//       Even better: for W=4096 -> W/4=1024 -> w1=32, w2=32 -> 1 tile per row!
//       Wait: dst_tl has shape (H/4, w1_ds4, w2_ds4) = (1024, 32, 32) where each row oy IS 1 tile of 32x32!
//       AND dst_rm has shape (H/4, W/4) = (1024, 1024) ROW_MAJOR!
//       If Compute outputs dst_tl in TT tile order (four 16x16 faces), then Writer can write dst_tl directly
//       AND untile the 1024 elements into dst_rm (or we push 2 output tiles? No, Writer simply writes dst_tl
//       directly to DRAM AND scatters the 4 faces into a 2 KB L1 row buffer and writes dst_rm to DRAM!).
//       Total Writer DRAM writes per row = 2 KB + 2 KB = 4 KB! At 110 cores, 1024 rows = 9.3 rows/core = <0.4 ms!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t oy_start = get_arg_val<uint32_t>(0);
    const uint32_t n_orows  = get_arg_val<uint32_t>(1);

    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t W1 = get_compile_time_arg_val(2);  // e.g. 32
    constexpr uint32_t W2 = get_compile_time_arg_val(3);  // e.g. 32
    constexpr uint32_t W4 = W / 4;
    constexpr uint32_t W1T = W1 / 32;
    constexpr uint32_t W2T = W2 / 32;
    constexpr uint32_t ROW_BYTES = W * 2;

    constexpr auto src_args = TensorAccessorArgs<4>();
    const auto src_acc = TensorAccessor(src_args, src_addr, ROW_BYTES);

    const uint32_t scratch_addr = get_write_ptr(4);
    volatile tt_l1_ptr uint16_t* r0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch_addr);
    volatile tt_l1_ptr uint16_t* r1 = r0 + W;
    volatile tt_l1_ptr uint16_t* r2 = r1 + W;
    volatile tt_l1_ptr uint16_t* r3 = r2 + W;

    for (uint32_t i = 0; i < n_orows; ++i) {
        const uint32_t oy = oy_start + i;
        const uint32_t sy = oy * 4;

        // Read 4 source rows into L1 scratch
        noc_async_read_page(sy + 0, src_acc, scratch_addr + 0 * ROW_BYTES);
        noc_async_read_page(sy + 1, src_acc, scratch_addr + 1 * ROW_BYTES);
        noc_async_read_page(sy + 2, src_acc, scratch_addr + 2 * ROW_BYTES);
        noc_async_read_page(sy + 3, src_acc, scratch_addr + 3 * ROW_BYTES);
        noc_async_read_barrier();

        const volatile tt_l1_ptr uint16_t* rows[4] = {r0, r1, r2, r3};

        for (uint32_t tr = 0; tr < W1T; ++tr) {
            for (uint32_t tc = 0; tc < W2T; ++tc) {
                // Push 4 passes (one per source row dr=0..3), each pushing 4 CBs (dx=0..3)
                for (uint32_t dr = 0; dr < 4; ++dr) {
                    const volatile tt_l1_ptr uint16_t* rp = rows[dr];
                    cb_reserve_back(0, 1);
                    cb_reserve_back(1, 1);
                    cb_reserve_back(2, 1);
                    cb_reserve_back(3, 1);
                    uint16_t* o0 = reinterpret_cast<uint16_t*>(get_write_ptr(0));
                    uint16_t* o1 = reinterpret_cast<uint16_t*>(get_write_ptr(1));
                    uint16_t* o2 = reinterpret_cast<uint16_t*>(get_write_ptr(2));
                    uint16_t* o3 = reinterpret_cast<uint16_t*>(get_write_ptr(3));

                    for (uint32_t f = 0; f < 4; ++f) {
                        const uint32_t fr_off = (f >= 2) ? 16 : 0;
                        const uint32_t fc_off = (f & 1) ? 16 : 0;
                        const uint32_t f_base = f * 256;
                        for (uint32_t r = 0; r < 16; ++r) {
                            const uint32_t w1_idx = tr * 32 + fr_off + r;
                            const uint32_t row_off = f_base + r * 16;
                            const uint32_t x4_base = w1_idx * W2 + tc * 32 + fc_off;
                            for (uint32_t c = 0; c < 16; ++c) {
                                const uint32_t sx4 = (x4_base + c) * 4;
                                const uint32_t idx = row_off + c;
                                o0[idx] = rp[sx4 + 0];
                                o1[idx] = rp[sx4 + 1];
                                o2[idx] = rp[sx4 + 2];
                                o3[idx] = rp[sx4 + 3];
                            }
                        }
                    }
                    cb_push_back(0, 1);
                    cb_push_back(1, 1);
                    cb_push_back(2, 1);
                    cb_push_back(3, 1);
                }
            }
        }
    }
}
