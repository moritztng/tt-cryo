// Fused TILE -> ROW_MAJOR border crop + 2x2 sub-phase split for Topaz dense s=8.
// Division-free incremental coordinate stepping across all 4 sub-phases.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr auto c0_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();
    constexpr auto c1_args = TensorAccessorArgs<c0_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = c1_args.next_compile_time_args_offset();
    constexpr uint32_t cb_id = get_compile_time_arg_val(base + 0);

    constexpr uint32_t TILE_BYTES = 2048;   // 32x32 bf16
    constexpr uint32_t ROW_BYTES = 256;     // 128 bf16
    constexpr uint32_t BATCH = 16;          // 16 pixels = 4 KB staging

    const auto s_in = TensorAccessor(in_args, get_common_arg_val<uint32_t>(0), TILE_BYTES);
    const auto s_c0 = TensorAccessor(c0_args, get_common_arg_val<uint32_t>(1), ROW_BYTES);
    const auto s_c1 = TensorAccessor(c1_args, get_common_arg_val<uint32_t>(2), ROW_BYTES);
    const uint32_t hw = get_common_arg_val<uint32_t>(3);
    const uint32_t crop = get_common_arg_val<uint32_t>(4);
    const uint32_t ch = get_common_arg_val<uint32_t>(5);
    const uint32_t cw = get_common_arg_val<uint32_t>(6);
    const uint32_t sub_px = ch * cw;
    const uint32_t half_px = 2 * sub_px;

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    cb_reserve_back(cb_id, BATCH);
    const uint32_t l1_base = get_write_ptr(cb_id);

    // One-time initial coordinate decomposition (zero divisions in inner loop)
    uint32_t sub = u0 / sub_px;
    uint32_t rem = u0 - sub * sub_px;
    uint32_t oy = rem / cw;
    uint32_t ox = rem - oy * cw;

    uint32_t u = u0;
    const uint32_t u_end = u0 + nu;
    while (u < u_end) {
        const uint32_t n = (u_end - u) < BATCH ? (u_end - u) : BATCH;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t sy = sub >> 1;
            const uint32_t sx = sub & 1u;
            const uint32_t iy = crop + (oy << 1) + sy;
            const uint32_t ix = crop + (ox << 1) + sx;
            const uint32_t p = iy * hw + ix;
            const uint32_t tr = p >> 5;
            const uint32_t r = p & 31u;
            const uint32_t face_off = ((r & 16u) ? 1024u : 0u) + ((r & 15u) << 5);
            const uint32_t dst = l1_base + k * ROW_BYTES;
            const uint32_t t_base = tr << 2;
            for (uint32_t ct = 0; ct < 4; ++ct) {
                const uint32_t tid = t_base + ct;
                noc_async_read(s_in.get_noc_addr(tid, face_off), dst + (ct << 6), 32);
                noc_async_read(s_in.get_noc_addr(tid, face_off + 512u), dst + (ct << 6) + 32u, 32);
            }
            if (++ox == cw) {
                ox = 0;
                if (++oy == ch) {
                    oy = 0;
                    ++sub;
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t idx = u + k;
            const uint32_t src = l1_base + k * ROW_BYTES;
            if (idx < half_px) {
                noc_async_write_page(idx, s_c0, src);
            } else {
                noc_async_write_page(idx - half_px, s_c1, src);
            }
        }
        noc_async_write_barrier();
        u += n;
    }
}
