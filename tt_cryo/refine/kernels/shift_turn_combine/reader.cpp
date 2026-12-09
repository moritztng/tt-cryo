// shift_turn_combine reader:
// Per core, handles units u in [first, first + count) where each unit is (rt_group, kt):
//   rt_group owns row tiles [rt0, rt0 + rlen) (rlen <= rt_blk <= 32).
// For each distinct rt_group visited by this core, expands params[rt] (128 fp32: a[32], b[32], da[32], db[32])
// into 4 row-broadcast tiles in cb_par ONCE, then streams (x, y, U, V) across kt tiles with maximum L1 reuse.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void expand_row_bcast(const uint32_t* src32, uint32_t* dst_tile) {
    // TT 32x32 tile has 4 16x16 faces:
    // face 0 (offset   0): rows  0..15, cols  0..15
    // face 1 (offset 256): rows  0..15, cols 16..31
    // face 2 (offset 512): rows 16..31, cols  0..15
    // face 3 (offset 768): rows 16..31, cols 16..31
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t v0 = src32[r];
        const uint32_t v1 = src32[16 + r];
        uint32_t* f0 = dst_tile + r * 16;
        uint32_t* f1 = f0 + 256;
        uint32_t* f2 = f0 + 512;
        uint32_t* f3 = f0 + 768;
        for (uint32_t c = 0; c < 16; ++c) {
            f0[c] = v0;
            f1[c] = v0;
            f2[c] = v1;
            f3[c] = v1;
        }
    }
}

void kernel_main() {
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto u_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t u_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t RT = get_common_arg_val<uint32_t>(5);
    const uint32_t KT = get_common_arg_val<uint32_t>(6);
    const uint32_t KPT = get_common_arg_val<uint32_t>(7);
    const uint32_t NBT = get_common_arg_val<uint32_t>(8);
    const uint32_t RT_BLK = get_common_arg_val<uint32_t>(9);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const auto x_gen = TensorAccessor(x_args, x_addr, 4096);
    const auto y_gen = TensorAccessor(y_args, y_addr, 4096);
    const auto u_gen = TensorAccessor(u_args, u_addr, 4096);
    const auto v_gen = TensorAccessor(v_args, v_addr, 4096);
    const auto p_gen = TensorAccessor(p_args, p_addr, 512);

    constexpr uint32_t cb_xy = 0, cb_uv = 1, cb_par = 2, cb_pbuf = 3;
    const uint32_t pbuf_l1 = get_write_ptr(cb_pbuf);
    const uint32_t* pbuf = reinterpret_cast<const uint32_t*>(pbuf_l1);

    uint32_t loaded_rg = 0xffffffffu;
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t rg = u / KPT;
        const uint32_t kt = u % KPT;
        const uint32_t rt0 = rg * RT_BLK;
        const uint32_t rlen = (rt0 + RT_BLK <= RT) ? RT_BLK : (RT - rt0);

        if (rg != loaded_rg) {
            // Signal compute to pop previous cb_par tiles if any: compute tracks rg identically
            cb_reserve_back(cb_par, 4 * rlen);
            uint32_t* par_dst = reinterpret_cast<uint32_t*>(get_write_ptr(cb_par));
            for (uint32_t r = 0; r < rlen; ++r) {
                noc_async_read_page(rt0 + r, p_gen, pbuf_l1 + r * 512);
            }
            noc_async_read_barrier();
            for (uint32_t r = 0; r < rlen; ++r) {
                const uint32_t* pr = pbuf + r * 128;
                expand_row_bcast(pr + 0,  par_dst + (4 * r + 0) * 1024);
                expand_row_bcast(pr + 32, par_dst + (4 * r + 1) * 1024);
                expand_row_bcast(pr + 64, par_dst + (4 * r + 2) * 1024);
                expand_row_bcast(pr + 96, par_dst + (4 * r + 3) * 1024);
            }
            cb_push_back(cb_par, 4 * rlen);
            loaded_rg = rg;
        }

        if (kt >= KT) continue;

        cb_reserve_back(cb_xy, 2);
        const uint32_t xy_l1 = get_write_ptr(cb_xy);
        noc_async_read_tile(kt, x_gen, xy_l1);
        noc_async_read_tile(kt, y_gen, xy_l1 + 4096);
        if (NBT == 1) {
            cb_reserve_back(cb_uv, 2);
            const uint32_t uv_l1 = get_write_ptr(cb_uv);
            noc_async_read_tile(kt, u_gen, uv_l1);
            noc_async_read_tile(kt, v_gen, uv_l1 + 4096);
            noc_async_read_barrier();
            cb_push_back(cb_xy, 2);
            cb_push_back(cb_uv, 2);
        } else {
            noc_async_read_barrier();
            cb_push_back(cb_xy, 2);
            for (uint32_t r = 0; r < rlen; ++r) {
                const uint32_t nbt = (rt0 + r) % NBT;
                const uint32_t uv_idx = nbt * KT + kt;
                cb_reserve_back(cb_uv, 2);
                const uint32_t uv_l1 = get_write_ptr(cb_uv);
                noc_async_read_tile(uv_idx, u_gen, uv_l1);
                noc_async_read_tile(uv_idx, v_gen, uv_l1 + 4096);
                noc_async_read_barrier();
                cb_push_back(cb_uv, 2);
            }
        }
    }
}
