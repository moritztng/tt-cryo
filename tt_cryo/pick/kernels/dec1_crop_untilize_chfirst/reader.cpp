// Fused s2i + halo crop + strip scatter + transpose(-2,-1) + untilize for dec1 d2_l1 output:
// out_s HEIGHT_SHARDED L1 TILE (1, 1, sh_s*hw, 4) bf16 -> out_rm DRAM RM (1, 1, 4, hh*hw) bf16.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_buf0 = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_buf1 = get_compile_time_arg_val(base + 1);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_row_bytes = get_common_arg_val<uint32_t>(2);   // hh * hw * 2
    const uint32_t tr_valid_start = get_common_arg_val<uint32_t>(3);  // t0 * (hw / 32)
    const uint32_t tr_valid_end = get_common_arg_val<uint32_t>(4);    // t1 * (hw / 32)
    const uint32_t out_tr_base = get_common_arg_val<uint32_t>(5);     // out_y0 * (hw / 32)

    const uint32_t core_tr_start = get_arg_val<uint32_t>(0);
    const uint32_t core_n_tr = get_arg_val<uint32_t>(1);
    if (core_n_tr == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, out_row_bytes);

    cb_reserve_back(cb_buf0, 1);
    cb_reserve_back(cb_buf1, 1);
    const uint32_t l1_buf[2] = {get_write_ptr(cb_buf0), get_write_ptr(cb_buf1)};

    uint32_t bidx = 0u;
    bool has_in_flight = false;

    for (uint32_t lt = 0; lt < core_n_tr; ++lt) {
        const uint32_t tr = core_tr_start + lt;
        if (tr < tr_valid_start || tr >= tr_valid_end) continue;
        const uint32_t out_tr = out_tr_base + (tr - tr_valid_start);

        const uint16_t* __restrict__ tile = reinterpret_cast<const uint16_t*>(in_addr + lt * 2048u);
        const uint32_t dst_addr = l1_buf[bidx];
        uint16_t* __restrict__ dst = reinterpret_cast<uint16_t*>(dst_addr);

        // Extract 4 channels x 32 pixels from Face 0 (rows 0..15) and Face 2 (rows 16..31).
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t f0 = r << 4;
            const uint32_t f2 = 512u + f0;
            dst[0u + r] = tile[f0 + 0u];
            dst[32u + r] = tile[f0 + 1u];
            dst[64u + r] = tile[f0 + 2u];
            dst[96u + r] = tile[f0 + 3u];
            dst[16u + r] = tile[f2 + 0u];
            dst[48u + r] = tile[f2 + 1u];
            dst[80u + r] = tile[f2 + 2u];
            dst[112u + r] = tile[f2 + 3u];
        }

        if (has_in_flight) {
            noc_async_write_barrier();
        }
        const uint32_t byte_off = out_tr << 6;
        noc_async_write(dst_addr + 0u, s_out.get_noc_addr(0u, byte_off), 64u);
        noc_async_write(dst_addr + 64u, s_out.get_noc_addr(1u, byte_off), 64u);
        noc_async_write(dst_addr + 128u, s_out.get_noc_addr(2u, byte_off), 64u);
        noc_async_write(dst_addr + 192u, s_out.get_noc_addr(3u, byte_off), 64u);
        has_in_flight = true;
        bidx ^= 1u;
    }
    if (has_in_flight) {
        noc_async_write_barrier();
    }
}
