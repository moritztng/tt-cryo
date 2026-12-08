// Fused slice(h_cur) + slice/pad/tilize(x0) + concat([h_s, x0_s_32], dim=3) reader kernel.
// Reads nc_h bfloat8_b tiles of h_cur and 32 pixels (256 bytes) of x0_wide per tile-row,
// scattering x0 into a zero-padded 32x32 bfloat16 RM tile for hardware FPU tilize -> bfloat8_b.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto x0_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = x0_args.next_compile_time_args_offset();
    constexpr uint32_t cb_h = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_x0_rm = get_compile_time_arg_val(base + 1);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(base + 2);
    constexpr uint32_t nc_h = get_compile_time_arg_val(base + 3);

    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t x0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t x0_row_bytes = get_common_arg_val<uint32_t>(2);  // hw * 4 * 2
    const uint32_t cg_per_row = get_common_arg_val<uint32_t>(3);    // hw / 32
    const uint32_t yi0 = get_common_arg_val<uint32_t>(4);

    const uint32_t tr_start = get_arg_val<uint32_t>(0);
    const uint32_t n_tr = get_arg_val<uint32_t>(1);
    if (n_tr == 0) return;

    const auto s_h = TensorAccessor(h_args, h_addr, 1088u);
    const auto s_x0 = TensorAccessor(x0_args, x0_addr, x0_row_bytes);

    cb_reserve_back(cb_scratch, 1);
    const uint32_t scratch_l1 = get_write_ptr(cb_scratch);

    uint32_t row = yi0 + (tr_start / cg_per_row);
    uint32_t cg = tr_start % cg_per_row;
    uint32_t g_tr = yi0 * cg_per_row + tr_start;

    for (uint32_t i = 0; i < n_tr; ++i) {
        cb_reserve_back(cb_h, nc_h);
        uint32_t h_dst = get_write_ptr(cb_h);
        const uint32_t h_page0 = g_tr * nc_h;
        for (uint32_t c = 0; c < nc_h; ++c) {
            noc_async_read_page(h_page0 + c, s_h, h_dst);
            h_dst += 1088u;
        }

        const uint64_t x0_noc = s_x0.get_noc_addr(row, cg << 8);
        noc_async_read(x0_noc, scratch_l1, 256u);

        cb_reserve_back(cb_x0_rm, 1);
        const uint32_t rm_l1 = get_write_ptr(cb_x0_rm);
        volatile uint32_t* dst32 = reinterpret_cast<volatile uint32_t*>(rm_l1);
        for (uint32_t k = 0; k < 512u; ++k) {
            dst32[k] = 0u;
        }

        noc_async_read_barrier();
        cb_push_back(cb_h, nc_h);

        const volatile uint32_t* src32 = reinterpret_cast<const volatile uint32_t*>(scratch_l1);
        for (uint32_t r = 0; r < 32u; ++r) {
            dst32[(r << 4) + 0u] = src32[(r << 1) + 0u];
            dst32[(r << 4) + 1u] = src32[(r << 1) + 1u];
        }
        cb_push_back(cb_x0_rm, 1);

        ++g_tr;
        ++cg;
        if (cg == cg_per_row) {
            cg = 0u;
            ++row;
        }
    }
}
