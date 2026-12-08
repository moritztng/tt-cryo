#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t fr_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t fi_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pxr_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pxi_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t pyr_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t pyi_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t dw_addr = get_common_arg_val<uint32_t>(6);

    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr uint32_t F_FRAMES = get_compile_time_arg_val(0);
    constexpr uint32_t TW = get_compile_time_arg_val(1);
    constexpr uint32_t TN = get_compile_time_arg_val(2);
    constexpr uint32_t S_TILES = TW * TN;

    constexpr auto a0 = TensorAccessorArgs<3>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();
    constexpr auto a4 = TensorAccessorArgs<a3.next_compile_time_args_offset()>();
    constexpr auto a5 = TensorAccessorArgs<a4.next_compile_time_args_offset()>();
    constexpr auto a6 = TensorAccessorArgs<a5.next_compile_time_args_offset()>();

    const auto s_fr = TensorAccessor(a0, fr_addr, 4096);
    const auto s_fi = TensorAccessor(a1, fi_addr, 4096);
    const auto s_pxr = TensorAccessor(a2, pxr_addr, 4096);
    const auto s_pxi = TensorAccessor(a3, pxi_addr, 4096);
    const auto s_pyr = TensorAccessor(a4, pyr_addr, 4096);
    const auto s_pyi = TensorAccessor(a5, pyi_addr, 4096);
    const auto s_dw = TensorAccessor(a6, dw_addr, 4096);

    for (uint32_t k = 0; k < num_t; ++k) {
        const uint32_t out_idx = start_t + k;
        const uint32_t p = out_idx / S_TILES;
        const uint32_t s = out_idx % S_TILES;
        const uint32_t tw = s / TN;
        const uint32_t tn = s % TN;

        const uint32_t pf_base = p * F_FRAMES;
        for (uint32_t f = 0; f < F_FRAMES; ++f) {
            const uint32_t pf = pf_base + f;
            const uint32_t f_idx = pf * S_TILES + s;
            const uint32_t px_idx = pf * TW + tw;
            const uint32_t py_idx = pf * TN + tn;
            const uint32_t dw_idx = f * S_TILES + s;

            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            cb_reserve_back(2, 1);
            cb_reserve_back(3, 1);
            cb_reserve_back(4, 1);
            cb_reserve_back(5, 1);
            cb_reserve_back(6, 1);

            noc_async_read_tile(f_idx, s_fr, get_write_ptr(0));
            noc_async_read_tile(f_idx, s_fi, get_write_ptr(1));
            noc_async_read_tile(px_idx, s_pxr, get_write_ptr(2));
            noc_async_read_tile(px_idx, s_pxi, get_write_ptr(3));
            noc_async_read_tile(py_idx, s_pyr, get_write_ptr(4));
            noc_async_read_tile(py_idx, s_pyi, get_write_ptr(5));
            noc_async_read_tile(dw_idx, s_dw, get_write_ptr(6));
            noc_async_read_barrier();

            cb_push_back(0, 1);
            cb_push_back(1, 1);
            cb_push_back(2, 1);
            cb_push_back(3, 1);
            cb_push_back(4, 1);
            cb_push_back(5, 1);
            cb_push_back(6, 1);
        }
    }
}
