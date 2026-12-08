#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t fr_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t fi_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t rr_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ri_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t start_t = get_arg_val<uint32_t>(0);
    const uint32_t num_t = get_arg_val<uint32_t>(1);

    constexpr uint32_t F_FRAMES = get_compile_time_arg_val(0);
    constexpr uint32_t S_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t FS_TILES = F_FRAMES * S_TILES;

    constexpr auto a0 = TensorAccessorArgs<2>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    constexpr auto a3 = TensorAccessorArgs<a2.next_compile_time_args_offset()>();

    const auto s_fr = TensorAccessor(a0, fr_addr, 4096);
    const auto s_fi = TensorAccessor(a1, fi_addr, 4096);
    const auto s_rr = TensorAccessor(a2, rr_addr, 4096);
    const auto s_ri = TensorAccessor(a3, ri_addr, 4096);

    for (uint32_t k = 0; k < num_t; ++k) {
        const uint32_t idx = start_t + k;
        const uint32_t p = idx / FS_TILES;
        const uint32_t s = idx % S_TILES;
        const uint32_t ref_idx = p * S_TILES + s;

        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        cb_reserve_back(2, 1);
        cb_reserve_back(3, 1);

        noc_async_read_tile(idx, s_fr, get_write_ptr(0));
        noc_async_read_tile(idx, s_fi, get_write_ptr(1));
        noc_async_read_tile(ref_idx, s_rr, get_write_ptr(2));
        noc_async_read_tile(ref_idx, s_ri, get_write_ptr(3));
        noc_async_read_barrier();

        cb_push_back(0, 1);
        cb_push_back(1, 1);
        cb_push_back(2, 1);
        cb_push_back(3, 1);
    }
}
