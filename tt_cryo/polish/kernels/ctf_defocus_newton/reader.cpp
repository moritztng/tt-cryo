#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr     = get_arg_val<uint32_t>(0);
    const uint32_t b_addr     = get_arg_val<uint32_t>(1);
    const uint32_t s0_addr    = get_arg_val<uint32_t>(2);
    const uint32_t c0_addr    = get_arg_val<uint32_t>(3);
    const uint32_t alpha_addr = get_arg_val<uint32_t>(4);
    const uint32_t dz_addr    = get_arg_val<uint32_t>(5);
    const uint32_t rt         = get_arg_val<uint32_t>(6);
    const uint32_t k_start    = get_arg_val<uint32_t>(7);
    const uint32_t k_len      = get_arg_val<uint32_t>(8);
    const uint32_t kt_total   = get_arg_val<uint32_t>(9);

    if (k_len == 0) return;

    constexpr uint32_t tile_bytes = 4096;
    constexpr auto a_args     = TensorAccessorArgs<0>();
    constexpr auto b_args     = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto s0_args    = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto c0_args    = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    constexpr auto alpha_args = TensorAccessorArgs<c0_args.next_compile_time_args_offset()>();
    constexpr auto dz_args    = TensorAccessorArgs<alpha_args.next_compile_time_args_offset()>();

    const auto a_acc     = TensorAccessor(a_args, a_addr, tile_bytes);
    const auto b_acc     = TensorAccessor(b_args, b_addr, tile_bytes);
    const auto s0_acc    = TensorAccessor(s0_args, s0_addr, tile_bytes);
    const auto c0_acc    = TensorAccessor(c0_args, c0_addr, tile_bytes);
    const auto alpha_acc = TensorAccessor(alpha_args, alpha_addr, tile_bytes);
    const auto dz_acc    = TensorAccessor(dz_args, dz_addr, tile_bytes);

    // Load dz tile once for this tile-row
    cb_reserve_back(5, 1);
    noc_async_read_tile(rt, dz_acc, get_write_ptr(5));
    noc_async_read_barrier();
    cb_push_back(5, 1);

    const uint32_t row_base = rt * kt_total;
    for (uint32_t i = 0; i < k_len; ++i) {
        const uint32_t kt = k_start + i;
        const uint32_t t = row_base + kt;

        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        cb_reserve_back(2, 1);
        cb_reserve_back(3, 1);
        cb_reserve_back(4, 1);

        noc_async_read_tile(t, a_acc, get_write_ptr(0));
        noc_async_read_tile(t, b_acc, get_write_ptr(1));
        noc_async_read_tile(t, s0_acc, get_write_ptr(2));
        noc_async_read_tile(t, c0_acc, get_write_ptr(3));
        noc_async_read_tile(kt, alpha_acc, get_write_ptr(4));
        noc_async_read_barrier();

        cb_push_back(0, 1);
        cb_push_back(1, 1);
        cb_push_back(2, 1);
        cb_push_back(3, 1);
        cb_push_back(4, 1);
    }
}
