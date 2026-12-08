#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t or_addr   = get_arg_val<uint32_t>(0);
    const uint32_t oi_addr   = get_arg_val<uint32_t>(1);
    const uint32_t rr_addr   = get_arg_val<uint32_t>(2);
    const uint32_t ri_addr   = get_arg_val<uint32_t>(3);
    const uint32_t s0_addr   = get_arg_val<uint32_t>(4);
    const uint32_t c0_addr   = get_arg_val<uint32_t>(5);
    const uint32_t mask_addr = get_arg_val<uint32_t>(6);
    const uint32_t start_t   = get_arg_val<uint32_t>(7);
    const uint32_t num_t     = get_arg_val<uint32_t>(8);
    const uint32_t kt_total  = get_arg_val<uint32_t>(9);

    constexpr uint32_t tile_bytes = 4096;
    constexpr auto or_args   = TensorAccessorArgs<0>();
    constexpr auto oi_args   = TensorAccessorArgs<or_args.next_compile_time_args_offset()>();
    constexpr auto rr_args   = TensorAccessorArgs<oi_args.next_compile_time_args_offset()>();
    constexpr auto ri_args   = TensorAccessorArgs<rr_args.next_compile_time_args_offset()>();
    constexpr auto s0_args   = TensorAccessorArgs<ri_args.next_compile_time_args_offset()>();
    constexpr auto c0_args   = TensorAccessorArgs<s0_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<c0_args.next_compile_time_args_offset()>();

    const auto or_acc   = TensorAccessor(or_args, or_addr, tile_bytes);
    const auto oi_acc   = TensorAccessor(oi_args, oi_addr, tile_bytes);
    const auto rr_acc   = TensorAccessor(rr_args, rr_addr, tile_bytes);
    const auto ri_acc   = TensorAccessor(ri_args, ri_addr, tile_bytes);
    const auto s0_acc   = TensorAccessor(s0_args, s0_addr, tile_bytes);
    const auto c0_acc   = TensorAccessor(c0_args, c0_addr, tile_bytes);
    const auto mask_acc = TensorAccessor(mask_args, mask_addr, tile_bytes);

    for (uint32_t i = 0; i < num_t; ++i) {
        const uint32_t t = start_t + i;
        const uint32_t kt = t % kt_total;

        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        cb_reserve_back(2, 1);
        cb_reserve_back(3, 1);
        cb_reserve_back(4, 1);
        cb_reserve_back(5, 1);
        cb_reserve_back(6, 1);

        noc_async_read_tile(t, or_acc, get_write_ptr(0));
        noc_async_read_tile(t, oi_acc, get_write_ptr(1));
        noc_async_read_tile(t, rr_acc, get_write_ptr(2));
        noc_async_read_tile(t, ri_acc, get_write_ptr(3));
        noc_async_read_tile(t, s0_acc, get_write_ptr(4));
        noc_async_read_tile(t, c0_acc, get_write_ptr(5));
        noc_async_read_tile(kt, mask_acc, get_write_ptr(6));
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
