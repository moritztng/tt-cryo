#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr  = get_arg_val<uint32_t>(0);
    const uint32_t b_addr  = get_arg_val<uint32_t>(1);
    const uint32_t m1_addr = get_arg_val<uint32_t>(2);
    const uint32_t m2_addr = get_arg_val<uint32_t>(3);
    const uint32_t m3_addr = get_arg_val<uint32_t>(4);
    const uint32_t m4_addr = get_arg_val<uint32_t>(5);
    const uint32_t start_t = get_arg_val<uint32_t>(6);
    const uint32_t num_t   = get_arg_val<uint32_t>(7);

    constexpr uint32_t tile_bytes = 4096;
    constexpr auto a_args  = TensorAccessorArgs<0>();
    constexpr auto b_args  = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();
    constexpr auto m3_args = TensorAccessorArgs<m2_args.next_compile_time_args_offset()>();
    constexpr auto m4_args = TensorAccessorArgs<m3_args.next_compile_time_args_offset()>();

    const auto a_acc  = TensorAccessor(a_args, a_addr, tile_bytes);
    const auto b_acc  = TensorAccessor(b_args, b_addr, tile_bytes);
    const auto m1_acc = TensorAccessor(m1_args, m1_addr, tile_bytes);
    const auto m2_acc = TensorAccessor(m2_args, m2_addr, tile_bytes);
    const auto m3_acc = TensorAccessor(m3_args, m3_addr, tile_bytes);
    const auto m4_acc = TensorAccessor(m4_args, m4_addr, tile_bytes);

    for (uint32_t i = 0; i < num_t; ++i) {
        const uint32_t t = start_t + i;
        cb_wait_front(16, 1);
        cb_wait_front(17, 1);
        cb_wait_front(18, 1);
        cb_wait_front(19, 1);
        cb_wait_front(20, 1);
        cb_wait_front(21, 1);

        noc_async_write_tile(t, a_acc, get_read_ptr(16));
        noc_async_write_tile(t, b_acc, get_read_ptr(17));
        noc_async_write_tile(t, m1_acc, get_read_ptr(18));
        noc_async_write_tile(t, m2_acc, get_read_ptr(19));
        noc_async_write_tile(t, m3_acc, get_read_ptr(20));
        noc_async_write_tile(t, m4_acc, get_read_ptr(21));
        noc_async_write_barrier();

        cb_pop_front(16, 1);
        cb_pop_front(17, 1);
        cb_pop_front(18, 1);
        cb_pop_front(19, 1);
        cb_pop_front(20, 1);
        cb_pop_front(21, 1);
    }
}
