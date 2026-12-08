#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t o0_addr = get_arg_val<uint32_t>(0);
    const uint32_t o1_addr = get_arg_val<uint32_t>(1);
    const uint32_t o2_addr = get_arg_val<uint32_t>(2);
    const uint32_t o3_addr = get_arg_val<uint32_t>(3);
    const uint32_t o4_addr = get_arg_val<uint32_t>(4);
    const uint32_t o5_addr = get_arg_val<uint32_t>(5);
    const uint32_t o6_addr = get_arg_val<uint32_t>(6);
    const uint32_t k_start = get_arg_val<uint32_t>(7);
    const uint32_t k_len   = get_arg_val<uint32_t>(8);
    const uint32_t do_even = get_arg_val<uint32_t>(9);

    constexpr uint32_t tile_bytes = 4096;
    constexpr auto o0_args = TensorAccessorArgs<0>();
    constexpr auto o1_args = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
    constexpr auto o2_args = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();
    constexpr auto o3_args = TensorAccessorArgs<o2_args.next_compile_time_args_offset()>();
    constexpr auto o4_args = TensorAccessorArgs<o3_args.next_compile_time_args_offset()>();
    constexpr auto o5_args = TensorAccessorArgs<o4_args.next_compile_time_args_offset()>();
    constexpr auto o6_args = TensorAccessorArgs<o5_args.next_compile_time_args_offset()>();

    const auto o0_acc = TensorAccessor(o0_args, o0_addr, tile_bytes);
    const auto o1_acc = TensorAccessor(o1_args, o1_addr, tile_bytes);
    const auto o2_acc = TensorAccessor(o2_args, o2_addr, tile_bytes);
    const auto o3_acc = TensorAccessor(o3_args, o3_addr, tile_bytes);
    const auto o4_acc = TensorAccessor(o4_args, o4_addr, tile_bytes);
    const auto o5_acc = TensorAccessor(o5_args, o5_addr, tile_bytes);
    const auto o6_acc = TensorAccessor(o6_args, o6_addr, tile_bytes);

    for (uint32_t i = 0; i < k_len; ++i) {
        const uint32_t kt = k_start + i;
        cb_wait_front(16, 1);
        cb_wait_front(17, 1);
        noc_async_write_tile(kt, o0_acc, get_read_ptr(16));
        noc_async_write_tile(kt, o1_acc, get_read_ptr(17));
        if (do_even) {
            cb_wait_front(18, 1);
            cb_wait_front(19, 1);
            cb_wait_front(20, 1);
            cb_wait_front(21, 1);
            cb_wait_front(22, 1);
            noc_async_write_tile(kt, o2_acc, get_read_ptr(18));
            noc_async_write_tile(kt, o3_acc, get_read_ptr(19));
            noc_async_write_tile(kt, o4_acc, get_read_ptr(20));
            noc_async_write_tile(kt, o5_acc, get_read_ptr(21));
            noc_async_write_tile(kt, o6_acc, get_read_ptr(22));
        }
        noc_async_write_barrier();
        cb_pop_front(16, 1);
        cb_pop_front(17, 1);
        if (do_even) {
            cb_pop_front(18, 1);
            cb_pop_front(19, 1);
            cb_pop_front(20, 1);
            cb_pop_front(21, 1);
            cb_pop_front(22, 1);
        }
    }
}
