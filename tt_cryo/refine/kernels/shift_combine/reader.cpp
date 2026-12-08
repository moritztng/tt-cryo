#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto c_args = TensorAccessorArgs<0>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto u_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();

    const uint32_t c_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t u_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t KT = get_common_arg_val<uint32_t>(4);
    const uint32_t KPT = get_common_arg_val<uint32_t>(5);
    const uint32_t NBT = get_common_arg_val<uint32_t>(6);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const auto c_gen = TensorAccessor(c_args, c_addr, 4096);
    const auto s_gen = TensorAccessor(s_args, s_addr, 4096);
    const auto u_gen = TensorAccessor(u_args, u_addr, 4096);
    const auto v_gen = TensorAccessor(v_args, v_addr, 4096);

    for (uint32_t u = first; u < first + count; ++u) {
        uint32_t rt = u / KPT;
        uint32_t kt = u % KPT;
        if (kt >= KT) continue;
        uint32_t nbt = rt % NBT;
        uint32_t cs_idx = rt * KT + kt;
        uint32_t uv_idx = nbt * KT + kt;
        cb_reserve_back(0, 1);
        cb_reserve_back(1, 1);
        cb_reserve_back(2, 1);
        cb_reserve_back(3, 1);
        noc_async_read_tile(cs_idx, c_gen, get_write_ptr(0));
        noc_async_read_tile(uv_idx, u_gen, get_write_ptr(1));
        noc_async_read_tile(cs_idx, s_gen, get_write_ptr(2));
        noc_async_read_tile(uv_idx, v_gen, get_write_ptr(3));
        noc_async_read_barrier();
        cb_push_back(0, 1);
        cb_push_back(1, 1);
        cb_push_back(2, 1);
        cb_push_back(3, 1);
    }
}
