#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t or_addr    = get_arg_val<uint32_t>(0);
    const uint32_t oi_addr    = get_arg_val<uint32_t>(1);
    const uint32_t rr_addr    = get_arg_val<uint32_t>(2);
    const uint32_t ri_addr    = get_arg_val<uint32_t>(3);
    const uint32_t dxr_addr   = get_arg_val<uint32_t>(4);
    const uint32_t dxi_addr   = get_arg_val<uint32_t>(5);
    const uint32_t dyr_addr   = get_arg_val<uint32_t>(6);
    const uint32_t dyi_addr   = get_arg_val<uint32_t>(7);
    const uint32_t sg_addr    = get_arg_val<uint32_t>(8);
    const uint32_t amask_addr = get_arg_val<uint32_t>(9);
    const uint32_t o0_addr    = get_arg_val<uint32_t>(10);
    const uint32_t o1_addr    = get_arg_val<uint32_t>(11);
    const uint32_t o2_addr    = get_arg_val<uint32_t>(12);
    const uint32_t o3_addr    = get_arg_val<uint32_t>(13);
    const uint32_t o4_addr    = get_arg_val<uint32_t>(14);
    const uint32_t o5_addr    = get_arg_val<uint32_t>(15);
    const uint32_t o6_addr    = get_arg_val<uint32_t>(16);
    const uint32_t o7_addr    = get_arg_val<uint32_t>(17);
    const uint32_t o8_addr    = get_arg_val<uint32_t>(18);
    const uint32_t k_start    = get_arg_val<uint32_t>(19);
    const uint32_t k_len      = get_arg_val<uint32_t>(20);
    const uint32_t p_tiles    = get_arg_val<uint32_t>(21);
    const uint32_t kt_total   = get_arg_val<uint32_t>(22);
    const uint32_t accum      = get_arg_val<uint32_t>(23);

    constexpr uint32_t tile_bytes = 4096;
    constexpr auto or_args    = TensorAccessorArgs<0>();
    constexpr auto oi_args    = TensorAccessorArgs<or_args.next_compile_time_args_offset()>();
    constexpr auto rr_args    = TensorAccessorArgs<oi_args.next_compile_time_args_offset()>();
    constexpr auto ri_args    = TensorAccessorArgs<rr_args.next_compile_time_args_offset()>();
    constexpr auto dxr_args   = TensorAccessorArgs<ri_args.next_compile_time_args_offset()>();
    constexpr auto dxi_args   = TensorAccessorArgs<dxr_args.next_compile_time_args_offset()>();
    constexpr auto dyr_args   = TensorAccessorArgs<dxi_args.next_compile_time_args_offset()>();
    constexpr auto dyi_args   = TensorAccessorArgs<dyr_args.next_compile_time_args_offset()>();
    constexpr auto sg_args    = TensorAccessorArgs<dyi_args.next_compile_time_args_offset()>();
    constexpr auto amask_args = TensorAccessorArgs<sg_args.next_compile_time_args_offset()>();
    constexpr auto o0_args    = TensorAccessorArgs<amask_args.next_compile_time_args_offset()>();
    constexpr auto o1_args    = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
    constexpr auto o2_args    = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();
    constexpr auto o3_args    = TensorAccessorArgs<o2_args.next_compile_time_args_offset()>();
    constexpr auto o4_args    = TensorAccessorArgs<o3_args.next_compile_time_args_offset()>();
    constexpr auto o5_args    = TensorAccessorArgs<o4_args.next_compile_time_args_offset()>();
    constexpr auto o6_args    = TensorAccessorArgs<o5_args.next_compile_time_args_offset()>();
    constexpr auto o7_args    = TensorAccessorArgs<o6_args.next_compile_time_args_offset()>();
    constexpr auto o8_args    = TensorAccessorArgs<o7_args.next_compile_time_args_offset()>();

    const auto or_acc    = TensorAccessor(or_args, or_addr, tile_bytes);
    const auto oi_acc    = TensorAccessor(oi_args, oi_addr, tile_bytes);
    const auto rr_acc    = TensorAccessor(rr_args, rr_addr, tile_bytes);
    const auto ri_acc    = TensorAccessor(ri_args, ri_addr, tile_bytes);
    const auto dxr_acc   = TensorAccessor(dxr_args, dxr_addr, tile_bytes);
    const auto dxi_acc   = TensorAccessor(dxi_args, dxi_addr, tile_bytes);
    const auto dyr_acc   = TensorAccessor(dyr_args, dyr_addr, tile_bytes);
    const auto dyi_acc   = TensorAccessor(dyi_args, dyi_addr, tile_bytes);
    const auto sg_acc    = TensorAccessor(sg_args, sg_addr, tile_bytes);
    const auto amask_acc = TensorAccessor(amask_args, amask_addr, tile_bytes);
    const auto o0_acc    = TensorAccessor(o0_args, o0_addr, tile_bytes);
    const auto o1_acc    = TensorAccessor(o1_args, o1_addr, tile_bytes);
    const auto o2_acc    = TensorAccessor(o2_args, o2_addr, tile_bytes);
    const auto o3_acc    = TensorAccessor(o3_args, o3_addr, tile_bytes);
    const auto o4_acc    = TensorAccessor(o4_args, o4_addr, tile_bytes);
    const auto o5_acc    = TensorAccessor(o5_args, o5_addr, tile_bytes);
    const auto o6_acc    = TensorAccessor(o6_args, o6_addr, tile_bytes);
    const auto o7_acc    = TensorAccessor(o7_args, o7_addr, tile_bytes);
    const auto o8_acc    = TensorAccessor(o8_args, o8_addr, tile_bytes);

    for (uint32_t i = 0; i < k_len; ++i) {
        const uint32_t kt = k_start + i;
        cb_reserve_back(9, 1);
        noc_async_read_tile(kt, amask_acc, get_write_ptr(9));
        noc_async_read_barrier();
        cb_push_back(9, 1);

        for (uint32_t rt = 0; rt < p_tiles; ++rt) {
            const uint32_t t = rt * kt_total + kt;
            for (uint32_t c = 0; c < 9; ++c) cb_reserve_back(c, 1);
            noc_async_read_tile(t, or_acc,  get_write_ptr(0));
            noc_async_read_tile(t, oi_acc,  get_write_ptr(1));
            noc_async_read_tile(t, rr_acc,  get_write_ptr(2));
            noc_async_read_tile(t, ri_acc,  get_write_ptr(3));
            noc_async_read_tile(t, dxr_acc, get_write_ptr(4));
            noc_async_read_tile(t, dxi_acc, get_write_ptr(5));
            noc_async_read_tile(t, dyr_acc, get_write_ptr(6));
            noc_async_read_tile(t, dyi_acc, get_write_ptr(7));
            noc_async_read_tile(t, sg_acc,  get_write_ptr(8));
            noc_async_read_barrier();
            for (uint32_t c = 0; c < 9; ++c) cb_push_back(c, 1);

            if (accum && rt == 0) {
                cb_reserve_back(12, 3);
                uint32_t wp = get_write_ptr(12);
                noc_async_read_tile(kt, o0_acc, wp);
                noc_async_read_tile(kt, o1_acc, wp + tile_bytes);
                noc_async_read_tile(kt, o2_acc, wp + 2 * tile_bytes);
                noc_async_read_barrier();
                cb_push_back(12, 3);

                cb_reserve_back(12, 3);
                wp = get_write_ptr(12);
                noc_async_read_tile(kt, o3_acc, wp);
                noc_async_read_tile(kt, o4_acc, wp + tile_bytes);
                noc_async_read_tile(kt, o5_acc, wp + 2 * tile_bytes);
                noc_async_read_barrier();
                cb_push_back(12, 3);

                cb_reserve_back(12, 3);
                wp = get_write_ptr(12);
                noc_async_read_tile(kt, o6_acc, wp);
                noc_async_read_tile(kt, o7_acc, wp + tile_bytes);
                noc_async_read_tile(kt, o8_acc, wp + 2 * tile_bytes);
                noc_async_read_barrier();
                cb_push_back(12, 3);
            }
        }
    }
}
