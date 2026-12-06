#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void bcast_col0_to_tile(volatile uint32_t* dst, const volatile uint32_t* src) {
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t v = src[r * 16];
        uint32_t base0 = r * 16;
        uint32_t base1 = 256 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            dst[base0 + c] = v;
            dst[base1 + c] = v;
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t v = src[512 + r * 16];
        uint32_t base2 = 512 + r * 16;
        uint32_t base3 = 768 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            dst[base2 + c] = v;
            dst[base3 + c] = v;
        }
    }
}

static inline void bcast_row0_to_tile(volatile uint32_t* dst, const volatile uint32_t* src) {
    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t base0 = r * 16;
        uint32_t base1 = 256 + r * 16;
        uint32_t base2 = 512 + r * 16;
        uint32_t base3 = 768 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            uint32_t v0 = src[c];
            uint32_t v1 = src[256 + c];
            dst[base0 + c] = v0;
            dst[base2 + c] = v0;
            dst[base1 + c] = v1;
            dst[base3 + c] = v1;
        }
    }
}

void kernel_main() {
    constexpr auto ch_args = TensorAccessorArgs<0>();
    constexpr auto cl_args = TensorAccessorArgs<ch_args.next_compile_time_args_offset()>();
    constexpr auto nh_args = TensorAccessorArgs<cl_args.next_compile_time_args_offset()>();
    constexpr auto nl_args = TensorAccessorArgs<nh_args.next_compile_time_args_offset()>();
    constexpr auto nxh_args = TensorAccessorArgs<nl_args.next_compile_time_args_offset()>();
    constexpr auto nxl_args = TensorAccessorArgs<nxh_args.next_compile_time_args_offset()>();
    constexpr auto ph_args = TensorAccessorArgs<nxl_args.next_compile_time_args_offset()>();
    constexpr auto pl_args = TensorAccessorArgs<ph_args.next_compile_time_args_offset()>();
    const uint32_t HAS_PRIOR = get_common_arg_val<uint32_t>(12);

    const uint32_t ch_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t nh_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t nl_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t nxh_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t nxl_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t ph_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t pl_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t RT = get_common_arg_val<uint32_t>(8);
    const uint32_t OT = get_common_arg_val<uint32_t>(9);
    const uint32_t NBT = get_common_arg_val<uint32_t>(10);
    const uint32_t TB = get_common_arg_val<uint32_t>(11);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    constexpr uint32_t TILE_BYTES = 4096;
    const auto ch_gen = TensorAccessor(ch_args, ch_addr, TILE_BYTES);
    const auto cl_gen = TensorAccessor(cl_args, cl_addr, TILE_BYTES);
    const auto nh_gen = TensorAccessor(nh_args, nh_addr, TILE_BYTES);
    const auto nl_gen = TensorAccessor(nl_args, nl_addr, TILE_BYTES);
    const auto nxh_gen = TensorAccessor(nxh_args, nxh_addr, TILE_BYTES);
    const auto nxl_gen = TensorAccessor(nxl_args, nxl_addr, TILE_BYTES);
    const auto ph_gen = TensorAccessor(ph_args, ph_addr, TILE_BYTES);
    const auto pl_gen = TensorAccessor(pl_args, pl_addr, TILE_BYTES);

    cb_reserve_back(8, 1);
    volatile uint32_t* hp = reinterpret_cast<volatile uint32_t*>(get_write_ptr(8));
    for (uint32_t i = 0; i < 1024; ++i) hp[i] = 0x3f000000u;
    cb_push_back(8, 1);

    cb_reserve_back(9, 1);
    uint32_t scratch_addr = get_write_ptr(9);
    volatile uint32_t* scratch = reinterpret_cast<volatile uint32_t*>(scratch_addr);

    const uint32_t T = RT / NBT;
    const uint32_t NTG = (T + TB - 1) / TB;

    for (uint32_t u = first; u < first + count; ++u) {
        uint32_t tg = u % NTG;
        uint32_t rem = u / NTG;
        uint32_t ot = rem % OT;
        uint32_t nbt = rem / OT;
        uint32_t t0 = tg * TB;
        uint32_t t1 = t0 + TB;
        if (t1 > T) t1 = T;

        cb_reserve_back(2, 1);
        cb_reserve_back(3, 1);
        uint32_t nh_id = nbt * OT + ot;
        noc_async_read_tile(nh_id, nh_gen, get_write_ptr(2));
        noc_async_read_tile(nh_id, nl_gen, get_write_ptr(3));

        cb_reserve_back(4, 1);
        noc_async_read_tile(nbt, nxh_gen, scratch_addr);
        noc_async_read_barrier();
        bcast_col0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(4)), scratch);
        cb_push_back(2, 1);
        cb_push_back(3, 1);
        cb_push_back(4, 1);

        cb_reserve_back(5, 1);
        noc_async_read_tile(nbt, nxl_gen, scratch_addr);
        noc_async_read_barrier();
        bcast_col0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(5)), scratch);
        cb_push_back(5, 1);

        if (HAS_PRIOR) {
            cb_reserve_back(6, 1);
            noc_async_read_tile(ot, ph_gen, scratch_addr);
            noc_async_read_barrier();
            bcast_row0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(6)), scratch);
            cb_push_back(6, 1);

            cb_reserve_back(7, 1);
            noc_async_read_tile(ot, pl_gen, scratch_addr);
            noc_async_read_barrier();
            bcast_row0_to_tile(reinterpret_cast<volatile uint32_t*>(get_write_ptr(7)), scratch);
            cb_push_back(7, 1);
        }

        for (uint32_t t = t0; t < t1; ++t) {
            uint32_t rt = t * NBT + nbt;
            uint32_t cid = rt * OT + ot;
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            noc_async_read_tile(cid, ch_gen, get_write_ptr(0));
            noc_async_read_tile(cid, cl_gen, get_write_ptr(1));
            noc_async_read_barrier();
            cb_push_back(0, 1);
            cb_push_back(1, 1);
        }
    }
}
