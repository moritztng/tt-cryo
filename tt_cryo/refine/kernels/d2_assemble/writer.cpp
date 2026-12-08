#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint32_t mul2_f32_bits(uint32_t u) {
    uint32_t e = (u >> 23) & 0xFFu;
    if (e > 0u && e < 0xFEu) return u + (1u << 23);
    if (e == 0u) return (u & 0x80000000u) | ((u & 0x7FFFFFu) << 1);
    return (e == 0xFEu) ? ((u & 0x80000000u) | 0x7F800000u) : u;
}

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr auto rmap_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t A0 = rmap_args.next_compile_time_args_offset();
    constexpr uint32_t OUT_RM = get_compile_time_arg_val(A0);
    constexpr uint32_t SCALE2 = get_compile_time_arg_val(A0 + 1);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rmap_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t RT = get_common_arg_val<uint32_t>(2);
    const uint32_t OT = get_common_arg_val<uint32_t>(3);
    const uint32_t NBT = get_common_arg_val<uint32_t>(4);
    const uint32_t TB = get_common_arg_val<uint32_t>(5);
    const uint32_t OP_BYTES = get_common_arg_val<uint32_t>(6);

    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    const uint32_t T = RT / NBT;
    const uint32_t NTG = (T + TB - 1) / TB;

    if constexpr (OUT_RM == 0) {
        const auto out_gen = TensorAccessor(out_args, out_addr, 4096);
        for (uint32_t u = first; u < first + count; ++u) {
            uint32_t tg = u % NTG;
            uint32_t rem = u / NTG;
            uint32_t ot = rem % OT;
            uint32_t nbt = rem / OT;
            uint32_t t0 = tg * TB;
            uint32_t t1 = t0 + TB;
            if (t1 > T) t1 = T;
            for (uint32_t t = t0; t < t1; ++t) {
                uint32_t rt = t * NBT + nbt;
                cb_wait_front(16, 1);
                if constexpr (SCALE2 != 0) {
                    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(get_read_ptr(16));
                    for (uint32_t i = 0; i < 1024; ++i) p[i] = mul2_f32_bits(p[i]);
                }
                noc_async_write_tile(rt * OT + ot, out_gen, get_read_ptr(16));
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
        }
    } else {
        const auto out_gen = TensorAccessor(out_args, out_addr, OP_BYTES);
        const auto rmap_gen = TensorAccessor(rmap_args, rmap_addr, 128);
        cb_reserve_back(26, 1);
        uint32_t rmap_l1 = get_write_ptr(26);
        volatile int32_t* rmap = reinterpret_cast<volatile int32_t*>(rmap_l1);
        cb_reserve_back(27, 1);
        uint32_t row_l1 = get_write_ptr(27);
        volatile uint32_t* row_buf = reinterpret_cast<volatile uint32_t*>(row_l1);

        for (uint32_t u = first; u < first + count; ++u) {
            uint32_t tg = u % NTG;
            uint32_t rem = u / NTG;
            uint32_t ot = rem % OT;
            uint32_t nbt = rem / OT;
            uint32_t t0 = tg * TB;
            uint32_t t1 = t0 + TB;
            if (t1 > T) t1 = T;
            uint32_t col_byte_off = ot * 128;

            for (uint32_t t = t0; t < t1; ++t) {
                uint32_t rt = t * NBT + nbt;
                noc_async_read_page(rt, rmap_gen, rmap_l1);
                cb_wait_front(16, 1);
                noc_async_read_barrier();
                const volatile uint32_t* tile = reinterpret_cast<const volatile uint32_t*>(get_read_ptr(16));

                for (uint32_t lr = 0; lr < 32; ++lr) {
                    int32_t dst_r = rmap[lr];
                    if (dst_r < 0) continue;
                    uint32_t f_left = (lr < 16) ? (lr * 16) : (512 + (lr - 16) * 16);
                    uint32_t f_right = f_left + 256;
                    uint32_t dst_off = lr * 32;
                    volatile uint32_t* rb = row_buf + dst_off;
                    if constexpr (SCALE2 != 0) {
                        for (uint32_t c = 0; c < 16; ++c) rb[c] = mul2_f32_bits(tile[f_left + c]);
                        for (uint32_t c = 0; c < 16; ++c) rb[16 + c] = mul2_f32_bits(tile[f_right + c]);
                    } else {
                        for (uint32_t c = 0; c < 16; ++c) rb[c] = tile[f_left + c];
                        for (uint32_t c = 0; c < 16; ++c) rb[16 + c] = tile[f_right + c];
                    }
                    uint64_t dst_noc = out_gen.get_noc_addr((uint32_t)dst_r, col_byte_off);
                    noc_async_write(row_l1 + dst_off * 4, dst_noc, 128);
                }
                noc_async_write_barrier();
                cb_pop_front(16, 1);
            }
        }
    }
}
