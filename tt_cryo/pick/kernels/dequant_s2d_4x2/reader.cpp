// Unrolled 32-bit uint8 -> bfloat16 LUT dequantization directly into HEIGHT_SHARDED L1 x_dev.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_lut = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_u8 = get_compile_time_arg_val(base + 1);

    constexpr uint32_t PAGE = 4096;
    const auto s_in = TensorAccessor(in_args, get_common_arg_val<uint32_t>(0), PAGE);
    const uint32_t dst_base = get_common_arg_val<uint32_t>(1);
    const uint32_t lut_page = get_common_arg_val<uint32_t>(2);
    const uint32_t total_bytes = get_common_arg_val<uint32_t>(3);

    const uint32_t byte_start = get_arg_val<uint32_t>(0);
    const uint32_t n_bytes = get_arg_val<uint32_t>(1);
    const uint32_t dst_byte_off = get_arg_val<uint32_t>(2);

    if (n_bytes == 0) return;

    cb_reserve_back(cb_lut, 1);
    cb_reserve_back(cb_u8, 1);
    const uint32_t lut_l1 = get_write_ptr(cb_lut);
    const uint32_t u8_l1 = get_write_ptr(cb_u8);

    noc_async_read(s_in.get_noc_addr(lut_page + ((byte_start >> 12) & 7u), 0), lut_l1, 512);

    uint32_t cur = byte_start;
    uint32_t rem = n_bytes;
    uint32_t buf_off = 0;
    while (rem > 0) {
        const uint32_t pg = cur >> 12;
        const uint32_t off = cur & 4095u;
        uint32_t chunk = 4096u - off;
        if (chunk > rem) chunk = rem;
        if (cur < total_bytes) {
            uint32_t valid = total_bytes - cur;
            if (chunk > valid) chunk = valid;
            noc_async_read(s_in.get_noc_addr(pg, off), u8_l1 + buf_off, chunk);
        }
        cur += chunk;
        buf_off += chunk;
        rem -= chunk;
    }
    noc_async_read_barrier();

    const uint16_t* lut = reinterpret_cast<const uint16_t*>(lut_l1);
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(u8_l1);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst_base + dst_byte_off);

    uint32_t valid_n = (byte_start < total_bytes) ? (total_bytes - byte_start) : 0;
    if (valid_n > n_bytes) valid_n = n_bytes;
    const uint32_t valid_w = valid_n >> 2;
    for (uint32_t i = 0; i < valid_w; ++i) {
        const uint32_t w = src32[i];
        const uint32_t a = lut[w & 0xffu];
        const uint32_t b = lut[(w >> 8) & 0xffu];
        const uint32_t c = lut[(w >> 16) & 0xffu];
        const uint32_t d = lut[w >> 24];
        dst32[2 * i] = a | (b << 16);
        dst32[2 * i + 1] = c | (d << 16);
    }
    const uint32_t total_w = n_bytes >> 2;
    for (uint32_t i = valid_w; i < total_w; ++i) {
        dst32[2 * i] = 0;
        dst32[2 * i + 1] = 0;
    }
}
