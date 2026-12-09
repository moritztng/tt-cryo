// 2x2 box downsample reader: bf16 ROW_MAJOR (H, W) -> 4 bf16 TILE CBs for FPU/SFPU average
// producing TILE_LAYOUT (H/2, W1_DS2, W2_DS2) directly for 4D rfft2.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t W = get_compile_time_arg_val(1);
    constexpr uint32_t W1_DS2 = get_compile_time_arg_val(2);
    constexpr uint32_t W2_DS2 = get_compile_time_arg_val(3);
    constexpr auto src_args = TensorAccessorArgs<4>();

    constexpr uint32_t WT1 = W1_DS2 >> 5;
    constexpr uint32_t WT2 = W2_DS2 >> 5;
    constexpr uint32_t ROW_BYTES = W * 2u;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y2_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0u) return;

    const auto s_in = TensorAccessor(src_args, src_addr, ROW_BYTES);

    // Scratch CB 4 holds 2 source rows (2 * W * 2 bytes)
    cb_reserve_back(4, 2);
    const uint32_t row0_addr = get_write_ptr(4);
    const uint32_t row1_addr = row0_addr + ROW_BYTES;
    const uint32_t* const r0_u32 = reinterpret_cast<const uint32_t*>(row0_addr);
    const uint32_t* const r1_u32 = reinterpret_cast<const uint32_t*>(row1_addr);

    for (uint32_t ry = 0u; ry < n_rows; ++ry) {
        const uint32_t y2 = y2_start + ry;
        noc_async_read_page(2u * y2, s_in, row0_addr);
        noc_async_read_page(2u * y2 + 1u, s_in, row1_addr);
        noc_async_read_barrier();

        for (uint32_t tr = 0u; tr < WT1; ++tr) {
            for (uint32_t tc = 0u; tc < WT2; ++tc) {
                cb_reserve_back(0, 1);
                cb_reserve_back(1, 1);
                cb_reserve_back(2, 1);
                cb_reserve_back(3, 1);

                uint16_t* const t0 = reinterpret_cast<uint16_t*>(get_write_ptr(0));
                uint16_t* const t1 = reinterpret_cast<uint16_t*>(get_write_ptr(1));
                uint16_t* const t2 = reinterpret_cast<uint16_t*>(get_write_ptr(2));
                uint16_t* const t3 = reinterpret_cast<uint16_t*>(get_write_ptr(3));

                for (uint32_t face = 0u; face < 4u; ++face) {
                    const uint32_t f_r = face >> 1;
                    const uint32_t f_c = face & 1u;
                    const uint32_t r_base = (tr << 5) + (f_r << 4);
                    const uint32_t c_base = (tc << 5) + (f_c << 4);
                    const uint32_t f_off = face << 8;

                    for (uint32_t rf = 0u; rf < 16u; ++rf) {
                        const uint32_t ox_base = (r_base + rf) * W2_DS2 + c_base;
                        const uint32_t out_off = f_off + (rf << 4);
                        const uint32_t* const p0 = r0_u32 + ox_base;
                        const uint32_t* const p1 = r1_u32 + ox_base;
                        uint16_t* const d0 = t0 + out_off;
                        uint16_t* const d1 = t1 + out_off;
                        uint16_t* const d2 = t2 + out_off;
                        uint16_t* const d3 = t3 + out_off;

                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const uint32_t a = p0[k];
                            const uint32_t b = p1[k];
                            d0[k] = (uint16_t)(a & 0xFFFFu);
                            d1[k] = (uint16_t)(a >> 16);
                            d2[k] = (uint16_t)(b & 0xFFFFu);
                            d3[k] = (uint16_t)(b >> 16);
                        }
                    }
                }

                cb_push_back(0, 1);
                cb_push_back(1, 1);
                cb_push_back(2, 1);
                cb_push_back(3, 1);
            }
        }
    }
}
