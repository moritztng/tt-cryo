// 2x2 box downsample reader from TILE_LAYOUT (H2, W1_DS2, W2_DS2) -> linear 1024-pixel tiles
// for ROW_MAJOR (H2/2, W2_TOT/2) output (requires W4 = W2_TOT/2 is a multiple of 1024).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE uint32_t tile_elem_offset(uint32_t r_in_t, uint32_t c_in_t) {
    const uint32_t face = ((r_in_t >> 4) << 1) | (c_in_t >> 4);
    return (face << 8) + ((r_in_t & 15u) << 4) + (c_in_t & 15u);
}

void kernel_main() {
    constexpr uint32_t W1_DS2 = get_compile_time_arg_val(0);
    constexpr uint32_t W2_DS2 = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();

    constexpr uint32_t WT1 = W1_DS2 >> 5;
    constexpr uint32_t WT2 = W2_DS2 >> 5;
    constexpr uint32_t TILES_PER_ROW = WT1 * WT2;
    constexpr uint32_t W2_TOT = W1_DS2 * W2_DS2;
    constexpr uint32_t W4 = W2_TOT >> 1;
    constexpr uint32_t OUT_TILES_PER_ROW = W4 >> 10;  // W4 / 1024

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y4_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0u) return;

    const auto s_in = TensorAccessor(src_args, src_addr, 2048u);

    // Scratch CB 4 holds 2 rows of ds2 tiles (2 * TILES_PER_ROW * 2048 bytes)
    cb_reserve_back(4, 2u * TILES_PER_ROW);
    const uint32_t base_r0 = get_write_ptr(4);
    const uint32_t base_r1 = base_r0 + TILES_PER_ROW * 2048u;

    for (uint32_t ry = 0u; ry < n_rows; ++ry) {
        const uint32_t y4 = y4_start + ry;
        const uint32_t t0_base = (2u * y4) * TILES_PER_ROW;
        const uint32_t t1_base = (2u * y4 + 1u) * TILES_PER_ROW;
        for (uint32_t t = 0u; t < TILES_PER_ROW; ++t) {
            noc_async_read_tile(t0_base + t, s_in, base_r0 + t * 2048u);
            noc_async_read_tile(t1_base + t, s_in, base_r1 + t * 2048u);
        }
        noc_async_read_barrier();

        for (uint32_t ot = 0u; ot < OUT_TILES_PER_ROW; ++ot) {
            cb_reserve_back(0, 1);
            cb_reserve_back(1, 1);
            cb_reserve_back(2, 1);
            cb_reserve_back(3, 1);

            uint16_t* const d0 = reinterpret_cast<uint16_t*>(get_write_ptr(0));
            uint16_t* const d1 = reinterpret_cast<uint16_t*>(get_write_ptr(1));
            uint16_t* const d2 = reinterpret_cast<uint16_t*>(get_write_ptr(2));
            uint16_t* const d3 = reinterpret_cast<uint16_t*>(get_write_ptr(3));

            const uint32_t ox4_base = ot << 10;
            for (uint32_t k = 0u; k < 1024u; ++k) {
                const uint32_t ox2 = (ox4_base + k) << 1;
                const uint32_t r = ox2 / W2_DS2;
                const uint32_t c = ox2 - r * W2_DS2;
                const uint32_t tr = r >> 5;
                const uint32_t tc = c >> 5;
                const uint32_t tid = tr * WT2 + tc;
                const uint32_t off = tile_elem_offset(r & 31u, c & 31u);
                const uint16_t* const p0 = reinterpret_cast<const uint16_t*>(base_r0 + tid * 2048u) + off;
                const uint16_t* const p1 = reinterpret_cast<const uint16_t*>(base_r1 + tid * 2048u) + off;
                d0[k] = p0[0];
                d1[k] = p0[1];
                d2[k] = p1[0];
                d3[k] = p1[1];
            }

            cb_push_back(0, 1);
            cb_push_back(1, 1);
            cb_push_back(2, 1);
            cb_push_back(3, 1);
        }
    }
}
