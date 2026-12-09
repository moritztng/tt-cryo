// Writer for box_downsample_tl_to_rm: writes bf16 ROW_MAJOR (H4, W4) rows directly to DRAM.
// Supports W4 = 1024 * OUT_TILES_PER_ROW (packs OUT_TILES_PER_ROW linear tiles into 1 row page).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t W4 = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    constexpr uint32_t ROW_BYTES = W4 * 2u;
    constexpr uint32_t OUT_TILES_PER_ROW = W4 >> 10;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y4_start = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);
    if (n_rows == 0u) return;

    const auto s_out = TensorAccessor(out_args, out_addr, ROW_BYTES);

    if constexpr (OUT_TILES_PER_ROW == 1u) {
        for (uint32_t ry = 0u; ry < n_rows; ++ry) {
            cb_wait_front(16, 1);
            noc_async_write_page(y4_start + ry, s_out, get_read_ptr(16));
            noc_async_writes_flushed();
            cb_pop_front(16, 1);
        }
    } else {
        cb_reserve_back(17, 1);
        const uint32_t row_buf = get_write_ptr(17);
        for (uint32_t ry = 0u; ry < n_rows; ++ry) {
            for (uint32_t ot = 0u; ot < OUT_TILES_PER_ROW; ++ot) {
                cb_wait_front(16, 1);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(get_read_ptr(16));
                uint32_t* dst = reinterpret_cast<uint32_t*>(row_buf + ot * 2048u);
                for (uint32_t i = 0u; i < 512u; ++i) dst[i] = src[i];
                cb_pop_front(16, 1);
            }
            noc_async_write_page(y4_start + ry, s_out, row_buf);
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
