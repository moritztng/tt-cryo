// Direct-to-L1 HEIGHT_SHARDED strip slice: x0_wide (1, 1, hh0, hw0*4) bf16 DRAM [yi0:yi1]
// -> HEIGHT_SHARDED L1 (1, 1, sh_e * hw0, 4) bf16 ROW_MAJOR (16-byte aligned per pixel row).
// Eliminates both DRAM intermediate + ttnn.reshape copy and conv2d interleaved_to_sharded.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = in_args.next_compile_time_args_offset();
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(base + 0);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t hw0 = get_common_arg_val<uint32_t>(2);
    const uint32_t yi0 = get_common_arg_val<uint32_t>(3);
    const uint32_t row_bytes = hw0 * 8u;

    const uint32_t px_start = get_arg_val<uint32_t>(0);
    const uint32_t n_px = get_arg_val<uint32_t>(1);
    if (n_px == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, row_bytes);

    cb_reserve_back(cb_tmp, 1);
    const uint32_t l1_tmp = get_write_ptr(cb_tmp);

    uint32_t r = px_start / hw0;
    uint32_t c = px_start - r * hw0;
    uint32_t rem = n_px;
    uint64_t* dst = reinterpret_cast<uint64_t*>(out_addr);

    while (rem > 0) {
        const uint32_t avail = hw0 - c;
        const uint32_t take = (rem < avail) ? rem : avail;
        // Read contiguous pixel span from DRAM row into L1 scratch
        noc_async_read(s_in.get_noc_addr(yi0 + r, c * 8u), l1_tmp, take * 8u);
        noc_async_read_barrier();
        const uint64_t* src = reinterpret_cast<const uint64_t*>(l1_tmp);
        for (uint32_t k = 0; k < take; ++k) {
            dst[2u * k] = src[k];
            dst[2u * k + 1u] = 0ULL;
        }
        dst += 2u * take;
        rem -= take;
        r += 1u;
        c = 0u;
    }
}
