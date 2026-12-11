// 210/220-RISC pure-DMA copy: DRAM ROW_MAJOR (B, 4096) bf16 -> L1 HEIGHT_SHARDED (1, 1, B*512, 8) bf16.
// Each DRAM page is 1 image (512 rows * 16 bytes = 8192 bytes); each RISC issues 2-3 large NOC reads.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto in_args = TensorAccessorArgs<0>();
    constexpr uint32_t PAGE_BYTES = 8192u;  // 512 rows * 16 bytes

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_l1_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t local_row = get_arg_val<uint32_t>(0);
    const uint32_t global_row = get_arg_val<uint32_t>(1);
    const uint32_t n_rows = get_arg_val<uint32_t>(2);
    if (n_rows == 0) return;

    const auto s_in = TensorAccessor(in_args, in_addr, PAGE_BYTES);

    uint32_t r = global_row;
    uint32_t dst = out_l1_addr + (local_row << 4);
    uint32_t rem = n_rows;

    while (rem > 0) {
        const uint32_t page = r >> 9;
        const uint32_t off_rows = r & 511u;
        uint32_t take = 512u - off_rows;
        if (take > rem) take = rem;
        noc_async_read(s_in.get_noc_addr(page, off_rows << 4), dst, take << 4);
        r += take;
        dst += (take << 4);
        rem -= take;
    }
    noc_async_read_barrier();
}
