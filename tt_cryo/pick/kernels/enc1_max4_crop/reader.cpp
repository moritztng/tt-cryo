// Feeds 4 polyphase tiles per valid (lt, tc) from local L1 HEIGHT_SHARDED enc1_poly_l1 output
// into cb_in for SFPU 4-way max in compute.cpp.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t nc_out = get_compile_time_arg_val(1);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tr_valid_start = get_common_arg_val<uint32_t>(1);
    const uint32_t tr_valid_end = get_common_arg_val<uint32_t>(2);

    const uint32_t core_tr_start = get_arg_val<uint32_t>(0);
    const uint32_t core_n_tr = get_arg_val<uint32_t>(1);
    if (core_n_tr == 0) return;

    const uint32_t in_cols = nc_out * 4u;
    const uint32_t stride_group_bytes = nc_out * 2048u;
    const uint64_t my_noc_base = get_noc_addr(in_addr);

    for (uint32_t lt = 0; lt < core_n_tr; ++lt) {
        const uint32_t tr = core_tr_start + lt;
        if (tr < tr_valid_start || tr >= tr_valid_end) continue;
        const uint64_t row_noc = my_noc_base + static_cast<uint64_t>(lt * in_cols * 2048u);
        for (uint32_t tc = 0; tc < nc_out; ++tc) {
            cb_reserve_back(cb_in, 4);
            uint32_t dst = get_write_ptr(cb_in);
            const uint64_t p0_noc = row_noc + static_cast<uint64_t>(tc * 2048u);
            noc_async_read(p0_noc, dst, 2048u);
            noc_async_read(p0_noc + stride_group_bytes, dst + 2048u, 2048u);
            noc_async_read(p0_noc + 2u * stride_group_bytes, dst + 4096u, 2048u);
            noc_async_read(p0_noc + 3u * stride_group_bytes, dst + 6144u, 2048u);
            noc_async_read_barrier();
            cb_push_back(cb_in, 4);
        }
    }
}
