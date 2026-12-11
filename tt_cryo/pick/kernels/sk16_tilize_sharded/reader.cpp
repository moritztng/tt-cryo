// Division-free fused sharded_to_interleaved + permute(16, B, 512) + tilize directly from conv8
// HEIGHT_SHARDED L1 ROW_MAJOR (B*64, 128) bf16 into TILE_LAYOUT L1 interleaved (16, B, 512) bf16.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    constexpr uint32_t base = out_args.next_compile_time_args_offset();
    constexpr uint32_t cb_t0 = get_compile_time_arg_val(base + 0);
    constexpr uint32_t cb_t1 = get_compile_time_arg_val(base + 1);

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t B_tiles = get_common_arg_val<uint32_t>(2);      // ceil(B / 32)
    const uint32_t shard_h = get_common_arg_val<uint32_t>(3);      // rows per core (e.g. 128, >= 64)
    const uint32_t B_rows  = get_common_arg_val<uint32_t>(4);      // exact B

    const uint32_t t_start = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles = get_arg_val<uint32_t>(1);
    if (n_tiles == 0) return;

    const auto s_out = TensorAccessor(out_args, out_addr, 2048u);

    cb_reserve_back(cb_t0, 1);
    cb_reserve_back(cb_t1, 1);
    const uint32_t l1_buf[2] = {get_write_ptr(cb_t0), get_write_ptr(cb_t1)};

    const uint32_t tiles_per_sk = B_tiles * 16u;

    auto issue_tile_reads = [&](uint32_t tid, uint32_t l1_dst) {
        const uint32_t sk = tid / tiles_per_sk;
        const uint32_t rem = tid - sk * tiles_per_sk;
        const uint32_t bm = rem >> 4;
        const uint32_t kn = rem & 15u;
        const uint32_t pos = (sk << 2) | (kn >> 2);
        const uint32_t col_off = (kn & 3u) << 6;  // 0, 64, 128, 192
        const uint32_t row0 = (bm << 11) + pos;   // (bm * 32) * 64 + pos
        uint32_t cid = row0 / shard_h;
        uint32_t lrow = row0 - cid * shard_h;
        const uint32_t b_base = bm << 5;
        for (uint32_t r = 0; r < 16; ++r) {
            if (b_base + r < B_rows) {
                const uint32_t xy = get_common_arg_val<uint32_t>(5u + cid);
                const uint64_t addr0 = get_noc_addr(xy & 0xffffu, xy >> 16, in_addr + (lrow << 8) + col_off);
                noc_async_read(addr0, l1_dst + (r << 5), 32);
                noc_async_read(addr0 + 32, l1_dst + 512u + (r << 5), 32);
            }
            lrow += 64u;
            if (lrow >= shard_h) { lrow -= shard_h; ++cid; }
        }
        for (uint32_t r = 0; r < 16; ++r) {
            if (b_base + 16u + r < B_rows) {
                const uint32_t xy = get_common_arg_val<uint32_t>(5u + cid);
                const uint64_t addr0 = get_noc_addr(xy & 0xffffu, xy >> 16, in_addr + (lrow << 8) + col_off);
                noc_async_read(addr0, l1_dst + 1024u + (r << 5), 32);
                noc_async_read(addr0 + 32, l1_dst + 1536u + (r << 5), 32);
            }
            lrow += 64u;
            if (lrow >= shard_h) { lrow -= shard_h; ++cid; }
        }
    };

    issue_tile_reads(t_start, l1_buf[0]);
    for (uint32_t i = 0; i < n_tiles; ++i) {
        const uint32_t cur = i & 1u;
        const uint32_t nxt = cur ^ 1u;
        noc_async_read_barrier();
        if (i + 1 < n_tiles) {
            issue_tile_reads(t_start + i + 1, l1_buf[nxt]);
        }
        noc_async_write_page(t_start + i, s_out, l1_buf[cur]);
        if (i + 1 < n_tiles) {
            noc_async_write_barrier();
        }
    }
    noc_async_write_barrier();
}
