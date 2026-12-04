// direct_pages reader: per (particle p, chunk c) unit, reads pixel (x, y) tiles, image (re, im) tiles,
// and particle p's translation parameters (a, b, da, db per translation + optional zero-mask index) for compute,
// and forwards g = sqrt(w) directly to writer via cb_g.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto xy_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<xy_args.next_compile_time_args_offset()>();
    constexpr auto par_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_in = 0, cb_par = 1, cb_g = 3;
    constexpr uint32_t PAGE = 4096;

    const uint32_t xy_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t par_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t NC = get_common_arg_val<uint32_t>(4);
    const uint32_t N = get_common_arg_val<uint32_t>(5);
    const uint32_t W = get_common_arg_val<uint32_t>(6);
    const uint32_t par_bytes = (4 * W + 16) * 4;

    const auto s_xy = TensorAccessor(xy_args, xy_addr, PAGE);
    const auto s_g = TensorAccessor(g_args, g_addr, PAGE);
    const auto s_par = TensorAccessor(par_args, par_addr, par_bytes);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t n_nc = N * NC;

    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t p = u / NC;
        const uint32_t c = u - p * NC;
        const uint32_t g_base = 3 * u;

        cb_reserve_back(cb_g, 1);
        noc_async_read_page(g_base, s_g, get_write_ptr(cb_g));

        cb_reserve_back(cb_par, 1);
        noc_async_read_page(p, s_par, get_write_ptr(cb_par));

        cb_reserve_back(cb_in, 4);
        const uint32_t in_ptr = get_write_ptr(cb_in);
        noc_async_read_tile(c, s_xy, in_ptr);
        noc_async_read_tile(NC + c, s_xy, in_ptr + PAGE);
        noc_async_read_page(g_base + 1, s_g, in_ptr + 2 * PAGE);
        noc_async_read_page(g_base + 2, s_g, in_ptr + 3 * PAGE);

        noc_async_read_barrier();
        cb_push_back(cb_g, 1);
        cb_push_back(cb_par, 1);
        cb_push_back(cb_in, 4);
    }
}
