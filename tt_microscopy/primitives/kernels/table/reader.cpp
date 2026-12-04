// The corner table of proj_lerp, built on the chip from the model. Source: fp32 [M, 1024], 512 voxels (re, im) a page,
// zeros past the last voxel. Row v of the fp32 [nvox, 16] table = the voxels v + dx + X dy + X Y dz, corner
// c = 4 dz + 2 dy + dx in words 2 c, 2 c + 1. The corners 2 s and 2 s + 1 are neighbours in the source, so a row is
// four words from each of four streams that start at v, v + X, v + X Y and v + X Y + X. A core takes whole blocks of
// 512 rows: two source pages per stream in, 512 rows of 64 B out. Copies only, so the table is the host's bit for bit.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto m_args = TensorAccessorArgs<0>();
    constexpr auto t_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_in = 0, cb_out = 1, PAGE = 4096, VP = 512, BRICK = 64;
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(0), PAGE);
    const auto st = TensorAccessor(t_args, get_common_arg_val<uint32_t>(1), BRICK);
    const uint32_t X = get_common_arg_val<uint32_t>(2);
    const uint32_t XY = get_common_arg_val<uint32_t>(3);
    const uint32_t nvox = get_common_arg_val<uint32_t>(4);
    const uint32_t b0 = get_arg_val<uint32_t>(0);
    const uint32_t nb = get_arg_val<uint32_t>(1);
    const uint32_t off[4] = {0, X, XY, XY + X};

    const uint32_t in_l1 = get_write_ptr(cb_in);        // stream s: pages p, p + 1 at s * 2 * PAGE
    const uint32_t out_l1 = get_write_ptr(cb_out);
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_l1);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

    for (uint32_t b = b0; b < b0 + nb; ++b) {
        const uint32_t v0 = b * VP;
        const uint32_t n = nvox - v0 < VP ? nvox - v0 : VP;
        uint32_t at[4];                                 // word of voxel v0 + off[s] in the stream's two pages
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t a = v0 + off[s];
            at[s] = s * 2 * (PAGE / 4) + 2 * (a % VP);
            noc_async_read_page(a / VP, sm, in_l1 + s * 2 * PAGE);
            noc_async_read_page(a / VP + 1, sm, in_l1 + s * 2 * PAGE + PAGE);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t i = at[s] + 2 * k;
                out[16 * k + 4 * s] = in[i];
                out[16 * k + 4 * s + 1] = in[i + 1];
                out[16 * k + 4 * s + 2] = in[i + 2];
                out[16 * k + 4 * s + 3] = in[i + 3];
            }
        }
        for (uint32_t k = 0; k < n; ++k) noc_async_write(out_l1 + k * BRICK, st.get_noc_addr(v0 + k), BRICK);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
