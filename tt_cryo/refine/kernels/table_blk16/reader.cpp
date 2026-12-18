// Build 5x5x5 block-scaled int16 corner table on Blackhole.
// Input: model pages [N_pages, 1024] fp32 (512 complex voxels/page, 4096 B/page).
// Output: blocks [BZ*BY*BX, 128] uint32 (512 B/block, 125 packed (im_u16<<16)|re_u16 + word[125]=fp32 scale).
// Block (bx, by, bz) covers x0=4*bx..4*bx+4, y0=4*by..4*by+4, z0=4*bz..4*bz+4 (clamped to X,Y,Z).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint32_t quant_u16(uint32_t bits, uint32_t exp_max, uint32_t scale_exp) {
    const uint32_t abs_b = bits & 0x7fffffffu;
    if (abs_b == 0u) return 32768u;
    const uint32_t exp = abs_b >> 23;
    if (exp + 1u < scale_exp) return 32768u;
    const uint32_t shift = (exp_max + 9u) - exp;
    if (shift >= 25u) return 32768u;
    const uint32_t mant = 0x00800000u | (abs_b & 0x007fffffu);
    uint32_t mag = (mant + (1u << (shift - 1u))) >> shift;
    if (mag > 32767u) mag = 32767u;
    return (bits >> 31) ? (32768u - mag) : (32768u + mag);
}

// int8 with offset 128, step 2^(exp_max - 6): magnitude = mant >> (exp_max + 17 - exp), at most 127.
static inline uint32_t quant_u8(uint32_t bits, uint32_t exp_max) {
    const uint32_t abs_b = bits & 0x7fffffffu;
    const uint32_t exp = abs_b >> 23;
    if (abs_b == 0u || exp + 8u < exp_max) return 128u;
    const uint32_t shift = (exp_max + 17u) - exp;
    const uint32_t mant = 0x00800000u | (abs_b & 0x007fffffu);
    uint32_t mag = (mant + (1u << (shift - 1u))) >> shift;
    if (mag > 127u) mag = 127u;
    return (bits >> 31) ? (128u - mag) : (128u + mag);
}

void kernel_main() {
    const uint32_t mdl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t X        = get_common_arg_val<uint32_t>(2);
    const uint32_t Y        = get_common_arg_val<uint32_t>(3);
    const uint32_t Z        = get_common_arg_val<uint32_t>(4);
    const uint32_t BX       = get_common_arg_val<uint32_t>(5);
    const uint32_t BY       = get_common_arg_val<uint32_t>(6);
    const uint32_t P8       = get_common_arg_val<uint32_t>(8);  // 1: int8 x-pair words, 4x5x5 per block
    const uint32_t b0       = get_arg_val<uint32_t>(0);
    const uint32_t nb       = get_arg_val<uint32_t>(1);

    constexpr uint32_t PAGE_BYTES = 4096;
    constexpr uint32_t BLK_BYTES  = 512;
    constexpr uint32_t VP         = 512; // complex voxels per 4096B page
    const uint32_t XY = X * Y;

    constexpr auto sm_args = TensorAccessorArgs<0>();
    constexpr auto st_args = TensorAccessorArgs<sm_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(sm_args, mdl_addr, PAGE_BYTES);
    const auto st = TensorAccessor(st_args, out_addr, BLK_BYTES);

    // cb_in (cb 0): 25 * 128 B = 3200 B scratch for 64B-aligned DRAM reads (up to 16 complex voxels/row)
    // cb_out (cb 1): 4 * 512 B = 2048 B ring buffer for pipelined DRAM writes
    const uint32_t in_l1  = get_write_ptr(0);
    const uint32_t out_l1 = get_write_ptr(1);
    uint32_t* in  = reinterpret_cast<uint32_t*>(in_l1);
    uint32_t* out = reinterpret_cast<uint32_t*>(out_l1);

    uint32_t raw[250];
    uint32_t r_valid[25];
    uint32_t r_skip[25];

    for (uint32_t bi = 0; bi < nb; ++bi) {
        const uint32_t b = b0 + bi;
        const uint32_t bx = b % BX;
        const uint32_t tmp = b / BX;
        const uint32_t by = tmp % BY;
        const uint32_t bz = tmp / BY;
        const uint32_t x0 = bx << 2;
        const uint32_t y0 = by << 2;
        const uint32_t z0 = bz << 2;

        // 64B-aligned DRAM reads: align voxel offset down to multiple of 8 (64B), read 64B or 128B.
        for (uint32_t dz = 0; dz < 5; ++dz) {
            const uint32_t zz = z0 + dz;
            for (uint32_t dy = 0; dy < 5; ++dy) {
                const uint32_t yy = y0 + dy;
                const uint32_t r = dz * 5 + dy;
                if (zz >= Z || yy >= Y || x0 >= X) {
                    r_valid[r] = 0;
                    r_skip[r] = 0;
                    continue;
                }
                const uint32_t nx = (X - x0 < 5) ? (X - x0) : 5;
                r_valid[r] = nx;
                const uint32_t v = zz * XY + yy * X + x0;
                const uint32_t p0 = v / VP;
                const uint32_t o0 = v % VP;
                const uint32_t o_al = o0 & ~7u; // 64B aligned (8 complex voxels)
                const uint32_t skip = o0 - o_al;
                r_skip[r] = skip;
                const uint32_t dst = in_l1 + r * 128;
                const uint32_t need = skip + nx; // <= 7 + 5 = 12 voxels
                if (o_al + need <= VP) {
                    const uint32_t n_rd = (need <= 8u) ? 64u : 128u;
                    noc_async_read(sm.get_noc_addr(p0, o_al * 8), dst, n_rd);
                } else {
                    // Crosses 4096B page boundary: o_al = 504 (8 voxels left in p0), rest at p0+1 offset 0
                    noc_async_read(sm.get_noc_addr(p0, o_al * 8), dst, 64u);
                    noc_async_read(sm.get_noc_addr(p0 + 1, 0), dst + 64u, 64u);
                }
            }
        }
        noc_async_read_barrier();
        asm volatile("" ::: "memory");

        uint32_t max_bits = 0;
        for (uint32_t r = 0; r < 25; ++r) {
            const uint32_t nx = r_valid[r];
            const uint32_t* src = in + r * 32 + r_skip[r] * 2;
            uint32_t* dst = raw + r * 10;
            for (uint32_t dx = 0; dx < nx; ++dx) {
                const uint32_t vr = src[2 * dx];
                const uint32_t vi = src[2 * dx + 1];
                dst[2 * dx] = vr;
                dst[2 * dx + 1] = vi;
                const uint32_t ar = vr & 0x7fffffffu;
                const uint32_t ai = vi & 0x7fffffffu;
                if (ar > max_bits) max_bits = ar;
                if (ai > max_bits) max_bits = ai;
            }
            for (uint32_t dx = nx; dx < 5; ++dx) {
                dst[2 * dx] = 0;
                dst[2 * dx + 1] = 0;
            }
        }

        const uint32_t slot = bi & 3u;
        uint32_t* ob = out + slot * 128;
        if (max_bits < 0x08000000u) {
            for (uint32_t i = 0; i < 125; ++i) ob[i] = P8 ? 0x80808080u : 0x80008000u;
            ob[125] = 0u;
        } else if (P8) {
            // word dz*20 + dy*4 + dx = re(dx) | im(dx) << 8 | re(dx+1) << 16 | im(dx+1) << 24
            const uint32_t exp_max = max_bits >> 23;
            for (uint32_t r = 0; r < 25; ++r) {
                const uint32_t* v = raw + r * 10;
                uint32_t q[10];
                for (uint32_t j = 0; j < 10; ++j) q[j] = quant_u8(v[j], exp_max);
                for (uint32_t dx = 0; dx < 4; ++dx)
                    ob[r * 4 + dx] = q[2 * dx] | (q[2 * dx + 1] << 8) | (q[2 * dx + 2] << 16) | (q[2 * dx + 3] << 24);
            }
            for (uint32_t i = 100; i < 125; ++i) ob[i] = 0x80808080u;
            ob[125] = (exp_max - 6u) << 23;
        } else {
            const uint32_t exp_max = max_bits >> 23;
            const uint32_t scale_exp = exp_max - 14u;
            for (uint32_t i = 0; i < 125; ++i) {
                const uint32_t ur = quant_u16(raw[2 * i], exp_max, scale_exp);
                const uint32_t ui = quant_u16(raw[2 * i + 1], exp_max, scale_exp);
                ob[i] = (ui << 16) | ur;
            }
            ob[125] = scale_exp << 23;
        }
        ob[126] = 0u;
        ob[127] = 0u;
        asm volatile("" ::: "memory");
        noc_async_write(out_l1 + slot * BLK_BYTES, st.get_noc_addr(b), BLK_BYTES);
        if ((bi & 3u) == 3u) noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
