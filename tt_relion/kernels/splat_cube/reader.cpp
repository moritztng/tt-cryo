// splat_cube: RELION's trilinear back-projection splat on a core, in integers (the RISC-V cores have no FPU).
// A core owns one cube of C^3 voxels (+1 halo on the upper faces) in L1, three sums per voxel, 96 bits each
// (uint32 lo, mid, hi; two's complement). A pixel is 10 words: the voxel of its lower corner inside the cube
// ((z * S + y) * S + x, S = C + 1), the fractions fx, fy, fz in Q24, and real, imag, weight as int64 (lo, hi).
// Corner weights are rounded to Q31 as perf/rlx/late/splat_bench.cpp fix_add does; products and sums are exact.
// This is the timing and parity screen: core j loads row j of CUBE, adds NR pages of PP pixels from PIX and stores
// the cube. MODE 1 reads only the first page and adds it NR times (the adds without the NoC reads).
#include <cstdint>

namespace splat_cube {
// acc[0..2] += g * (int64)(vhi:vlo), g <= 2^31
inline void add96(uint32_t* acc, uint32_t g, uint32_t vlo, uint32_t vhi) {
    const uint64_t lo = (uint64_t)g * vlo;
    const int64_t mid = (int64_t)(uint64_t)g * (int32_t)vhi + (int64_t)(lo >> 32);
    const uint32_t t0 = (uint32_t)lo, t1 = (uint32_t)mid, t2 = (uint32_t)(mid >> 32);
    const uint32_t a0 = acc[0] + t0;
    const uint32_t c0 = a0 < t0;
    const uint32_t s1 = acc[1] + t1;
    const uint32_t a1 = s1 + c0;
    const uint32_t c1 = (s1 < t1) | (a1 < c0);
    acc[0] = a0; acc[1] = a1; acc[2] += t2 + c1;
}

// one pixel into the cube at `v` (9 words a voxel), S voxels a side
inline void pixel(uint32_t* v, const uint32_t* p, uint32_t S) {
    const uint32_t one = 1u << 24, fx = p[1], fy = p[2], fz = p[3];
    uint32_t* q = v + 9 * p[0];
    for (uint32_t dz = 0; dz < 2; ++dz) {
        for (uint32_t dy = 0; dy < 2; ++dy) {
            const uint64_t zy = ((uint64_t)(dz ? fz : one - fz) * (dy ? fy : one - fy) + (1u << 16)) >> 17;   // Q31
            uint32_t* c = q + 9 * ((dz * S + dy) * S);
            for (uint32_t dx = 0; dx < 2; ++dx, c += 9) {
                const uint32_t g = (uint32_t)((zy * (dx ? fx : one - fx) + (1u << 23)) >> 24);                 // Q31
                add96(c, g, p[4], p[5]);
                add96(c + 3, g, p[6], p[7]);
                add96(c + 6, g, p[8], p[9]);
            }
        }
    }
}
}  // namespace splat_cube

#ifndef SPLAT_CUBE_HOST
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto c_args = TensorAccessorArgs<0>();
    constexpr auto p_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr uint32_t base = p_args.next_compile_time_args_offset();
    constexpr uint32_t S = get_compile_time_arg_val(base + 0), PP = get_compile_time_arg_val(base + 1);
    constexpr uint32_t MODE = get_compile_time_arg_val(base + 2);
    constexpr uint32_t CB = S * S * S * 36, PB = PP * 40, CHUNK = 8192, cb_c = 0, cb_p = 1;
    const auto sc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(0), CB);
    const auto sp = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), PB);
    const uint32_t core = get_arg_val<uint32_t>(0), page0 = get_arg_val<uint32_t>(1), nr = get_arg_val<uint32_t>(2);
    cb_reserve_back(cb_c, 1); cb_reserve_back(cb_p, 1);
    const uint32_t lc = get_write_ptr(cb_c), lp = get_write_ptr(cb_p);
    for (uint32_t o = 0; o < CB; o += CHUNK) noc_async_read(sc.get_noc_addr(core, o), lc + o, CB - o < CHUNK ? CB - o : CHUNK);
    noc_async_read_barrier();
    uint32_t* v = reinterpret_cast<uint32_t*>(lc);
    const uint32_t* px = reinterpret_cast<const uint32_t*>(lp);
    for (uint32_t r = 0; r < nr; ++r) {
        if (r == 0 || MODE == 0) {
            noc_async_read_page(page0 + r, sp, lp);
            noc_async_read_barrier();
        }
        for (uint32_t i = 0; i < PP; ++i) splat_cube::pixel(v, px + 10 * i, S);
    }
    for (uint32_t o = 0; o < CB; o += CHUNK) noc_async_write(lc + o, sc.get_noc_addr(core, o), CB - o < CHUNK ? CB - o : CHUNK);
    noc_async_write_barrier();
}
#endif
