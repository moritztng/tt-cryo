// The kernel's cube walk on the host: what reader.cpp's MODE 2 (a batch of half planes into every cube) and MODE 3
// (the sums as float64) do on a chip, same functions, for the tests and the float64 gate (tt_relion/splat.py host()).
//   g++ -O2 -std=c++17 -fopenmp -shared -fPIC host.cpp -o splat_cube_host.so
#include <cstddef>
#include <vector>
#define SPLAT_CUBE_HOST
#include "reader.cpp"

extern "C" {
// vol: nv cubes of S^3 voxels, 9 words each; deal: page, origin (x, y, z) a cube; hdr: HW words a half plane;
// nrm: 3 words a plane; rows: image rows of W pixels, 2 fp32 each.
void splat_cube_batch(uint32_t* vol, const int32_t* deal, uint32_t nv, const uint32_t* hdr, const int32_t* nrm, uint32_t nh,
                      const uint32_t* rows, uint32_t W, uint32_t S, int32_t R) {
    std::vector<int32_t> xm(R + 1);
    splat_cube::circle(R, xm.data());
#pragma omp parallel for schedule(dynamic, 8)
    for (uint32_t i = 0; i < nv; ++i) {
        const int32_t* d = deal + 4 * (size_t)i;
        uint32_t* v = vol + (size_t)d[0] * S * S * S * 9;
        for (uint32_t r = 0; r < nh; ++r)
            if (splat_cube::near(nrm + 3 * (r / 2), d + 1, (int32_t)S - 1))
                splat_cube::plane(v, hdr + splat_cube::HW * (size_t)r, d + 1, S, R, xm.data(),
                                  [&](uint32_t page, uint32_t x0, uint32_t, uint32_t) { return rows + ((size_t)page * W + x0) * 2; }, [] {});
    }
}

void splat_cube_flt(const uint32_t* sums, uint64_t* out, uint64_t n) {
#pragma omp parallel for
    for (uint64_t i = 0; i < n; ++i) out[i] = splat_cube::flt(sums + 3 * i);
}

uint32_t splat_cube_hw() { return splat_cube::HW; }
}
