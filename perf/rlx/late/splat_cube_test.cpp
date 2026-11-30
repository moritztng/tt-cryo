// Host check of the splat_cube kernel body: random pixels into one cube with the kernel's 32-bit code, against the
// same terms in __int128 (splat_bench.cpp fix_add's arithmetic). Every word of every sum must be equal.
// Build: g++ -O2 -std=c++17 -DSPLAT_CUBE_HOST -I ../../../tt_relion/kernels/splat_cube splat_cube_test.cpp -o splat_cube_test
#include <cstdio>
#include <random>
#include <vector>
#include "reader.cpp"

int main() {
    const uint32_t C = 24, S = C + 1, N = 2000000;
    std::vector<uint32_t> v((size_t)S * S * S * 9, 0);
    std::vector<__int128> ref((size_t)S * S * S * 3, 0);
    std::mt19937_64 rng(1);
    const int64_t one = 1 << 30;
    for (uint32_t n = 0; n < N; n++) {
        uint32_t p[10];
        const uint32_t x = rng() % C, y = rng() % C, z = rng() % C;
        p[0] = (z * S + y) * S + x;
        for (int k = 1; k < 4; k++) p[k] = n % 97 == 0 ? 0 : (uint32_t)(rng() & (one - 1));   // a zero fraction gives the weight 2^31
        int64_t val[3];
        for (int k = 0; k < 3; k++) {
            val[k] = (int64_t)(rng() >> (18 + rng() % 40)) * (rng() & 1 ? 1 : -1);             // up to 46 bits, either sign
            p[4 + 2 * k] = (uint32_t)val[k]; p[5 + 2 * k] = (uint32_t)((uint64_t)val[k] >> 32);
        }
        splat_cube::pixel(v.data(), p, S);
        const int64_t f[3] = {p[1], p[2], p[3]};
        for (int dz = 0; dz < 2; dz++) for (int dy = 0; dy < 2; dy++) {
            const int64_t zy = ((dz ? f[2] : one - f[2]) * (dy ? f[1] : one - f[1]) + (1ll << 28)) >> 29;
            for (int dx = 0; dx < 2; dx++) {
                const int64_t g = (zy * (dx ? f[0] : one - f[0]) + (1 << 29)) >> 30;
                __int128* q = &ref[3 * (p[0] + (dz * S + dy) * S + dx)];
                for (int k = 0; k < 3; k++) q[k] += (__int128)g * val[k];
            }
        }
    }
    size_t bad = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const unsigned __int128 r = (unsigned __int128)ref[i];
        bad += v[3 * i] != (uint32_t)r || v[3 * i + 1] != (uint32_t)(r >> 32) || v[3 * i + 2] != (uint32_t)(r >> 64);
    }
    std::printf("splat_cube body: %u pixels into a cube of %u, %zu sums, %zu differ from the 128-bit reference\n", N, C, ref.size(), bad);
    return bad != 0;
}
