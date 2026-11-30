// rlx-late: the kernel's flt() (a 96-bit sum in units of 2^-55 -> float64 bits) against the compiler's own
// correctly rounded conversion of the same 128-bit integer, over every top-bit position, ties and their neighbours.
//   g++ -O2 -std=c++17 splat_flt_test.cpp -o splat_flt_test && ./splat_flt_test [random=20000000]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define SPLAT_CUBE_HOST
#include "../../../tt_relion/kernels/splat_cube/reader.cpp"
typedef __int128 i128;

static uint64_t mix(uint64_t z) { z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
static long n = 0, bad = 0;
static void one(i128 v) {
    const uint32_t acc[3] = {(uint32_t)v, (uint32_t)(v >> 32), (uint32_t)(v >> 64)};
    const double want = std::ldexp((double)v, -55);
    uint64_t wb;
    std::memcpy(&wb, &want, 8);
    ++n;
    bad += splat_cube::flt(acc) != wb;
}

int main(int argc, char** argv) {
    const long R = argc > 1 ? atol(argv[1]) : 20000000;
    one(0);
    for (int p = 0; p < 95; ++p) {
        const i128 top = (i128)1 << p;
        for (int k = -3; k <= 3; ++k) { one(top + k); one(-(top + k)); }
        if (p > 53) {                                        // around the halves of the last kept bit
            const i128 ulp = (i128)1 << (p - 52);
            for (int j = 0; j < 4; ++j)
                for (int k = -2; k <= 2; ++k) {
                    const i128 v = top + j * ulp + ulp / 2 + k;
                    one(v); one(-v); one(2 * top - ulp / 2 + k);
                }
        }
    }
    one(-((i128)1 << 95));
    for (long i = 0; i < R; ++i) {
        const uint64_t a = mix(3 * i), b = mix(3 * i + 1), c = mix(3 * i + 2);
        i128 v = ((i128)(int64_t)a << 32) ^ b;               // 96 bits, signed
        v >>= c % 96;                                        // every magnitude
        if (c >> 60 == 0) v &= ~(((i128)1 << (c >> 8) % 60) - 1);   // trailing zeros: exact halves turn up
        one(v);
    }
    printf("{\"test\": \"flt\", \"values\": %ld, \"bits_differ\": %ld}\n", n, bad);
    return bad != 0;
}
