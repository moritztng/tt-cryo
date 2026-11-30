// rlx-late: the whole per-cube body on the host. Every cube runs the kernel's plane() over every half plane's
// header (row, place, pixel; 96-bit sums, halo on the upper faces; image rows read from a store); the cubes laid back
// into one volume must equal, word for word, a direct splat of every pixel in 128-bit integers.
//   g++ -O2 -std=c++17 splat_plane_test.cpp -o splat_plane_test && ./splat_plane_test [orientations=6] [size=64] [C=16]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define SPLAT_CUBE_HOST
#include "../../../tt_relion/kernels/splat_cube/reader.cpp"
typedef int64_t i64;
typedef __int128 i128;

struct Plane { i64 a0[3], a1[3]; uint32_t m[3], e[3]; bool strict; };
static uint64_t mix(uint64_t z) { z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
// a pixel's real, imag, weight: 46-bit signed values (weight positive), the mirror half conjugated
// the image value as the host sends it: fp32 over 2^-30 .. 2^21 (plus zeros, subnormals and ties), either sign
static float fvalue(int o, int x, int y, int k) {
    const uint64_t h = mix(((uint64_t)o << 40) ^ ((uint64_t)(y + 4096) << 20) ^ ((uint64_t)x << 2) ^ k);
    if (h % 61 == 0) return 0.0f;
    if (h % 67 == 0) return std::ldexp(1.0f, -140);
    float f = std::ldexp(h % 53 == 0 ? 1.5f : 1.0f + (float)((h >> 8) & 0xffffff) / 16777216.0f, (int)((h >> 40) % 52) - 30);
    return k < 2 && (h >> 33 & 1) ? -f : f;
}
// ... and in units of 2^-24, as the reference takes it
static void value(int o, int x, int y, bool mirror, i64 *v) {
    for (int k = 0; k < 3; k++) v[k] = (i64)std::llround(std::ldexp((double)fvalue(o, x, y, k), 24));
    if (mirror) v[1] = -v[1];
}

int main(int argc, char **argv) {
    int NO = argc > 1 ? atoi(argv[1]) : 6, size = argc > 2 ? atoi(argv[2]) : 64, C = argc > 3 ? atoi(argv[3]) : 16;
    int r = size / 2, pad = 2, R = pad * r, nx = R / C + 1, nyz = 2 * (R / C + 1), S = C + 1, off = nyz * C / 2;
    int VX = nx * C + 1, VY = nyz * C + 1;
    std::vector<int> xmax(2 * r + 1);
    for (int y = -r; y <= r; y++) xmax[y + r] = (int)std::floor(std::sqrt((double)r * r - (double)y * y));
    // fix() against llround on 2^24 bit patterns below 2^39 (every exponent, subnormals, both signs) and the exact ties
    for (uint64_t i = 0; i < (1u << 24) + 400; i++) {
        uint32_t b = i < (1u << 24) ? (uint32_t)mix(i) : ((uint32_t)(127 - 25 - (i & 31)) << 23) | (i & 32 ? 0x400000u : 0) | (i & 64 ? 0x80000000u : 0);
        if ((b >> 23 & 0xff) >= 127 + 39) b &= 0xbfffffffu;
        float f; std::memcpy(&f, &b, 4);
        if (splat_cube::fix(b) != (i64)std::llround(std::ldexp((double)f, 24))) { printf("fix differs at %08x\n", b); return 1; }
    }
    std::mt19937_64 g(11);
    std::normal_distribution<double> n(0, 1);
    std::vector<Plane> planes;
    for (int o = 0; o < NO; o++) {
        double u[3], v[3], d = 0, e = 0, f = 0;
        for (int i = 0; i < 3; i++) { u[i] = n(g); v[i] = n(g); }
        if (o == 0) { u[0] = 1; u[1] = u[2] = 0; v[0] = 0; v[1] = 1; v[2] = 0; }
        for (int i = 0; i < 3; i++) d += u[i] * u[i];
        for (int i = 0; i < 3; i++) { u[i] /= std::sqrt(d); e += u[i] * v[i]; }
        for (int i = 0; i < 3; i++) { v[i] -= e * u[i]; f += v[i] * v[i]; }
        Plane a, b;
        for (int i = 0; i < 3; i++) {
            a.a0[i] = (i64)std::llround(pad * u[i] * std::ldexp(1.0, 40)); a.a1[i] = (i64)std::llround(pad * v[i] / std::sqrt(f) * std::ldexp(1.0, 40));
            b.a0[i] = -a.a0[i]; b.a1[i] = -a.a1[i];
            int ex; double fr = std::frexp(1.0 / (double)std::max<i64>(1, std::llabs(a.a0[i])), &ex);
            a.m[i] = b.m[i] = (uint32_t)std::min(4294967295.0, std::floor(fr * 4294967296.0)); a.e[i] = b.e[i] = (uint32_t)(32 - ex);
        }
        a.strict = false; b.strict = true; planes.push_back(a); planes.push_back(b);
    }
    // the reference: every pixel of every half image, 128-bit sums
    std::vector<i128> ref((size_t)VX * VY * VY * 3, 0);
    // ... and the float64 one: the fp32 values as sent, fractions and weights not rounded, long double sums
    std::vector<long double> fref(ref.size(), 0.0L);
    long npix = 0;
    for (int p = 0; p < (int)planes.size(); p++) for (int y = -r; y <= r; y++) for (int x = 0; x <= xmax[y + r]; x++) {
        const Plane &P = planes[p];
        i64 X[3], c[3], fr[3], v[3];
        for (int i = 0; i < 3; i++) { X[i] = P.a0[i] * x + P.a1[i] * y; c[i] = X[i] >> 40; fr[i] = ((X[i] & (((i64)1 << 40) - 1)) + (1 << 9)) >> 10; }
        if (P.strict ? X[0] <= 0 : X[0] < 0) continue;
        value(p / 2, x, y, P.strict, v); npix++;
        const i64 one = 1 << 30;
        for (int dz = 0; dz < 2; dz++) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++) {
            i64 zy = ((dz ? fr[2] : one - fr[2]) * (dy ? fr[1] : one - fr[1]) + (1 << 28)) >> 29;
            i64 w = (zy * (dx ? fr[0] : one - fr[0]) + (1 << 29)) >> 30;
            size_t at = (((size_t)(c[2] + off + dz) * VY + (c[1] + off + dy)) * VX + (c[0] + dx)) * 3;
            for (int k = 0; k < 3; k++) ref[at + k] += (i128)w * v[k];
            long double g = 1.0L;
            for (int i = 0; i < 3; i++) {
                const long double f = std::ldexp((long double)(X[i] & (((i64)1 << 40) - 1)), -40);
                g *= (i == 0 ? dx : i == 1 ? dy : dz) ? f : 1.0L - f;
            }
            for (int k = 0; k < 3; k++) fref[at + k] += g * (long double)(k == 1 && P.strict ? -fvalue(p / 2, x, y, k) : fvalue(p / 2, x, y, k));
        }
    }
    // what the kernel is given: 20 words a half plane and its unit normal, and the image rows of every orientation (3 fp32 a pixel)
    int W = r + 1, rows = 2 * r + 1;
    std::vector<uint32_t> hdr(planes.size() * 20), nrm(planes.size() / 2 * 3), pix((size_t)NO * rows * W * 3, 0u);
    for (int p = 0; p < (int)planes.size(); p++) {
        uint32_t *h = &hdr[p * 20];
        for (int i = 0; i < 3; i++) {
            h[2 * i] = (uint32_t)planes[p].a0[i]; h[2 * i + 1] = (uint32_t)(planes[p].a0[i] >> 32);
            h[2 * i + 6] = (uint32_t)planes[p].a1[i]; h[2 * i + 7] = (uint32_t)(planes[p].a1[i] >> 32);
            h[12 + i] = planes[p].m[i]; h[15 + i] = planes[p].e[i];
        }
        h[18] = planes[p].strict; h[19] = (uint32_t)(p / 2 * rows);
        const i64 *u = planes[p].a0, *v = planes[p].a1;
        double nn[3] = {(double)u[1] * v[2] - (double)u[2] * v[1], (double)u[2] * v[0] - (double)u[0] * v[2], (double)u[0] * v[1] - (double)u[1] * v[0]};
        double len = std::sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
        for (int i = 0; i < 3; i++) nrm[p / 2 * 3 + i] = (uint32_t)(int32_t)std::llround(nn[i] / len * 1073741824.0);
    }
    for (int o = 0; o < NO; o++) for (int y = -r; y <= r; y++) for (int x = 0; x <= xmax[y + r]; x++) {
        for (int k = 0; k < 3; k++) {
            const float f = fvalue(o, x, y, k);
            std::memcpy(&pix[(((size_t)o * rows + (y + r)) * W + x) * 3 + k], &f, 4);
        }
    }
    std::vector<int32_t> xm(r + 1);
    splat_cube::circle(r, xm.data());
    for (int y = 0; y <= r; y++) if (xm[y] != xmax[y + r]) { printf("circle differs at y %d\n", y); return 1; }
    // the cubes
    std::vector<i128> vol(ref.size(), 0);
    std::vector<double> dvol(ref.size(), 0.0);              // as the host gets it: flt() of every cube's sums, halos added in float64
    std::vector<uint32_t> cube((size_t)S * S * S * 9);
    long kpix = 0;
    for (int cx = 0; cx < nx; cx++) for (int cy = 0; cy < nyz; cy++) for (int cz = 0; cz < nyz; cz++) {
        std::fill(cube.begin(), cube.end(), 0u);
        int32_t lo[3] = {cx * C, cy * C - off, cz * C - off};
        for (int p = 0; p < (int)planes.size(); p++)
            if (splat_cube::near((const int32_t*)&nrm[p / 2 * 3], lo, C)) kpix += splat_cube::plane(cube.data(), &hdr[p * 20], lo, S, r, xm.data(),
                                      [&](uint32_t page, uint32_t x0, uint32_t) { return &pix[((size_t)page * W + x0) * 3]; });
        for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) for (int k = 0; k < 3; k++) {
            const uint32_t *w = &cube[(((size_t)z * S + y) * S + x) * 9 + 3 * k];
            i128 t = (i128)(((unsigned __int128)w[2] << 64) | ((unsigned __int128)w[1] << 32) | w[0]);
            t = (t << 32) >> 32;                                    // sign of the 96-bit sum
            const size_t at = (((size_t)(lo[2] + off + z) * VY + (lo[1] + off + y)) * VX + (lo[0] + x)) * 3 + k;
            vol[at] += t;
            const uint64_t fb = splat_cube::flt(w);
            double d;
            std::memcpy(&d, &fb, 8);
            dvol[at] += d;
        }
    }
    long differ = 0, nonzero = 0;
    for (size_t i = 0; i < ref.size(); i++) { differ += ref[i] != vol[i]; nonzero += ref[i] != 0; }
    long double num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
    for (size_t i = 0; i < ref.size(); i++) { const long double e = (long double)dvol[i] - fref[i]; num[i % 3] += e * e; den[i % 3] += fref[i] * fref[i]; }
    double l2[3];
    for (int k = 0; k < 3; k++) l2[k] = (double)std::sqrt(num[k] / den[k]);
    printf("size %d C %d: %zu half planes, %ld pixels direct, %ld through %d cubes; %zu sums (%ld nonzero), %ld differ from the 128-bit direct splat; "
           "as float64 against the float64 splat rel L2 real %.3g imag %.3g weight %.3g\n",
           size, C, planes.size(), npix, kpix, nx * nyz * nyz, ref.size(), nonzero, differ, l2[0], l2[1], l2[2]);
    return !(differ == 0 && npix == kpix && l2[0] < 1e-8 && l2[1] < 1e-8 && l2[2] < 1e-8);
}
