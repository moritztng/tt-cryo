// rlx-late: can a core find its own pixels? A cube owner gets only a plane's matrix (the first two columns of the
// orientation times the padding, Q40 integers) and rasterises the plane through its cube: per image row y three
// interval cuts in x, then pixels by adding the matrix column. No run list from the host.
// Checked here against the brute force (every pixel of the half image placed by the same integers and binned by
// its corner voxel): the same (plane, x, y, cube) set, each once. Also the cheap reject (cube centre to plane),
// and the cuts in the form a core can run (no divide) against the exact division.
//   g++ -O2 -std=c++17 splat_raster_test.cpp -o splat_raster_test && ./splat_raster_test [planes=24] [size=258] [C=24] [bound=1]
// The mirror half (RELION negates a point with x' < 0 and conjugates) is the plane -A with x' > 0 strict.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>
typedef int64_t i64;
static const int Q = 40;
static inline i64 fdiv(i64 a, i64 b) { i64 q = a / b; return q - ((a % b != 0) && ((a < 0) != (b < 0))); }   // floor
static inline i64 cdiv(i64 a, i64 b) { return -fdiv(-a, b); }                                              // ceil

// The core has no 64-bit divide (rv32im: a library call of some hundred instructions). ceil(N / a) for a > 0, clamped
// to [0, M + 1], from a 32-bit reciprocal the host sends with the matrix (1 / a ~ m 2^-e, m in [2^31, 2^32)) and a
// fix-up by multiplying back: two 32 x 32 products and at most `fix` steps of one 64 x 8 product each.
static long fix_steps = 0, fix_max = 0, cuts = 0;
static inline i64 cdiv_core(i64 N, i64 a, uint32_t m, int e, i64 M) {
    cuts++;
    if (N <= 0) return 0;
    if (N > a * M) return M + 1;
    i64 q = (i64)(((unsigned __int128)(uint64_t)(N >> 18) * m) >> (e - 18));      // N < 2^50: N >> 18 is one word
    long f = 0;
    while (a * q < N) { q++; f++; }
    while (q > 0 && a * (q - 1) >= N) { q--; f++; }
    fix_steps += f; if (f > fix_max) fix_max = f;
    return q;
}
struct Plane { i64 a[3][2]; bool strict; uint32_t m[3]; int e[3]; };     // x' = a[i][0] x + a[i][1] y (Q40); strict: the mirror half, x' > 0

int main(int argc, char **argv) {
    int NP = argc > 1 ? atoi(argv[1]) : 24, size = argc > 2 ? atoi(argv[2]) : 258, C = argc > 3 ? atoi(argv[3]) : 24;
    bool BOUND = argc > 4 ? atoi(argv[4]) : 1;              // 0: every cube cuts every row (the check that the bounds lose nothing)
    int r = size / 2, pad = 2, R = pad * r;
    int nx = R / C + 1, nyz = 2 * (R / C + 1);              // cubes: x in [0, nx C), y and z in [-nyz C / 2, nyz C / 2)
    std::vector<int> xmax(2 * r + 1);                       // the row's last x inside the sphere, one table for all planes
    for (int y = -r; y <= r; y++) xmax[y + r] = (int)std::floor(std::sqrt((double)r * r - (double)y * y));
    std::mt19937_64 g(7);
    std::normal_distribution<double> n(0, 1);
    std::vector<Plane> planes;
    for (int p = 0; p < NP; p++) {                          // a random rotation's first two columns, and its mirror
        double u[3], v[3], d = 0, e = 0, f = 0;
        for (int i = 0; i < 3; i++) { u[i] = n(g); v[i] = n(g); }
        if (p == 0) { u[0] = 1; u[1] = u[2] = 0; v[0] = 0; v[1] = 1; v[2] = 0; }      // axis aligned: zero columns
        for (int i = 0; i < 3; i++) d += u[i] * u[i];
        for (int i = 0; i < 3; i++) { u[i] /= std::sqrt(d); e += u[i] * v[i]; }
        for (int i = 0; i < 3; i++) { v[i] -= e * u[i]; f += v[i] * v[i]; }
        Plane a, b;
        for (int i = 0; i < 3; i++) {
            a.a[i][0] = (i64)std::llround(pad * u[i] * std::ldexp(1.0, Q)); a.a[i][1] = (i64)std::llround(pad * v[i] / std::sqrt(f) * std::ldexp(1.0, Q));
            b.a[i][0] = -a.a[i][0]; b.a[i][1] = -a.a[i][1];
        }
        for (int i = 0; i < 3; i++) {                       // the reciprocal of |a[i][0]|
            int ex; double fr = std::frexp(1.0 / (double)std::max<i64>(1, std::llabs(a.a[i][0])), &ex);      // fr in [0.5, 1)
            a.m[i] = b.m[i] = (uint32_t)std::min(4294967295.0, std::floor(fr * 4294967296.0)); a.e[i] = b.e[i] = 32 - ex;
        }
        a.strict = false; b.strict = true; planes.push_back(a); planes.push_back(b);
    }
    typedef std::tuple<int, int, int, int> Hit;             // plane, cube, y, x
    std::vector<Hit> want, got;
    auto cube_of = [&](i64 X, i64 Y, i64 Z) { return (int)(((X >> Q) / C * nyz + ((Y >> Q) + nyz * C / 2) / C) * nyz + ((Z >> Q) + nyz * C / 2) / C); };
    for (int p = 0; p < (int)planes.size(); p++) for (int y = -r; y <= r; y++) for (int x = 0; x <= xmax[y + r]; x++) {
        const Plane &P = planes[p];
        i64 X = P.a[0][0] * x + P.a[0][1] * y, Y = P.a[1][0] * x + P.a[1][1] * y, Z = P.a[2][0] * x + P.a[2][1] * y;
        if (P.strict ? X <= 0 : X < 0) continue;
        want.emplace_back(p, cube_of(X, Y, Z), y, x);
    }
    long core_differs = 0, tests = 0, kept = 0, rows = 0, rows_hit = 0, runs = 0, wrong_reject = 0, hit_cubes = 0;
    const i64 one = (i64)1 << Q;
    // reject: |n . centre| > half diagonal + 1 voxel, n the unit normal in Q30 (host supplies it with the matrix);
    // doubles stand in here for the core's fixed point in the bounds, the cuts themselves are the integers
    auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < (int)planes.size(); p++) {
        const Plane &P = planes[p];
        double a0[3], a1[3], nn[3];
        for (int i = 0; i < 3; i++) { a0[i] = (double)P.a[i][0]; a1[i] = (double)P.a[i][1]; }
        nn[0] = a0[1] * a1[2] - a0[2] * a1[1]; nn[1] = a0[2] * a1[0] - a0[0] * a1[2]; nn[2] = a0[0] * a1[1] - a0[1] * a1[0];
        double l = std::sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
        i64 nq[3]; for (int i = 0; i < 3; i++) nq[i] = (i64)std::llround(nn[i] / l * (1 << 30));
        i64 reach = (i64)std::ceil((C * std::sqrt(3.0) / 2 + 1) * (1 << 30));
        for (int cx = 0; cx < nx; cx++) for (int cy = 0; cy < nyz; cy++) for (int cz = 0; cz < nyz; cz++) {
            i64 lo[3] = {(i64)cx * C, (i64)cy * C - nyz * C / 2, (i64)cz * C - nyz * C / 2};
            i64 dist = 0; for (int i = 0; i < 3; i++) dist += nq[i] * (2 * lo[i] + C);        // twice the distance, Q30
            // where the cube centre lies in the image (A^T centre / pad^2, the host sends these rows with the matrix):
            // rows and columns further than the cube's half diagonal from it cannot reach the cube
            double xc = 0, yc = 0, h = C * std::sqrt(3.0) / 2 / pad + 1;
            for (int i = 0; i < 3; i++) { xc += a0[i] * (lo[i] + C / 2.0); yc += a1[i] * (lo[i] + C / 2.0); }
            xc /= std::ldexp((double)pad * pad, Q); yc /= std::ldexp((double)pad * pad, Q);
            int ya = std::max(-r, (int)std::floor(yc - h)), yb = std::min(r, (int)std::ceil(yc + h));
            bool keep = std::llabs(dist) <= 2 * reach && ya <= yb && xc + h >= 0 && xc - h <= r && xc * xc + yc * yc <= (r + h) * (double)(r + h);
            tests++; kept += keep;
            size_t before = got.size();
            if (!BOUND) { ya = -r; yb = r; }
            for (int y = ya; y <= yb; y++) {
                i64 x0 = 0, x1 = xmax[y + r]; bool ok = true;
                for (int i = 0; i < 3 && ok; i++) {         // lo <= a x + b < hi in Q40, x' itself > 0 on the mirror half
                    i64 a = P.a[i][0], b = P.a[i][1] * y, L = lo[i] * one - b, H = (lo[i] + C) * one - 1 - b;
                    if (i == 0 && P.strict && lo[0] == 0) L = 1 - b;
                    if (a == 0) { ok = L <= 0 && H >= 0; continue; }
                    if (a < 0) { i64 t = L; L = -H; H = -t; a = -a; }           // a x in [L, H] with a > 0
                    i64 M = xmax[y + r], c0 = cdiv_core(L, a, P.m[i], P.e[i], M), c1 = cdiv_core(H + 1, a, P.m[i], P.e[i], M) - 1;
                    core_differs += c0 != std::min(std::max<i64>(0, cdiv(L, a)), M + 1) || c1 != std::min(std::max<i64>(-1, fdiv(H, a)), M);
                    x0 = std::max(x0, c0); x1 = std::min(x1, c1);
                }
                rows += keep;
                if (BOUND && !keep) continue;
                if (!ok || x0 > x1) continue;
                rows_hit++; runs++;
                for (i64 x = x0; x <= x1; x++) got.emplace_back(p, (cx * nyz + cy) * nyz + cz, y, (int)x);
            }
            if (got.size() > before) { hit_cubes++; wrong_reject += !keep; }
        }
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::sort(want.begin(), want.end()); std::sort(got.begin(), got.end());
    bool dup = std::adjacent_find(got.begin(), got.end()) != got.end();
    printf("size %d C %d cubes %d planes %zu (with mirrors): pixels brute %zu raster %zu equal %d duplicates %d\n", size, C, nx * nyz * nyz,
           planes.size(), want.size(), got.size(), (int)(want == got), (int)dup);
    printf("reject test: kept %ld of %ld (plane, cube) pairs, %ld hold pixels, %ld holding pixels wrongly rejected\n", kept, tests, hit_cubes, wrong_reject);
    printf("per orientation (plane + mirror): %.0f pixels, %.0f cubes kept, %.0f with pixels, %.0f rows cut in kept cubes, %.0f rows with pixels, %.1f pixels a row\n",
           2.0 * want.size() / planes.size(), 2.0 * kept / planes.size(), 2.0 * hit_cubes / planes.size(), 2.0 * rows / planes.size(),
           2.0 * rows_hit / planes.size(), (double)want.size() / rows_hit);
    printf("host seconds: %.2f (bound %d: 1 = only kept cubes and their rows are cut)\n", s, (int)BOUND);
    printf("cuts without a divide: %ld, %ld differ from the exact division, fix-up steps %.3f a cut, most %ld\n", cuts, core_differs, (double)fix_steps / std::max(1L, cuts), fix_max);
    return !(want == got && !dup && wrong_reject == 0 && core_differs == 0);
}
