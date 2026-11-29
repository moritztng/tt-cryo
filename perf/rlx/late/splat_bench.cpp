// splat_bench <mode> <batch pixels> <sums.*.bin> ...: the deferred splat of a late-local iteration replayed from sums
// records. The log is built as backprojectRef3D builds it (one entry per kept pixel of a significant orientation),
// then flushed in batches into the interleaved half volume. Thread CPU ns per logged pixel, by phase.
//   mode a  the shipped flush: counting sort of the whole batch by tile (z plane, band of 32 rows), then apply
//   mode b  the batch split by slab of 8 z planes first (65 streams), each slab sorted by tile on its own, then apply
//   mode c  split by slab, applied without the tile sort
//   mode d  each pixel logged straight into the list of its slab, the lists applied one after the other: no sort
// a and b add the same terms to every voxel in the same order; the volume checksum printed at the end must match.
// REF=1: every logged pixel is also splatted in float64 (weights and products in double, as tt_relion.sums._splat),
// and the float32 volume's relative L2 distance from that is printed for real, imag and weight.
// Build: g++ -O3 -std=c++17 splat_bench.cpp -o splat_bench   (no -march: RELION is built without one)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <emmintrin.h>

typedef std::map<std::string, std::vector<char>> Rec;
static Rec load(const std::string &path)
{
	Rec r;
	std::FILE *f = std::fopen(path.c_str(), "rb");
	char magic[8];
	if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "TTSUMS1\n", 8)) { std::fprintf(stderr, "%s: not a sums record\n", path.c_str()); std::exit(1); }
	uint16_t n;
	while (std::fread(&n, 2, 1, f) == 1)
	{
		std::string name(n, ' ');
		char type;
		uint64_t count;
		if (std::fread(&name[0], 1, n, f) != n || std::fread(&type, 1, 1, f) != 1 || std::fread(&count, 8, 1, f) != 1) std::exit(1);
		std::vector<char> &v = r[name];
		v.resize(count * ((type == 'f' || type == 'i') ? 4 : 8));
		if (std::fread(v.data(), 1, v.size(), f) != v.size()) std::exit(1);
	}
	std::fclose(f);
	return r;
}
static long I(const Rec &r, const char *k) { return (long)*(const int64_t *)r.at(k).data(); }
static double D(const Rec &r, const char *k) { return *(const double *)r.at(k).data(); }
static const float *F(const Rec &r, const char *k) { return (const float *)r.at(k).data(); }
static double cpu_ns()
{
	timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec * 1e9 + t.tv_nsec;
}

struct Pixel { float xp, yp, zp, real, imag, weight; };
static inline int tt_floor(float v) { const int t = (int)v; return t - ((float)t > v); }

// backprojectRef3D's image sums and splatRow's geometry for one particle, appended to the log
struct Vol { long X, Y, Z, initY, initZ; float *v; };
static int SLAB = 8;   // z planes per slab (env SLAB)
static std::vector<std::vector<Pixel> > slabs;   // mode d: the log by slab
static int SLABBUF = 0;  // mode d: a slab's list is applied as soon as it holds this many pixels (0: at the batch)
static double t_inline;
static std::vector<double> ref;   // REF=1: the float64 volume
static void ref_add(const Pixel &p);
static void fix_add(const Pixel &p);
static bool FIX;
// RUNS=<C>: what a tile-owner splat would read. A tile is a cube of C^3 voxels held by one core; its owner adds the
// corners of every pixel that land in it. Counted per image row: the runs of consecutive pixels whose lower corner
// stays in one cube (a run is one read of pixel values by the owner), and the pixels whose eight corners straddle a
// cube face (visited again by a neighbour). A z plane x band of rows was counted first: 1.15 pixels a run, because
// at padding 2 neighbouring pixels land two voxels apart.
static int RUNS;
static size_t run_pixels, run_count, run_edge, run_planes;
static std::vector<bool> run_tiles;
struct VolFwd; static void apply_fwd(std::vector<Pixel> &s);
static void log_particle(const Rec &r, std::vector<Pixel> &log, long initZ)
{
	const long nx = I(r, "imgX"), ny = I(r, "imgY"), no = I(r, "orientation_num"), nt = I(r, "translation_num");
	const float *e = F(r, "eulers"), *w = F(r, "weights"), *tx = F(r, "trans_x"), *ty = F(r, "trans_y");
	const float *ir = F(r, "Fimg_nomask_real"), *ii = F(r, "Fimg_nomask_imag"), *ctfs = F(r, "ctfs"), *ms = F(r, "Minvsigma2s");
	const float sig = (float)D(r, "significant_weight"), wni = 1.0f / (float)D(r, "weight_norm"), pf = (float)D(r, "bp_padding_factor");
	const bool pre = I(r, "ctf_premultiplied");
	const int half = ny / 2, max_r2_vol = I(r, "bp_maxR2") * pf * pf;
	std::vector<float> cx(nt * nx), sx(nt * nx), cy(nt * ny), sy(nt * ny), real(nx), imag(nx), fw(nx);
	for (long t = 0; t < nt; t++)
	{
		for (long x = 0; x < nx; x++) { cx[t * nx + x] = std::cos(x * tx[t]); sx[t * nx + x] = std::sin(x * tx[t]); }
		for (long y = 0; y < ny; y++) { cy[t * ny + y] = std::cos(y * ty[t]); sy[t * ny + y] = std::sin(y * ty[t]); }
	}
	for (long o = 0; o < no; o++)
	{
		bool live = false;
		for (long t = 0; t < nt; t++) live |= w[o * nt + t] >= sig;
		if (!live) continue;
		const float *s = e + 9 * o;
		run_planes++;
		for (int iy = 0; iy < ny; iy++)
		{
			const int y = iy > half ? iy - ny : iy, xmax = std::sqrt((float)(half * half - y * y));
			const size_t pixel = (size_t)iy * nx;
			std::fill(real.begin(), real.end(), 0.f); std::fill(imag.begin(), imag.end(), 0.f); std::fill(fw.begin(), fw.end(), 0.f);
			for (long t = 0; t < nt; t++)
			{
				const float weight = w[o * nt + t];
				if (weight < sig) continue;
				const float tcy = y < 0 ? cy[t * ny - y] : cy[t * ny + y], tsy = y < 0 ? -sy[t * ny - y] : sy[t * ny + y];
				for (int x = 0; x < xmax; x++)
				{
					const float ctf = ctfs[pixel + x], g = pre ? wni * ms[pixel + x] : wni * ctf * ms[pixel + x], mw = weight * g;
					fw[x] += mw * ctf;
					const float ss = sx[t * nx + x] * tcy + cx[t * nx + x] * tsy, cc = cx[t * nx + x] * tcy - sx[t * nx + x] * tsy;
					real[x] += (cc * ir[pixel + x] - ss * ii[pixel + x]) * mw;
					imag[x] += (cc * ii[pixel + x] + ss * ir[pixel + x]) * mw;
				}
			}
			long run_last = -1;
			for (int x = 0; x < xmax; x++)
			{
				float xp = (s[0] * x + s[1] * y) * pf, yp = (s[3] * x + s[4] * y) * pf, zp = (s[6] * x + s[7] * y) * pf;
				if (xp * xp + yp * yp + zp * zp > max_r2_vol) continue;
				float im = imag[x];
				if (xp < 0) { xp = -xp; yp = -yp; zp = -zp; im = -im; }
				if (fw[x] <= 0) continue;
				if (RUNS)
				{
					const int z0 = tt_floor(zp) - initZ, y0 = tt_floor(yp) + 4096, x0 = tt_floor(xp), C = RUNS;
					const long tile = ((long)(z0 / C) * 1024 + y0 / C) * 1024 + x0 / C;
					if (tile != run_last) { run_count++; run_last = tile; }
					run_edge += ((z0 + 1) / C != z0 / C) || ((y0 + 1) / C != y0 / C) || ((x0 + 1) / C != x0 / C); run_pixels++;
					if ((size_t)tile >= run_tiles.size()) run_tiles.resize(tile + 1);
					run_tiles[tile] = true;
				}
				if (!ref.empty()) ref_add(Pixel{xp, yp, zp, real[x], im, fw[x]});
				if (FIX) fix_add(Pixel{xp, yp, zp, real[x], im, fw[x]});
				if (!slabs.empty())
				{
					std::vector<Pixel> &s = slabs[(tt_floor(zp) - initZ) / SLAB];
					s.push_back(Pixel{xp, yp, zp, real[x], im, fw[x]});
					if (SLABBUF && (int)s.size() >= SLABBUF) apply_fwd(s);
				}
				else log.push_back(Pixel{xp, yp, zp, real[x], im, fw[x]});
			}
		}
	}
}

static int AHEAD = 32;
static bool VEC;   // VEC=1: the eight voxel updates of a pixel as four SSE2 rows

static inline void apply(const Vol &m, const Pixel *sorted, size_t run0, size_t run1)
{
	const size_t mdl_x = m.X, mdl_x_mdl_y = (size_t)m.X * m.Y;
	float *v = m.v;
	for (size_t i = run0; i < run1; i++)
	{
		if (AHEAD > 0 && i + AHEAD < run1)
		{
			const Pixel &a = sorted[i + AHEAD];
			const char *c = (const char *)(v + 3UL * ((size_t)(tt_floor(a.zp) - m.initZ) * mdl_x_mdl_y + (size_t)(tt_floor(a.yp) - m.initY) * mdl_x + (size_t)tt_floor(a.xp)));
			const size_t row = 3UL * mdl_x * sizeof(float), plane = 3UL * mdl_x_mdl_y * sizeof(float);
			__builtin_prefetch(c, 1); __builtin_prefetch(c + 20, 1);
			__builtin_prefetch(c + row, 1); __builtin_prefetch(c + row + 20, 1);
			__builtin_prefetch(c + plane, 1); __builtin_prefetch(c + plane + 20, 1);
			__builtin_prefetch(c + plane + row, 1); __builtin_prefetch(c + plane + row + 20, 1);
		}
		const Pixel &p = sorted[i];
		int x0 = tt_floor(p.xp); float fx = p.xp - x0;
		int y0 = tt_floor(p.yp); float fy = p.yp - y0; y0 -= m.initY;
		int z0 = tt_floor(p.zp); float fz = p.zp - z0; z0 -= m.initZ;
		float mfx = 1.0f - fx, mfy = 1.0f - fy, mfz = 1.0f - fz, mfz_mfy = mfz * mfy;
		float dd000 = mfz_mfy * mfx, dd001 = mfz_mfy - dd000, dd010 = (mfz - mfz_mfy) * mfx, dd011 = (mfz - mfz_mfy) - dd010;
		float dd100 = (mfy - mfz_mfy) * mfx, dd101 = (mfy - mfz_mfy) - dd100, dd110 = (1 - mfz - mfy + mfz_mfy) * mfx, dd111 = (1 - mfz - mfy + mfz_mfy) - dd110;
		float *q = v + 3UL * ((size_t)z0 * mdl_x_mdl_y + (size_t)y0 * mdl_x + (size_t)x0);
		if (VEC)
		{
			// the two voxels of a row are six floats in a line: four in one register, two in the low half of another.
			// Every voxel gets the product the scalar code adds (one multiply, one add, no fused form), so the
			// volume is the same bit for bit.
			const __m128 lo = _mm_setr_ps(p.real, p.imag, p.weight, p.real), hi = _mm_setr_ps(p.imag, p.weight, 0.f, 0.f);
			#define ROW(d0, d1) { \
				_mm_storeu_ps(q, _mm_add_ps(_mm_loadu_ps(q), _mm_mul_ps(_mm_setr_ps(d0, d0, d0, d1), lo))); \
				_mm_storel_pi((__m64 *)(q + 4), _mm_add_ps(_mm_loadl_pi(_mm_setzero_ps(), (const __m64 *)(q + 4)), _mm_mul_ps(_mm_set1_ps(d1), hi))); }
			ROW(dd000, dd001) q += 3UL * mdl_x;
			ROW(dd010, dd011) q += 3UL * (mdl_x_mdl_y - mdl_x);
			ROW(dd100, dd101) q += 3UL * mdl_x;
			ROW(dd110, dd111)
			#undef ROW
			continue;
		}
		q[0] += dd000 * p.real; q[1] += dd000 * p.imag; q[2] += dd000 * p.weight;
		q[3] += dd001 * p.real; q[4] += dd001 * p.imag; q[5] += dd001 * p.weight;
		q += 3UL * mdl_x;
		q[0] += dd010 * p.real; q[1] += dd010 * p.imag; q[2] += dd010 * p.weight;
		q[3] += dd011 * p.real; q[4] += dd011 * p.imag; q[5] += dd011 * p.weight;
		q += 3UL * (mdl_x_mdl_y - mdl_x);
		q[0] += dd100 * p.real; q[1] += dd100 * p.imag; q[2] += dd100 * p.weight;
		q[3] += dd101 * p.real; q[4] += dd101 * p.imag; q[5] += dd101 * p.weight;
		q += 3UL * mdl_x;
		q[0] += dd110 * p.real; q[1] += dd110 * p.imag; q[2] += dd110 * p.weight;
		q[3] += dd111 * p.real; q[4] += dd111 * p.imag; q[5] += dd111 * p.weight;
	}
}

static const Vol *g_vol;
static void ref_add(const Pixel &p)
{
	const Vol &m = *g_vol;
	const int x0 = tt_floor(p.xp), y0 = tt_floor(p.yp), z0 = tt_floor(p.zp);
	const double fx = (double)p.xp - x0, fy = (double)p.yp - y0, fz = (double)p.zp - z0;
	const size_t base = ((size_t)(z0 - m.initZ) * m.Y + (y0 - m.initY)) * m.X + x0;
	for (int dz = 0; dz < 2; dz++) for (int dy = 0; dy < 2; dy++) for (int dx = 0; dx < 2; dx++)
	{
		const double g = (dz ? fz : 1 - fz) * (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx);
		double *q = &ref[3 * (base + ((size_t)dz * m.Y + dy) * m.X + dx)];
		q[0] += g * p.real; q[1] += g * p.imag; q[2] += g * p.weight;
	}
}
// REF=1 FIX=1: the same terms also in integers, as a core without hardware float would add them (the Blackhole
// kernel cores are rv32im, float is a library call). Fractions in Q24 (exact for a float32 coordinate of magnitude
// >= 1), weights rounded to Q<WB>, values rounded to 2^-VS, products exact, sums exact in a wide accumulator.
// Prints the bits a value and a voxel sum need and the relative L2 distance from the float64 volume.
static std::vector<__int128> fix;
static int WB = 31, VS = 30;
static double fix_vmax;
static void fix_add(const Pixel &p)
{
	const Vol &m = *g_vol;
	const int x0 = tt_floor(p.xp), y0 = tt_floor(p.yp), z0 = tt_floor(p.zp);
	const int64_t one = 1 << 24;
	const int64_t fx = std::llround(((double)p.xp - x0) * one), fy = std::llround(((double)p.yp - y0) * one), fz = std::llround(((double)p.zp - z0) * one);
	const int64_t v[3] = {std::llround(std::ldexp((double)p.real, VS)), std::llround(std::ldexp((double)p.imag, VS)), std::llround(std::ldexp((double)p.weight, VS))};
	for (int k = 0; k < 3; k++) fix_vmax = std::max(fix_vmax, std::fabs((double)v[k]));
	const size_t base = ((size_t)(z0 - m.initZ) * m.Y + (y0 - m.initY)) * m.X + x0;
	for (int dz = 0; dz < 2; dz++) for (int dy = 0; dy < 2; dy++)
	{
		const int64_t zy = ((dz ? fz : one - fz) * (dy ? fy : one - fy) + (1ll << (47 - WB))) >> (48 - WB);   // Q<WB>
		for (int dx = 0; dx < 2; dx++)
		{
			const int64_t g = (zy * (dx ? fx : one - fx) + (1 << 23)) >> 24;                                   // Q<WB>
			__int128 *q = &fix[3 * (base + ((size_t)dz * m.Y + dy) * m.X + dx)];
			for (int k = 0; k < 3; k++) q[k] += (__int128)g * v[k];
		}
	}
}
static void apply_fwd(std::vector<Pixel> &s) { const double t = cpu_ns(); apply(*g_vol, s.data(), 0, s.size()); s.clear(); t_inline += cpu_ns() - t; }
enum { BAND = 32 };
static double t_sort, t_apply;
static std::vector<Pixel> sorted, part;
static std::vector<unsigned> start;

static void flush(char mode, const Vol &m, const Pixel *b, size_t n)
{
	const int bands = (m.Y + BAND - 1) / BAND;
	const double t0 = cpu_ns();
	if (sorted.size() < n) sorted.resize(n);
	#define TILE(p) ((size_t)(tt_floor((p).zp) - m.initZ) * bands + (tt_floor((p).yp) - m.initY) / BAND)
	if (mode == 'a')
	{
		start.assign((size_t)m.Z * bands + 1, 0);
		for (size_t i = 0; i < n; i++) start[TILE(b[i]) + 1]++;
		for (size_t t = 0; t + 1 < start.size(); t++) start[t + 1] += start[t];
		for (size_t i = 0; i < n; i++) sorted[start[TILE(b[i])]++] = b[i];
		const double t1 = cpu_ns();
		apply(m, sorted.data(), 0, n);
		t_sort += t1 - t0; t_apply += cpu_ns() - t1;
		return;
	}
	// by slab: one pass counts, one pass moves, into at most Z / SLAB + 1 streams
	const int slabs = m.Z / SLAB + 1;
	if (part.size() < n) part.resize(n);
	std::vector<size_t> s0(slabs + 1, 0);
	#define SLABOF(p) ((tt_floor((p).zp) - m.initZ) / SLAB)
	for (size_t i = 0; i < n; i++) s0[SLABOF(b[i]) + 1]++;
	for (int s = 0; s < slabs; s++) s0[s + 1] += s0[s];
	{
		std::vector<size_t> at(s0.begin(), s0.end() - 1);
		for (size_t i = 0; i < n; i++) part[at[SLABOF(b[i])]++] = b[i];
	}
	double ts = cpu_ns() - t0, ta = 0;
	for (int s = 0; s < slabs; s++)
	{
		const size_t a0 = s0[s], a1 = s0[s + 1];
		if (a0 == a1) continue;
		const double t1 = cpu_ns();
		const Pixel *run = &part[a0];
		if (mode == 'b')
		{
			const size_t tile0 = (size_t)s * SLAB * bands, tiles = (size_t)SLAB * bands;
			static std::vector<unsigned> cv; cv.resize(tiles + 1); unsigned *cnt = cv.data();
			std::memset(cnt, 0, sizeof(unsigned) * (tiles + 1));
			for (size_t i = a0; i < a1; i++) cnt[TILE(part[i]) - tile0 + 1]++;
			for (size_t t = 0; t < tiles; t++) cnt[t + 1] += cnt[t];
			for (size_t i = a0; i < a1; i++) sorted[a0 + cnt[TILE(part[i]) - tile0]++] = part[i];
			run = &sorted[a0];
		}
		const double t2 = cpu_ns();
		apply(m, run, 0, a1 - a0);
		ts += t2 - t1; ta += cpu_ns() - t2;
	}
	t_sort += ts; t_apply += ta;
}

int main(int argc, char **argv)
{
	if (argc < 4) { std::fprintf(stderr, "usage: splat_bench a|b|c <batch pixels> <sums.*.bin> ...\n"); return 2; }
	const char mode = argv[1][0];
	const size_t batch = std::atol(argv[2]);
	if (std::getenv("AHEAD")) AHEAD = std::atoi(std::getenv("AHEAD"));
	VEC = std::getenv("VEC") != NULL;
	if (std::getenv("SLAB")) SLAB = std::atoi(std::getenv("SLAB"));
	if (std::getenv("SLABBUF")) SLABBUF = std::atoi(std::getenv("SLABBUF"));
	if (std::getenv("RUNS")) RUNS = std::atoi(std::getenv("RUNS"));
	const int reps = std::getenv("REPS") ? std::atoi(std::getenv("REPS")) : 1;
	std::vector<Pixel> log;
	Vol m{};
	double t_log = 0;
	long particles = 0;
	size_t pixels = 0, flushes = 0;
	for (int rep = 0; rep < reps; rep++)
	for (int a = 3; a < argc; a++)
	{
		const Rec r = load(argv[a]);
		if (!m.v)
		{
			m = Vol{I(r, "bp_mdlX"), I(r, "bp_mdlY"), I(r, "bp_mdlZ"), I(r, "bp_mdlInitY"), I(r, "bp_mdlInitZ"), NULL};
			const size_t two = 2u << 20, bytes = ((size_t)m.X * m.Y * m.Z * 12 + two - 1) / two * two;
			m.v = (float *)std::aligned_alloc(two, bytes);
			madvise(m.v, bytes, MADV_HUGEPAGE);
			std::memset(m.v, 0, bytes);
		}
		const double t0 = cpu_ns();
		g_vol = &m;
		if (std::getenv("REF") && ref.empty()) ref.assign((size_t)m.X * m.Y * m.Z * 3, 0.0);
		if (std::getenv("FIX") && fix.empty())
		{
			FIX = true; fix.assign((size_t)m.X * m.Y * m.Z * 3, 0);
			if (std::getenv("WB")) WB = std::atoi(std::getenv("WB"));
			if (std::getenv("VS")) VS = std::atoi(std::getenv("VS"));
		}
		if (mode == 'd' && slabs.empty()) { slabs.resize(m.Z / SLAB + 1); g_vol = &m; if (SLABBUF) for (auto &s : slabs) s.reserve(SLABBUF); }
		log_particle(r, log, m.initZ);
		t_log += cpu_ns() - t0 - t_inline; t_apply += t_inline; t_inline = 0;
		particles++;
		if (mode == 'd')
		{
			size_t n = 0;
			for (auto &s : slabs) n += s.size();
			if (n >= batch || (a == argc - 1 && rep == reps - 1))
			{
				const double t1 = cpu_ns();
				for (auto &s : slabs) { apply(m, s.data(), 0, s.size()); s.clear(); }
				t_apply += cpu_ns() - t1;
				pixels += n; flushes++;
			}
			continue;
		}
		if (log.size() >= batch || (a == argc - 1 && rep == reps - 1))
		{
			flush(mode, m, log.data(), log.size());
			pixels += log.size(); flushes++;
			log.clear();
		}
	}
	uint64_t h = 1469598103934665603ull;
	const uint32_t *u = (const uint32_t *)m.v;
	for (size_t i = 0; i < (size_t)m.X * m.Y * m.Z * 3; i++) h = (h ^ u[i]) * 1099511628211ull;
	std::printf("mode %c batch %zu ahead %d particles %ld pixels %zu (%.0f per particle) flushes %zu | ns per pixel: image+log %.1f sort %.1f apply %.1f | ms per particle: %.2f %.2f %.2f | volume %016llx\n",
		mode, batch, AHEAD, particles, pixels, (double)pixels / particles, flushes, t_log / pixels, t_sort / pixels, t_apply / pixels,
		t_log / particles * 1e-6, t_sort / particles * 1e-6, t_apply / particles * 1e-6, (unsigned long long)h);
	if (!ref.empty())
	{
		double num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
		for (size_t i = 0; i < ref.size(); i++) { const double d = (double)m.v[i] - ref[i]; num[i % 3] += d * d; den[i % 3] += ref[i] * ref[i]; }
		std::printf("float32 volume against float64, relative L2: real %.3e imag %.3e weight %.3e\n", std::sqrt(num[0] / den[0]), std::sqrt(num[1] / den[1]), std::sqrt(num[2] / den[2]));
	}
	if (RUNS)
	{
		size_t tiles = 0; for (size_t i = 0; i < run_tiles.size(); i++) tiles += run_tiles[i];
		std::printf("tile owner, cubes of %d: %.0f pixels and %.1f planes per particle, %.0f runs per particle (%.2f pixels a run), %.0f pixels straddle a face, %zu cubes touched by %ld particles\n",
			RUNS, (double)run_pixels / particles, (double)run_planes / particles, (double)run_count / particles, (double)run_pixels / run_count, (double)run_edge / particles, tiles, particles);
	}
	if (FIX && !ref.empty())
	{
		double num[3] = {0, 0, 0}, den[3] = {0, 0, 0}, amax = 0;
		for (size_t i = 0; i < ref.size(); i++)
		{
			amax = std::max(amax, std::fabs((double)fix[i]));
			const double d = std::ldexp((double)fix[i], -(WB + VS)) - ref[i]; num[i % 3] += d * d; den[i % 3] += ref[i] * ref[i];
		}
		std::printf("integer volume (weights Q%d, values 2^-%d: %.1f bits a value, %.1f bits a voxel sum) against float64, relative L2: real %.3e imag %.3e weight %.3e\n",
			WB, VS, std::log2(fix_vmax) + 1, std::log2(amax) + 1, std::sqrt(num[0] / den[0]), std::sqrt(num[1] / den[1]), std::sqrt(num[2] / den[2]));
	}
	return 0;
}
