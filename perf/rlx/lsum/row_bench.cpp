// row_bench <sums.*.bin> ...: the two sums kernels of a late-local iteration in RELION's loop order and with the
// loops interchanged. One thread, thread CPU ms per particle, every timed phase from an evicted cache.
//
// At 0.234 deg a particle keeps ~29 orientations within about a degree of each other, so their slices through the
// reference (and through the back-projected volume) lie within a few voxels of one another. RELION walks one
// orientation's whole image, then the next: every pixel meets its 4 cache lines of the volume cold, 29 times.
//   by orientation  for o: for row: project / shift / sum            (RELION, dead orientations skipped)
//   by row          for row: for o: the same body
// By row, the 29 gathers of an image row fall on the lines the first one fetched. wavg adds into each pixel's three
// float32 sums in the same order (o, then t) either way, so its output is equal to the bit; the bench checks that.
// The splat adds the same products into the volume in another order, so it is equal to rounding only.
//
// Build: g++ -O3 -march=native -ffp-contract=off -std=c++17 row_bench.cpp -o row_bench       HUGE=1: 2 MB pages
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <string>
#include <vector>

#include <immintrin.h>
#include <sys/mman.h>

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

static double cpu_ms()
{
	timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static void evict()
{
	if (std::getenv("WARM")) return;
	static std::vector<char> junk(512u << 20);
	for (size_t i = 0; i < junk.size(); i += 64) junk[i]++;
}

static float *floats(size_t n)
{
	const size_t two = 2u << 20, bytes = (n * 4 + two - 1) / two * two;
	void *p = std::aligned_alloc(two, bytes);
	if (std::getenv("HUGE")) madvise(p, bytes, MADV_HUGEPAGE);
	std::memset(p, 0, bytes);
	return (float *)p;
}

static const bool VEC = std::getenv("VEC");
static const int DIAG = std::getenv("DIAG") ? std::atoi(std::getenv("DIAG")) : 0;

struct Model { const float *v; long X, Y, Z, initY, initZ, maxR2; float pf; };

// AccProjectorKernel::project3Dmodel for 2D data
static inline void project(const Model &m, int x, int y, const float *e, float &re, float &im)
{
	float xp = (e[0] * x + e[1] * y) * m.pf, yp = (e[3] * x + e[4] * y) * m.pf, zp = (e[6] * x + e[7] * y) * m.pf;
	if ((int)(xp * xp + yp * yp + zp * zp) > m.maxR2) { re = im = 0; return; }
	const bool inv = xp < 0;
	if (inv) { xp = -xp; yp = -yp; zp = -zp; }
	const int x0 = std::floor(xp), y0 = std::floor(yp), z0 = std::floor(zp);
	const float fx = xp - x0, fy = yp - y0, fz = zp - z0;
	const float *c = m.v + 2 * ((z0 - m.initZ) * m.X * m.Y + (y0 - m.initY) * m.X + x0);
	const long dy = 2 * m.X, dz = 2 * m.X * m.Y;
	float o[2];
	if (DIAG == 1) { re = fx + fy + fz; im = (float)(c - m.v); return; }      // coordinates alone
	if (DIAG == 2) { re = c[0] + c[dy] + c[dz] + c[dz + dy]; im = fx; return; }   // + the four lines
	if (VEC)
	{
		// the same seven interpolations on (re, im) pairs: one 16-byte load per corner pair, no gather
		const __m128 vx = _mm_set1_ps(fx), vy = _mm_set1_ps(fy), vz = _mm_set1_ps(fz);
		auto along_x = [&](const float *q) { const __m128 v = _mm_loadu_ps(q); return _mm_add_ps(v, _mm_mul_ps(_mm_sub_ps(_mm_movehl_ps(v, v), v), vx)); };
		const __m128 a00 = along_x(c), a10 = along_x(c + dy), a01 = along_x(c + dz), a11 = along_x(c + dz + dy);
		const __m128 b0 = _mm_add_ps(a00, _mm_mul_ps(_mm_sub_ps(a10, a00), vy)), b1 = _mm_add_ps(a01, _mm_mul_ps(_mm_sub_ps(a11, a01), vy));
		const __m128 r = _mm_add_ps(b0, _mm_mul_ps(_mm_sub_ps(b1, b0), vz));
		re = _mm_cvtss_f32(r);
		im = _mm_cvtss_f32(_mm_shuffle_ps(r, r, 1));
		if (inv) im = -im;
		return;
	}
	for (int k = 0; k < 2; k++)
	{
		const float a00 = c[k] + (c[k + 2] - c[k]) * fx, a10 = c[dy + k] + (c[dy + k + 2] - c[dy + k]) * fx;
		const float a01 = c[dz + k] + (c[dz + k + 2] - c[dz + k]) * fx, a11 = c[dz + dy + k] + (c[dz + dy + k + 2] - c[dz + dy + k]) * fx;
		const float b0 = a00 + (a10 - a00) * fy, b1 = a01 + (a11 - a01) * fy;
		o[k] = b0 + (b1 - b0) * fz;
	}
	re = o[0];
	im = inv ? -o[1] : o[1];
}

// The splat volume as relion5-sums-memory.patch keeps it: (re, im, weight) per voxel in one array.
struct Vol3
{
	long X, Y, Z, initY, initZ;
	size_t n;
	float *v;
	Vol3(long x, long y, long z, long iy, long iz) : X(x), Y(y), Z(z), initY(iy), initZ(iz), n(x * y * z), v(floats(3 * n)) {}
	~Vol3() { std::free(v); }
	inline void add2(long i, float g0, float g1, float r, float m, float f)
	{
		float *q = &v[3 * i];
		q[0] += g0 * r; q[1] += g0 * m; q[2] += g0 * f;
		q[3] += g1 * r; q[4] += g1 * m; q[5] += g1 * f;
	}
	inline void splat(float xp, float yp, float zp, float r, float m, float f)
	{
		const int x0 = std::floor(xp), yy = std::floor(yp), zz = std::floor(zp);
		const float fx = xp - x0, fy = yp - yy, fz = zp - zz, mfx = 1 - fx, mfy = 1 - fy, mfz = 1 - fz;
		const long i = ((zz - initZ) * Y + yy - initY) * X + x0;
		add2(i, mfz * mfy * mfx, mfz * mfy * fx, r, m, f);
		add2(i + X, mfz * fy * mfx, mfz * fy * fx, r, m, f);
		add2(i + X * Y, fz * mfy * mfx, fz * mfy * fx, r, m, f);
		add2(i + X * Y + X, fz * fy * mfx, fz * fy * fx, r, m, f);
	}
};

// ---- the fused form: by row, Z = sum_t w' S_t once per (orientation, row) for both kernels, coordinates of a row
// in one vectorised loop, then per pixel four 16-byte loads (projection) or four masked 32-byte updates (splat).
struct Row { std::vector<float> fx, fy, fz, sign; std::vector<int> idx; std::vector<char> ok; Row(int n) : fx(n), fy(n), fz(n), sign(n), idx(n), ok(n) {} };

// cell index and fractions of every pixel of a row; ok = inside the sphere of radius2 r2 (RELION's two tests differ: int() for the projector)
static inline void coords(Row &c, const float *e, int y, int xs, int xe, float pf, float r2, bool trunc, long X, long Y, long initY, long initZ)
{
	for (int x = xs; x < xe; x++)
	{
		float xp = (e[0] * x + e[1] * y) * pf, yp = (e[3] * x + e[4] * y) * pf, zp = (e[6] * x + e[7] * y) * pf;
		const float d = xp * xp + yp * yp + zp * zp;
		c.ok[x] = trunc ? (int)d <= (int)r2 : d <= r2;
		const float sg = xp < 0 ? -1.0f : 1.0f;
		xp *= sg; yp *= sg; zp *= sg;
		const float x0 = std::floor(xp), y0 = std::floor(yp), z0 = std::floor(zp);
		c.fx[x] = xp - x0; c.fy[x] = yp - y0; c.fz[x] = zp - z0; c.sign[x] = sg;
		c.idx[x] = (((int)z0 - (int)initZ) * (int)Y + (int)y0 - (int)initY) * (int)X + (int)x0;
	}
}

static inline void project_row(const Model &m, const Row &c, int xs, int xe, float *re, float *im)
{
	const long dy = 2 * m.X, dz = 2 * m.X * m.Y;
	for (int x = xs; x < xe; x++)
	{
		if (!c.ok[x]) { re[x] = im[x] = 0; continue; }
		if (DIAG == 3) { re[x] = c.fx[x]; im[x] = c.fy[x]; continue; }
		const float *q = m.v + 2 * (long)c.idx[x];
		const __m128 vx = _mm_set1_ps(c.fx[x]), vy = _mm_set1_ps(c.fy[x]), vz = _mm_set1_ps(c.fz[x]);
		auto along_x = [&](const float *p) { const __m128 v = _mm_loadu_ps(p); return _mm_add_ps(v, _mm_mul_ps(_mm_sub_ps(_mm_movehl_ps(v, v), v), vx)); };
		const __m128 a00 = along_x(q), a10 = along_x(q + dy), a01 = along_x(q + dz), a11 = along_x(q + dz + dy);
		const __m128 b0 = _mm_add_ps(a00, _mm_mul_ps(_mm_sub_ps(a10, a00), vy)), b1 = _mm_add_ps(a01, _mm_mul_ps(_mm_sub_ps(a11, a01), vy));
		const __m128 r = _mm_add_ps(b0, _mm_mul_ps(_mm_sub_ps(b1, b0), vz));
		re[x] = _mm_cvtss_f32(r);
		im[x] = c.sign[x] * _mm_cvtss_f32(_mm_shuffle_ps(r, r, 1));
	}
}

static std::vector<double> DRE, DIM, DFW;    // with VOLD the weighted image and its weight are doubles too
// VOLD=2: the thread-owned packed volume. A direct-mapped table of double accumulators, one 64-byte entry per pair
// of x-neighbouring voxels (key = the voxel index of the first). A splat adds to four entries in double; an entry is
// added to the float volume once, when another pair takes its place or at the end of the particle. A particle's
// orientations lie within a degree, so the splats of one image row land on the same few thousand voxels again and
// again: the table stays in L2 and the volume sees one add per (voxel pair, visit) instead of one per splat.
struct PairAcc { int64_t key; double v[6]; long pad; };
static PairAcc *PA = NULL;
static bool VFLOAT = false;
static int PA_BITS = 13;
static long pa_evict = 0, pa_adds = 0;
static inline void pa_flush_one(float *vol, PairAcc &e)
{
	if (e.key < 0) return;
	float *q = vol + 3 * e.key;
	for (int k = 0; k < 6; k++) q[k] += (float)e.v[k];
	e.key = -1;
}
static inline void pa_add(float *vol, long i, __m512d add)
{
	PairAcc &e = PA[((uint64_t)i * 0x9E3779B97F4A7C15ull) >> (64 - PA_BITS)];
	pa_adds++;
	if (e.key != i)
	{
		if (e.key >= 0) { pa_evict++; pa_flush_one(vol, e); }
		e.key = i;
		_mm512_mask_storeu_pd(e.v, 0x3f, add);
		return;
	}
	_mm512_mask_storeu_pd(e.v, 0x3f, _mm512_add_pd(_mm512_maskz_loadu_pd(0x3f, e.v), add));
}
static double *VD = NULL;       // VOLD=1: the fused splat adds into doubles (the particle's private volume), rounded to float once at the end

static inline void splat_row(Vol3 &V, const Row &c, int xmax, const float *re, const float *im, const float *fw)
{
	const long X = V.X, XY = V.X * V.Y;
	for (int x = 0; x < xmax; x++)
	{
		if (!c.ok[x] || fw[x] <= 0) continue;
		if (VD)
		{
			const double fx = c.fx[x], fy = c.fy[x], fz = c.fz[x], r = DRE[x], mi = c.sign[x] * DIM[x], f = DFW[x];
			const __m512d val = _mm512_setr_pd(r, mi, f, r, mi, f, 0, 0), wx = _mm512_setr_pd(1 - fx, 1 - fx, 1 - fx, fx, fx, fx, 0, 0);
			if (VFLOAT)       // VOLD=3: the terms in double, each rounded once and added to the float volume itself
			{
				float *q = V.v + 3 * (long)c.idx[x];
				auto addf = [&](float *p, double a) { _mm256_mask_storeu_ps(p, 0x3f, _mm256_add_ps(_mm256_maskz_loadu_ps(0x3f, p), _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(a), wx), val)))); };
				addf(q, (1 - fz) * (1 - fy)); addf(q + 3 * X, (1 - fz) * fy); addf(q + 3 * XY, fz * (1 - fy)); addf(q + 3 * (XY + X), fz * fy);
				continue;
			}
			if (PA)
			{
				const long i = c.idx[x];
				auto term = [&](double a) { return _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(a), wx), val); };
				pa_add(V.v, i, term((1 - fz) * (1 - fy))); pa_add(V.v, i + X, term((1 - fz) * fy));
				pa_add(V.v, i + XY, term(fz * (1 - fy))); pa_add(V.v, i + XY + X, term(fz * fy));
				continue;
			}
			double *q = VD + 3 * (long)c.idx[x];
			auto add = [&](double *p, double a) { _mm512_mask_storeu_pd(p, 0x3f, _mm512_add_pd(_mm512_maskz_loadu_pd(0x3f, p), _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(a), wx), val))); };
			add(q, (1 - fz) * (1 - fy)); add(q + 3 * X, (1 - fz) * fy); add(q + 3 * XY, fz * (1 - fy)); add(q + 3 * (XY + X), fz * fy);
			continue;
		}
		if (DIAG == 3) { V.v[0] += c.fx[x] + re[x]; continue; }   // everything but the eight voxels
		const float fx = c.fx[x], fy = c.fy[x], fz = c.fz[x], r = re[x], mi = c.sign[x] * im[x], f = fw[x];
		const __m256 val = _mm256_setr_ps(r, mi, f, r, mi, f, 0, 0), wx = _mm256_setr_ps(1 - fx, 1 - fx, 1 - fx, fx, fx, fx, 0, 0);
		float *q = V.v + 3 * (long)c.idx[x];
		auto add = [&](float *p, float a) { _mm256_mask_storeu_ps(p, 0x3f, _mm256_add_ps(_mm256_maskz_loadu_ps(0x3f, p), _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(a), wx), val))); };
		add(q, (1 - fz) * (1 - fy)); add(q + 3 * X, (1 - fz) * fy); add(q + 3 * XY, fz * (1 - fy)); add(q + 3 * (XY + X), fz * fy);
	}
}

static double rel(const float *a, const float *b, size_t n)
{
	double d = 0, s = 0;
	for (size_t i = 0; i < n; i++) { d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); s += (double)b[i] * b[i]; }
	return std::sqrt(d / (s > 0 ? s : 1));
}

int main(int argc, char **argv)
{
	const int TILE = std::getenv("TILE") ? std::atoi(std::getenv("TILE")) : 1 << 20;   // pixels of a row per turn through the orientations
	std::printf("# particle O_sig pairs P kept | wavg by orientation: project, all | by row: project, all | splat by orientation: sums, all | "
	            "by row: sums, all | wavg orders equal to the bit, worst rel err vs record, splat orders rel L2\n");
	double tot[8] = {0}, units_w = 0, units_s = 0, worst_rec = 0, worst_splat = 0;
	double tot_f[2] = {0}, worst_f = 0, worst_fs = 0;
	int count = 0, equal = 0;
	std::string model_path;
	Rec model;
	float *mdl = NULL;
	for (int a = 1; a < argc; a++)
	{
		const Rec r = load(argv[a]);
		if (!r.count("bp_index")) continue;
		const std::string path = argv[a];
		const size_t slash = path.rfind('/'), d1 = path.find('.', slash == std::string::npos ? 0 : slash), d2 = path.find('.', d1 + 1);
		const std::string mp = path.substr(0, slash == std::string::npos ? 0 : slash + 1) + "model." + path.substr(d1 + 1, d2 - d1 - 1) + "." + std::to_string(I(r, "model")) + ".bin";
		if (mp != model_path)
		{
			model = load(mp);
			model_path = mp;
			std::free(mdl);
			const size_t n = model.at("mdlComplex").size() / 4;
			mdl = floats(n);
			std::memcpy(mdl, F(model, "mdlComplex"), n * 4);
		}
		const long nx = I(r, "imgX"), ny = I(r, "imgY"), P = I(r, "image_size"), O = I(r, "orientation_num"), T = I(r, "translation_num"), maxR = I(r, "maxR");
		const Model m{mdl, I(r, "mdlX"), I(r, "mdlY"), I(r, "mdlZ"), I(r, "mdlInitY"), I(r, "mdlInitZ"), I(r, "maxR2_padded"), (float)D(r, "padding_factor")};
		const float *E = F(r, "eulers"), *xr = F(r, "Fimg_real"), *xi = F(r, "Fimg_imag"), *nr = F(r, "Fimg_nomask_real"), *ni = F(r, "Fimg_nomask_imag");
		const float *tx = F(r, "trans_x"), *ty = F(r, "trans_y"), *w = F(r, "weights"), *ctf = F(r, "ctfs"), *minv = F(r, "Minvsigma2s");
		const float sig = (float)D(r, "significant_weight"), wn_inv = 1.0f / (float)D(r, "weight_norm"), pf_bp = (float)D(r, "bp_padding_factor");
		const bool premult = I(r, "ctf_premultiplied"), refctf = I(r, "refs_are_ctf_corrected");
		const float part_scale = (float)D(r, "part_scale");
		const int max_r2_vol = I(r, "bp_maxR2") * pf_bp * pf_bp, half = ny / 2;

		std::vector<std::vector<int>> ts(O);
		std::vector<long> sig_o;
		long pairs = 0, kept = 0;
		for (long o = 0; o < O; o++)
		{
			for (int t = 0; t < T; t++) if (w[o * T + t] >= sig) { ts[o].push_back(t); pairs++; }
			if (!ts[o].empty()) sig_o.push_back(o);
		}
		std::vector<float> sx(T * nx), cx(T * nx), sy(T * ny), cy(T * ny);
		for (int t = 0; t < T; t++)
		{
			for (int x = 0; x < nx; x++) { sx[t * nx + x] = std::sin(x * tx[t]); cx[t * nx + x] = std::cos(x * tx[t]); }
			for (int y = 0; y < ny; y++) { sy[t * ny + y] = std::sin(y * ty[t]); cy[t * ny + y] = std::cos(y * ty[t]); }
		}
		auto phase_y = [&](int t, int y, float &c, float &s) { if (y < 0) { c = cy[t * ny - y]; s = -sy[t * ny - y]; } else { c = cy[t * ny + y]; s = sy[t * ny + y]; } };

		// ---- wavg: one (orientation, row) of the kernel, and the two loop orders around it
		std::vector<float> ref_r(nx), ref_i(nx), out[2][3];
		float sink = 0;
		bool sums;
		float *parts, *XA, *AA;
		auto wavg_row = [&](long o, int iy, int x0, int x1)
		{
			int y = iy, xs = 0, xe = nx;
			if (iy > maxR) { if (iy >= ny - maxR) y = iy - ny; else { xs = maxR; xe = xs + 1; } }
			xs = std::max(xs, x0); xe = std::min(xe, x1);
			if (xs >= xe) return;
			const long px = iy * nx;
			for (int x = xs; x < xe; x++)
			{
				project(m, x, y, E + 9 * o, ref_r[x], ref_i[x]);
				const float s = refctf ? ctf[px + x] : part_scale;
				ref_r[x] *= s; ref_i[x] *= s;
			}
			if (!sums) { sink += ref_r[xs]; return; }
			for (int t : ts[o])
			{
				const float wt = w[o * T + t] * wn_inv;
				float c, s;
				phase_y(t, y, c, s);
				const float *sxr = &sx[t * nx], *cxr = &cx[t * nx];
				for (int x = xs; x < xe; x++)
				{
					const float ss = sxr[x] * c + cxr[x] * s, cc = cxr[x] * c - sxr[x] * s;
					const float tr = cc * xr[px + x] - ss * xi[px + x], ti = cc * xi[px + x] + ss * xr[px + x];
					const float dr = ref_r[x] - tr, di = ref_i[x] - ti;
					parts[px + x] += wt * (dr * dr + di * di);
					XA[px + x] += wt * (ref_r[x] * tr + ref_i[x] * ti);
					AA[px + x] += wt * (ref_r[x] * ref_r[x] + ref_i[x] * ref_i[x]);
				}
			}
		};
		double tw[2][2];
		for (int by_row = 0; by_row < 2; by_row++)
			for (int pass = 0; pass < 2; pass++)        // pass 0: the projections alone, pass 1: the kernel
			{
				for (auto &v : out[by_row]) v.assign(P, 0);
				parts = out[by_row][0].data(); XA = out[by_row][1].data(); AA = out[by_row][2].data();
				sums = pass;
				evict();
				const double t0 = cpu_ms();
				if (by_row) { for (int iy = 0; iy < ny; iy++) for (int x0 = 0; x0 < nx; x0 += TILE) for (long o : sig_o) wavg_row(o, iy, x0, x0 + TILE); }
				else { for (long o : sig_o) for (int iy = 0; iy < ny; iy++) wavg_row(o, iy, 0, nx); }
				tw[by_row][pass] = cpu_ms() - t0;
			}
		bool same = true;
		for (int k = 0; k < 3; k++) same = same && !std::memcmp(out[0][k].data(), out[1][k].data(), P * 4);
		const char *names[3] = {"wdiff2s_parts", "wdiff2s_XA", "wdiff2s_AA"};
		double err = 0;
		for (int k = 0; k < 3; k++) err = std::max(err, rel(out[1][k].data(), F(r, names[k]), P));

		// ---- backprojection: one (orientation, row), the two orders
		Vol3 vol[2] = {Vol3(I(r, "bp_mdlX"), I(r, "bp_mdlY"), I(r, "bp_mdlZ"), I(r, "bp_mdlInitY"), I(r, "bp_mdlInitZ")),
		               Vol3(I(r, "bp_mdlX"), I(r, "bp_mdlY"), I(r, "bp_mdlZ"), I(r, "bp_mdlInitY"), I(r, "bp_mdlInitZ"))};
		std::vector<float> re(nx), im(nx), fw(nx);
		Vol3 *V;
		auto bp_row = [&](long o, int iy)
		{
			const float *e = E + 9 * o;
			const int y = iy > half ? iy - ny : iy;
			const int xmax = std::sqrt((float)(half * half - y * y));
			const long px = iy * nx;
			std::fill(re.begin(), re.begin() + xmax, 0); std::fill(im.begin(), im.begin() + xmax, 0); std::fill(fw.begin(), fw.begin() + xmax, 0);
			for (int t : ts[o])
			{
				const float wt = w[o * T + t];
				float c, s;
				phase_y(t, y, c, s);
				const float *sxr = &sx[t * nx], *cxr = &cx[t * nx];
				for (int x = 0; x < xmax; x++)
				{
					const float g = wt * (wn_inv * minv[px + x] * (premult ? 1.0f : ctf[px + x]));
					fw[x] += g * ctf[px + x];
					const float ss = sxr[x] * c + cxr[x] * s, cc = cxr[x] * c - sxr[x] * s;
					re[x] += (cc * nr[px + x] - ss * ni[px + x]) * g;
					im[x] += (cc * ni[px + x] + ss * nr[px + x]) * g;
				}
			}
			if (!sums) { sink += re[0]; return; }
			for (int x = 0; x < xmax; x++)
			{
				float xp = (e[0] * x + e[1] * y) * pf_bp, yp = (e[3] * x + e[4] * y) * pf_bp, zp = (e[6] * x + e[7] * y) * pf_bp;
				if (xp * xp + yp * yp + zp * zp > max_r2_vol || fw[x] <= 0) continue;
				float mi = im[x];
				if (xp < 0) { xp = -xp; yp = -yp; zp = -zp; mi = -mi; }
				V->splat(xp, yp, zp, re[x], mi, fw[x]);
			}
		};
		for (int iy = 0; iy < ny; iy++) { const int y = iy > half ? iy - ny : iy; kept += (long)std::sqrt((float)(half * half - y * y)); }
		double tb[2][2];
		for (int by_row = 0; by_row < 2; by_row++)
			for (int pass = 0; pass < 2; pass++)        // pass 0: the weighted image alone, pass 1: with the splat
			{
				V = &vol[by_row];
				sums = pass;
				evict();
				const double t0 = cpu_ms();
				if (by_row) { for (int iy = 0; iy < ny; iy++) for (long o : sig_o) bp_row(o, iy); }
				else { for (long o : sig_o) for (int iy = 0; iy < ny; iy++) bp_row(o, iy); }
				tb[by_row][pass] = cpu_ms() - t0;
			}
		const double es = rel(vol[1].v, vol[0].v, 3 * vol[0].n);

		// ---- fused: both kernels in one pass by row
		std::vector<float> fXA(P, 0), fAA(P, 0), fparts(P), zr(nx), zi(nx);
		std::memset(vol[1].v, 0, 3 * vol[1].n * 4);
		if (std::getenv("VOLD") && std::atoi(std::getenv("VOLD")) == 2)
		{
			if (std::getenv("PA_BITS")) PA_BITS = std::atoi(std::getenv("PA_BITS"));
			if (!PA) PA = (PairAcc *)std::aligned_alloc(64, sizeof(PairAcc) << PA_BITS);
			for (long k = 0; k < (1L << PA_BITS); k++) PA[k].key = -1;
			VD = (double *)1;               // the double weighted image, not the dense double volume
		}
		else if (std::getenv("VOLD") && std::atoi(std::getenv("VOLD")) == 3) { VFLOAT = true; VD = (double *)1; }
		else if (std::getenv("VOLD"))
		{
			if (!VD) VD = (double *)std::aligned_alloc(4096, (3 * vol[1].n * 8 + 4095) / 4096 * 4096);
			std::memset(VD, 0, 3 * vol[1].n * 8);
		}
		Row c(nx);
		double tf[2];
		for (int pass = 0; pass < 2; pass++)            // pass 0: wavg alone, pass 1: wavg and backprojection
		{
			std::fill(fXA.begin(), fXA.end(), 0); std::fill(fAA.begin(), fAA.end(), 0);
			evict();
			const double t0 = cpu_ms();
			float sw_all = 0;
			std::vector<float> swo(O, 0);
			for (long o : sig_o) { for (int t : ts[o]) swo[o] += w[o * T + t] * wn_inv; sw_all += swo[o]; }
			std::vector<double> dswo(O, 0);        // the same sum in double, for the VOLD splat's weight
			for (long o : sig_o) for (int t : ts[o]) dswo[o] += (double)w[o * T + t] * (double)wn_inv;
			for (int iy = 0; iy < ny; iy++)
			{
				int y = iy, xs = 0, xe = nx;
				if (iy > maxR) { if (iy >= ny - maxR) y = iy - ny; else { xs = maxR; xe = xs + 1; } }
				const int yb = iy > half ? iy - ny : iy, xmax = std::sqrt((float)(half * half - yb * yb));
				const long px = iy * nx;
				const int ze = std::max(xe, xmax);
				for (long o : sig_o)
				{
					std::fill(zr.begin(), zr.begin() + ze, 0); std::fill(zi.begin(), zi.begin() + ze, 0);
					for (int t : ts[o])
					{
						const float wt = w[o * T + t] * wn_inv;
						float cs, sn;
						phase_y(t, yb, cs, sn);
						const float *sxr = &sx[t * nx], *cxr = &cx[t * nx];
						for (int x = 0; x < ze; x++) { zr[x] += wt * (cxr[x] * cs - sxr[x] * sn); zi[x] += wt * (sxr[x] * cs + cxr[x] * sn); }
					}
					coords(c, E + 9 * o, y, xs, xe, m.pf, (float)m.maxR2, true, m.X, m.Y, m.initY, m.initZ);
					project_row(m, c, xs, xe, ref_r.data(), ref_i.data());
					const float sw = swo[o];
					for (int x = xs; x < xe; x++)
					{
						const float s = refctf ? ctf[px + x] : part_scale, rr = ref_r[x] * s, ri = ref_i[x] * s;
						const float yr = zr[x] * xr[px + x] - zi[x] * xi[px + x], yi = zr[x] * xi[px + x] + zi[x] * xr[px + x];
						fXA[px + x] += rr * yr + ri * yi;
						fAA[px + x] += sw * (rr * rr + ri * ri);
					}
					if (!pass) continue;
					for (int x = 0; x < xmax; x++)
					{
						const float g = minv[px + x] * (premult ? 1.0f : ctf[px + x]);
						fw[x] = sw * g * ctf[px + x];
						re[x] = g * (zr[x] * nr[px + x] - zi[x] * ni[px + x]);
						im[x] = g * (zr[x] * ni[px + x] + zi[x] * nr[px + x]);
					}
					if (VD)
					{
						DRE.resize(nx); DIM.resize(nx); DFW.resize(nx);
						for (int x = 0; x < xmax; x++)
						{
							const double g = (double)minv[px + x] * (premult ? 1.0 : (double)ctf[px + x]);
							DFW[x] = dswo[o] * g * ctf[px + x];
							DRE[x] = g * ((double)zr[x] * nr[px + x] - (double)zi[x] * ni[px + x]);
							DIM[x] = g * ((double)zr[x] * ni[px + x] + (double)zi[x] * nr[px + x]);
						}
					}
					coords(c, E + 9 * o, yb, 0, xmax, pf_bp, (float)max_r2_vol, false, vol[1].X, vol[1].Y, vol[1].initY, vol[1].initZ);
					splat_row(vol[1], c, xmax, re.data(), im.data(), fw.data());
				}
			}
			for (long i = 0; i < P; i++) fparts[i] = fAA[i] - 2 * fXA[i] + sw_all * (xr[i] * xr[i] + xi[i] * xi[i]);
			if (PA && pass) for (long k = 0; k < (1L << PA_BITS); k++) pa_flush_one(vol[1].v, PA[k]);
			tf[pass] = cpu_ms() - t0;
		}
		const double ef = std::max(rel(fparts.data(), F(r, "wdiff2s_parts"), P), std::max(rel(fXA.data(), F(r, "wdiff2s_XA"), P), rel(fAA.data(), F(r, "wdiff2s_AA"), P)));
		if (VD && !PA && !VFLOAT) for (size_t i = 0; i < 3 * vol[1].n; i++) vol[1].v[i] = (float)VD[i];
		const double efs = rel(vol[1].v, vol[0].v, 3 * vol[0].n);
		if (const char *dump = std::getenv("DUMP"))       // the fused pass's three sums, for the float64 grade (fused_check.py)
		{
			const std::string out_path = std::string(dump) + "/fused." + path.substr(slash == std::string::npos ? 0 : slash + 1);
			if (FILE *f = std::fopen(out_path.c_str(), "wb"))
			{
				std::fwrite(fparts.data(), 4, P, f); std::fwrite(fXA.data(), 4, P, f); std::fwrite(fAA.data(), 4, P, f);
				std::fclose(f);
			}
			if (FILE *f = std::fopen((out_path + ".vol").c_str(), "wb"))      // the fused splat, sparse: voxel, real, imag, weight
			{
				for (size_t i = 0; i < vol[1].n; i++)
				{
					const float *q = &vol[1].v[3 * i];
					if (q[0] == 0 && q[1] == 0 && q[2] == 0) continue;
					const float rec[4] = {(float)i, q[0], q[1], q[2]};
					const int64_t at = (int64_t)i;
					std::fwrite(&at, 8, 1, f); std::fwrite(rec + 1, 4, 3, f);
				}
				std::fclose(f);
			}
		}
		tot_f[0] += tf[0]; tot_f[1] += tf[1]; worst_f = std::max(worst_f, ef); worst_fs = std::max(worst_fs, efs);
		if (sink != sink) std::printf("nan\n");

		std::printf("%ld %zu %ld %ld %ld | %.2f %.2f | %.2f %.2f | %.2f %.2f | %.2f %.2f | %s %.1e %.1e\n", I(r, "part_id"), sig_o.size(), pairs, P, kept,
		            tw[0][0], tw[0][1], tw[1][0], tw[1][1], tb[0][0], tb[0][1], tb[1][0], tb[1][1], same ? "equal" : "DIFFER", err, es);
		const double v[8] = {tw[0][0], tw[0][1], tw[1][0], tw[1][1], tb[0][0], tb[0][1], tb[1][0], tb[1][1]};
		for (int i = 0; i < 8; i++) tot[i] += v[i];
		units_w += (double)sig_o.size() * P; units_s += (double)sig_o.size() * kept;
		worst_rec = std::max(worst_rec, err); worst_splat = std::max(worst_splat, es);
		count++; equal += same;
	}
	if (count)
	{
		std::printf("%smean of %d, ms per particle: wavg by orientation %.2f (projection alone %.2f), by row %.2f (%.2f) | "
		            "backproject by orientation %.2f (weighted image alone %.2f), by row %.2f (%.2f)\n", std::getenv("HUGE") ? "HUGE " : "", count,
		            tot[1] / count, tot[0] / count, tot[3] / count, tot[2] / count, tot[5] / count, tot[4] / count, tot[7] / count, tot[6] / count);
		std::printf("ns per (orientation, pixel): wavg %.1f -> %.1f, backproject %.1f -> %.1f | wavg equal to the bit in %d of %d, worst rel err vs record %.1e, "
		            "splat orders differ by rel L2 %.1e at worst\n", tot[1] * 1e6 / units_w, tot[3] * 1e6 / units_w, tot[5] * 1e6 / units_s, tot[7] * 1e6 / units_s,
		            equal, count, worst_rec, worst_splat);
		if (PA) std::printf("pair table 2^%d entries: %.0f adds per particle, %.1f %% of them replaced a pair (one add to the volume each)\n", PA_BITS, (double)pa_adds / count, 100.0 * pa_evict / pa_adds);
		std::printf("fused by row, vector projection and splat: wavg %.2f ms per particle, with backprojection %.2f = %.1f ns per (orientation, pixel) for both | "
		            "worst rel L2: sums vs record %.1e, volume vs RELION's order %.1e\n", tot_f[0] / count, tot_f[1] / count, tot_f[1] * 1e6 / units_w, worst_f, worst_fs);
	}
	return 0;
}
