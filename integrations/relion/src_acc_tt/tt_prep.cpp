#include "tt_prep.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <fftw3.h>
#include <immintrin.h>
#include <tbb/spin_mutex.h>

// RELION's lock around the single-precision FFTW planner (src/acc/cpu/cpu_ml_optimiser.cpp). Every plan its
// accelerated path makes is made under it, and so are the ones here.
extern tbb::spin_mutex mkl_mutex;

namespace TTPrep
{

bool enabled()
{
	static const bool on = [] { const char *e = getenv("TT_RELION_PREP"); return !(e && e[0] == '0'); }();
	return on;
}

// The plans of forward(): BLOCK rows, the n % BLOCK rows that remain, and k columns for k up to BLOCK. A
// block of BLOCK rows or columns starts a multiple of 64 bytes into its buffer, so every call sees the
// alignment its plan was made for. With FFTW_WISDOM_ONLY a plan the wisdom lacks is estimated instead.
// Returns how many were not. Call under mkl_mutex.
static int plan(Tables &t, unsigned flags)
{
	int n = t.n, ix = n / 2 + 1, made = 0;
	const int B = Tables::BLOCK;
	float *r = fftwf_alloc_real((size_t)n * n);
	fftwf_complex *c = fftwf_alloc_complex((size_t)n * ix);
	for (int i = 0; i < 2; i++)
	{
		const int k = i ? n % B : (n >= B ? B : 0);
		t.rows[i] = k ? fftwf_plan_many_dft_r2c(1, &n, k, r, NULL, 1, n, c, NULL, 1, ix, flags) : NULL;
		if (!k)
			continue;
		if (!t.rows[i])
			t.rows[i] = fftwf_plan_many_dft_r2c(1, &n, k, r, NULL, 1, n, c, NULL, 1, ix, FFTW_ESTIMATE);
		else
			made++;
	}
	t.columns[0] = NULL;
	for (int k = 1; k <= B; k++)
	{
		t.columns[k] = fftwf_plan_many_dft(1, &n, k, c, NULL, ix, 1, c, NULL, ix, 1, FFTW_FORWARD, flags);
		if (!t.columns[k])
			t.columns[k] = fftwf_plan_many_dft(1, &n, k, c, NULL, ix, 1, c, NULL, ix, 1, FFTW_FORWARD, FFTW_ESTIMATE);
		else
			made++;
	}
	fftwf_free(r);
	fftwf_free(c);
	return made;
}

// Where the measured plans of an n box are kept: <TT_RELION_PREP_WISDOM>.<n>, under ~/.cache/tt-relion when
// the variable is not set. Empty for TT_RELION_PREP_WISDOM=0: estimated plans, RELION's own planner flag.
static std::string plan_file(int n)
{
	const char *e = getenv("TT_RELION_PREP_WISDOM"), *home = getenv("HOME");
	std::string prefix = e ? e : "";
	if (!e && home)
	{
		prefix = std::string(home) + "/.cache";
		mkdir(prefix.c_str(), 0777);
		prefix += "/tt-relion";
		mkdir(prefix.c_str(), 0777);
		prefix += "/fftw";
	}
	return prefix.empty() || prefix == "0" ? "" : prefix + "." + std::to_string(n);
}

// No file yet: measure the plans (FFTW_MEASURE, about a second) and publish them with link(), which fails when
// another process got there first. Either way this process then plans from the published file, so every rank
// and every later run has the same plans and rounds alike. Call under mkl_mutex.
static bool measure(int n, const std::string &file)
{
	std::string mine = file + ".XXXXXX";
	const int fd = mkstemp(&mine[0]);
	if (fd < 0)
		return false;
	close(fd);
	Tables t;
	t.n = n;
	fftwf_forget_wisdom();
	plan(t, FFTW_MEASURE);
	for (void *p : t.rows) if (p) fftwf_destroy_plan((fftwf_plan) p);
	for (void *p : t.columns) if (p) fftwf_destroy_plan((fftwf_plan) p);
	const bool first = fftwf_export_wisdom_to_filename(mine.c_str()) && link(mine.c_str(), file.c_str()) == 0;
	(void) first;   // losing the race is fine: the winner's file is read below
	unlink(mine.c_str());
	fftwf_forget_wisdom();
	return fftwf_import_wisdom_from_filename(file.c_str());
}

// The expressions of CpuKernels::softMaskBackgroundValue / cosineFilter and CpuKernels::powerClass,
// evaluated once per pixel instead of once per pixel per particle.
static std::unique_ptr<Tables> build(int n, float radius, float edge)
{
	std::unique_ptr<Tables> t(new Tables);
	t->n = n; t->radius = radius; t->edge = edge;
	const float radius_p = radius + edge;
	t->weight.resize((size_t)n * n);
	t->weight_sum = 0.;
	for (int i = 0; i < n * n; i++)
	{
		const int x = i % n - n / 2, y = i / n - n / 2;
		const float r = sqrtf(float(x * x + y * y));
		float w;
		if (r < radius) w = 0.f;
		else if (r > radius_p) w = 1.f;
		else w = 0.5 + 0.5 * cosf((radius_p - r) / edge * M_PI);
		t->weight[i] = w;
		t->weight_sum += w;
	}
	const int ix = n / 2 + 1;
	t->shell.resize((size_t)n * ix);
	for (int v = 0; v < n * ix; v++)
	{
		const int x = v % ix;
		int y = v / ix;
		y = y < ix ? y : y - n;
		const size_t s = (size_t)(sqrtf((float)(x * x + y * y)) + 0.5f);
		t->shell[v] = (s < (size_t)ix && !(x == 0 && y < 0)) ? s : ix;
	}
	const std::string file = plan_file(n);
	tbb::spin_mutex::scoped_lock lock(mkl_mutex);
	const bool have = !file.empty() && (fftwf_import_wisdom_from_filename(file.c_str()) || measure(n, file));
	t->from_wisdom = have ? plan(*t, FFTW_MEASURE | FFTW_WISDOM_ONLY) : (plan(*t, FFTW_ESTIMATE), 0);
	// The file is for these plans only: RELION's own keep planning as they did without it.
	if (have) fftwf_forget_wisdom();
	lock.release();
	if (!file.empty())
		fprintf(stderr, "TTPrep: box %d, %d of %d FFT plans from %s\n", n, t->from_wisdom, Tables::BLOCK + 2, file.c_str());
	return t;
}

const Tables &tables(int n, float radius, float edge)
{
	static thread_local const Tables *last = nullptr;
	if (last && last->n == n && last->radius == radius && last->edge == edge)
		return *last;
	static std::mutex m;
	static std::vector<std::unique_ptr<Tables>> all;
	std::lock_guard<std::mutex> lock(m);
	for (auto &t : all)
		if (t->n == n && t->radius == radius && t->edge == edge)
			return *(last = t.get());
	all.push_back(build(n, radius, edge));
	return *(last = all.back().get());
}

namespace
{
struct Buffers : Work
{
	int n;
	Buffers() : Work{nullptr, nullptr, nullptr}, n(0) {}
	~Buffers() { release(); }
	void release() { fftwf_free(shifted); fftwf_free(real); fftwf_free(freq); }
};
}

Work &work(int n)
{
	static thread_local Buffers b;
	if (b.n != n)
	{
		b.release();
		b.shifted = fftwf_alloc_real((size_t)n * n);
		b.real = fftwf_alloc_real((size_t)n * n);
		b.freq = (float*) fftwf_alloc_complex((size_t)n * (n / 2 + 1));
		b.n = n;
	}
	return b;
}

void forward(const Tables &t, const float *real, float *freq, int columns)
{
	const int n = t.n, ix = n / 2 + 1, B = Tables::BLOCK;
	fftwf_complex *c = (fftwf_complex*) freq;
	int y = 0;
	for (; y + B <= n; y += B)
		fftwf_execute_dft_r2c((fftwf_plan) t.rows[0], (float*) real + (size_t)y * n, c + (size_t)y * ix);
	if (y < n)
		fftwf_execute_dft_r2c((fftwf_plan) t.rows[1], (float*) real + (size_t)y * n, c + (size_t)y * ix);
	int x = 0;
	for (; x + B <= columns; x += B)
		fftwf_execute_dft((fftwf_plan) t.columns[B], c + x, c + x);
	if (x < columns)
		fftwf_execute_dft((fftwf_plan) t.columns[columns - x], c + x, c + x);
}

void center(const float *in, int n, float *out)
{
	const int h = n / 2;
	for (int y = 0; y < n; y++)
	{
		const float *s = in + (size_t)y * n;
		float *d = out + (size_t)((y + h) % n) * n;
		memcpy(d + h, s, sizeof(float) * h);
		memcpy(d, s + h, sizeof(float) * h);
	}
}

void mask_center(const Tables &t, const float *in, float *out)
{
	const int n = t.n, h = n / 2;
	const float *w = t.weight.data();
	double sum = 0.;
	#pragma omp simd reduction(+:sum)
	for (int i = 0; i < n * n; i++)
		sum += w[i] * in[i];
	const float bg = sum / t.weight_sum;
	for (int y = 0; y < n; y++)
	{
		const float *s = in + (size_t)y * n, *wy = w + (size_t)y * n;
		float *d = out + (size_t)((y + h) % n) * n;
		#pragma omp simd
		for (int x = 0; x < h; x++) d[x + h] = s[x] * (1.f - wy[x]) + bg * wy[x];
		#pragma omp simd
		for (int x = h; x < n; x++) d[x - h] = s[x] * (1.f - wy[x]) + bg * wy[x];
	}
}

namespace
{
__attribute__((target("avx512f")))
double dot_f32_to_f64_avx512(const float *a, const float *b, int n)
{
	__m512d acc = _mm512_setzero_pd();
	int i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d va = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
		__m512d vb = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
		acc = _mm512_fmadd_pd(va, vb, acc);
	}
	double sum = _mm512_reduce_add_pd(acc);
	for (; i < n; i++) sum += (double)a[i] * (double)b[i];
	return sum;
}

__attribute__((target("avx2,fma")))
double dot_f32_to_f64_avx2(const float *a, const float *b, int n)
{
	__m256d acc = _mm256_setzero_pd();
	int i = 0;
	for (; i + 4 <= n; i += 4)
	{
		__m256d va = _mm256_cvtps_pd(_mm_loadu_ps(a + i));
		__m256d vb = _mm256_cvtps_pd(_mm_loadu_ps(b + i));
		acc = _mm256_fmadd_pd(va, vb, acc);
	}
	double tmp[4];
	_mm256_storeu_pd(tmp, acc);
	double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
	for (; i < n; i++) sum += (double)a[i] * (double)b[i];
	return sum;
}

static inline double dot_f32_to_f64(const float *a, const float *b, int n)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
	if (has_avx512) return dot_f32_to_f64_avx512(a, b, n);
	if (has_avx2) return dot_f32_to_f64_avx2(a, b, n);
	double sum = 0.0;
	for (int i = 0; i < n; i++) sum += (double)a[i] * (double)b[i];
	return sum;
}

__attribute__((target("avx512f")))
void mask_row_avx512(const float *s, const float *w, float bg, float *d, int n)
{
	const __m512 vbg = _mm512_set1_ps(bg);
	int x = 0;
	for (; x + 16 <= n; x += 16)
	{
		__m512 vs = _mm512_loadu_ps(s + x);
		__m512 vw = _mm512_loadu_ps(w + x);
		__m512 vr = _mm512_fmadd_ps(vw, _mm512_sub_ps(vbg, vs), vs);
		_mm512_storeu_ps(d + x, vr);
	}
	for (; x < n; x++) d[x] = s[x] + w[x] * (bg - s[x]);
}

__attribute__((target("avx2,fma")))
void mask_row_avx2(const float *s, const float *w, float bg, float *d, int n)
{
	const __m256 vbg = _mm256_set1_ps(bg);
	int x = 0;
	for (; x + 8 <= n; x += 8)
	{
		__m256 vs = _mm256_loadu_ps(s + x);
		__m256 vw = _mm256_loadu_ps(w + x);
		__m256 vr = _mm256_fmadd_ps(vw, _mm256_sub_ps(vbg, vs), vs);
		_mm256_storeu_ps(d + x, vr);
	}
	for (; x < n; x++) d[x] = s[x] + w[x] * (bg - s[x]);
}

template <typename R>
void shift_center_bg_impl(const R *img, int n, float norm, int dx, int dy,
                          const Tables &t, float *shifted, float *centered, float &bg_out)
{
	const int h = n / 2;
	if (dx >= n || dx <= -n || dy >= n || dy <= -n)
	{
		std::memset(shifted, 0, sizeof(float) * (size_t)n * n);
		std::memset(centered, 0, sizeof(float) * (size_t)n * n);
		bg_out = 0.0f;
		return;
	}
	const int x0 = dx < 0 ? -dx : 0, x1 = dx > 0 ? n - dx : n;
	const int y0 = dy < 0 ? -dy : 0, y1 = dy > 0 ? n - dy : n;
	const int dst_y0 = y0 + dy, dst_y1 = y1 + dy;
	for (int ry = 0; ry < dst_y0; ry++)
	{
		std::memset(shifted + (size_t)ry * n, 0, sizeof(float) * (size_t)n);
		std::memset(centered + (size_t)((ry + h) % n) * n, 0, sizeof(float) * (size_t)n);
	}
	for (int ry = dst_y1; ry < n; ry++)
	{
		std::memset(shifted + (size_t)ry * n, 0, sizeof(float) * (size_t)n);
		std::memset(centered + (size_t)((ry + h) % n) * n, 0, sizeof(float) * (size_t)n);
	}
	const float *w = t.weight.data();
	const int len = x1 - x0;
	double sum = 0.0;
	for (int y = y0; y < y1; y++)
	{
		const int ry = y + dy;
		const R *s = img + (size_t)y * n;
		float *sr = shifted + (size_t)ry * n;
		if (dx > 0)
			std::memset(sr, 0, sizeof(float) * (size_t)dx);
		else if (dx < 0)
			std::memset(sr + (n + dx), 0, sizeof(float) * (size_t)(-dx));
		float *d = sr + dx;
		if (norm != 1.0f)
		{
			#pragma omp simd
			for (int x = x0; x < x1; x++) d[x] = (float)s[x] * norm;
		}
		else if (sizeof(R) == sizeof(float))
		{
			std::memcpy(d + x0, s + x0, sizeof(float) * (size_t)len);
		}
		else
		{
			#pragma omp simd
			for (int x = x0; x < x1; x++) d[x] = (float)s[x];
		}
		// sr is hot in L1d (1.44 KB for n=360): quadrant-swap to centered and accumulate bg sum now.
		float *cr = centered + (size_t)((ry + h) % n) * n;
		std::memcpy(cr + h, sr, sizeof(float) * (size_t)h);
		std::memcpy(cr, sr + h, sizeof(float) * (size_t)h);
		sum += dot_f32_to_f64(w + (size_t)ry * n, sr, n);
	}
	bg_out = (float)(sum / t.weight_sum);
}
}

void shift_center_bg(const float *img, int n, float norm, int dx, int dy,
                     const Tables &t, float *shifted, float *centered, float &bg_out)
{
	shift_center_bg_impl(img, n, norm, dx, dy, t, shifted, centered, bg_out);
}

void shift_center_bg(const double *img, int n, float norm, int dx, int dy,
                     const Tables &t, float *shifted, float *centered, float &bg_out)
{
	shift_center_bg_impl(img, n, norm, dx, dy, t, shifted, centered, bg_out);
}

void mask_center_with_bg(const Tables &t, const float *in, float bg, float *out)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
	const int n = t.n, h = n / 2;
	const float *w = t.weight.data();
	for (int y = 0; y < n; y++)
	{
		const float *s = in + (size_t)y * n, *wy = w + (size_t)y * n;
		float *d = out + (size_t)((y + h) % n) * n;
		if (has_avx512)
		{
			mask_row_avx512(s, wy, bg, d + h, h);
			mask_row_avx512(s + h, wy + h, bg, d, h);
		}
		else if (has_avx2)
		{
			mask_row_avx2(s, wy, bg, d + h, h);
			mask_row_avx2(s + h, wy + h, bg, d, h);
		}
		else
		{
			#pragma omp simd
			for (int x = 0; x < h; x++) d[x + h] = s[x] + wy[x] * (bg - s[x]);
			#pragma omp simd
			for (int x = h; x < n; x++) d[x - h] = s[x] + wy[x] * (bg - s[x]);
		}
	}
}

__attribute__((target("avx512f")))
static void power_accum_avx512(const float *f, const uint16_t *shell, int nv, double *a)
{
	int v = 0;
	for (; v + 4 <= nv; v += 4)
	{
		__m512d vd = _mm512_cvtps_pd(_mm256_loadu_ps(f + 2 * v));
		__m512d sq = _mm512_mul_pd(vd, vd);
		alignas(64) double p[8];
		_mm512_store_pd(p, sq);
		a[shell[v + 0]] += p[0] + p[1];
		a[shell[v + 1]] += p[2] + p[3];
		a[shell[v + 2]] += p[4] + p[5];
		a[shell[v + 3]] += p[6] + p[7];
	}
	for (; v < nv; v++)
	{
		const double re = (double)f[2 * v], im = (double)f[2 * v + 1];
		a[shell[v]] += re * re + im * im;
	}
}

double power(const Tables &t, const float *f, float scale, int first, double *spectrum)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	const int ix = t.n / 2 + 1;
	const int nv = t.n * ix;
	const uint16_t *shell = t.shell.data();
	static thread_local std::vector<double> acc;
	acc.assign(ix + 1, 0.);
	double *a = acc.data();
	if (has_avx512)
	{
		power_accum_avx512(f, shell, nv, a);
	}
	else
	{
		int v = 0;
		for (; v + 4 <= nv; v += 4)
		{
			const float r0 = f[2 * v + 0], i0 = f[2 * v + 1];
			const float r1 = f[2 * v + 2], i1 = f[2 * v + 3];
			const float r2 = f[2 * v + 4], i2 = f[2 * v + 5];
			const float r3 = f[2 * v + 6], i3 = f[2 * v + 7];
			const double p0 = (double)r0 * (double)r0 + (double)i0 * (double)i0;
			const double p1 = (double)r1 * (double)r1 + (double)i1 * (double)i1;
			const double p2 = (double)r2 * (double)r2 + (double)i2 * (double)i2;
			const double p3 = (double)r3 * (double)r3 + (double)i3 * (double)i3;
			const uint16_t s0 = shell[v + 0], s1 = shell[v + 1], s2 = shell[v + 2], s3 = shell[v + 3];
			a[s0] += p0;
			a[s1] += p1;
			a[s2] += p2;
			a[s3] += p3;
		}
		for (; v < nv; v++)
		{
			const float re = f[2 * v], im = f[2 * v + 1];
			a[shell[v]] += (double)re * (double)re + (double)im * (double)im;
		}
	}
	const double s2 = (double)scale * (double)scale;
	double high = 0.;
	for (int s = 0; s < ix; s++)
	{
		const double ps = a[s] * s2;
		spectrum[s] = ps;
		if (s >= first) high += ps;
	}
	return high;
}

// glibc's vector math (libmvec, linked through -lm): sin and exp of 4 (AVX2) or 8 (AVX-512) doubles.
extern "C" {
__m256d _ZGVdN4v_sin(__m256d);
__m256d _ZGVdN4v_exp(__m256d);
__m512d _ZGVeN8v_sin(__m512d);
__m512d _ZGVeN8v_exp(__m512d);
}

__attribute__((target("avx512f")))
static void sin_exp8(const double *phase, const double *arg, int n, double *s, double *e)
{
	for (int j = 0; j < n; j += 8)
		_mm512_storeu_pd(s + j, _ZGVeN8v_sin(_mm512_loadu_pd(phase + j)));
	if (e)
		for (int j = 0; j < n; j += 8)
			_mm512_storeu_pd(e + j, _ZGVeN8v_exp(_mm512_loadu_pd(arg + j)));
}

__attribute__((target("avx2")))
static void sin_exp4(const double *phase, const double *arg, int n, double *s, double *e)
{
	for (int j = 0; j < n; j += 4)
		_mm256_storeu_pd(s + j, _ZGVdN4v_sin(_mm256_loadu_pd(phase + j)));
	if (e)
		for (int j = 0; j < n; j += 4)
			_mm256_storeu_pd(e + j, _ZGVdN4v_exp(_mm256_loadu_pd(arg + j)));
}

void ctf(const Ctf &c, double xs, double ys, bool do_abs, bool only_flip_phases, bool intact_first_peak,
         bool damping, int ydim, int xdim, double *out)
{
	static const bool avx512 = __builtin_cpu_supports("avx512f");
	static const bool avx2 = __builtin_cpu_supports("avx2");
	static thread_local std::vector<double> buf;
	const int m = (xdim + 7) & ~7;
	buf.assign((size_t)4 * m, 0.);
	double *phase = buf.data(), *arg = phase + m, *s = arg + m, *e = s + m;
	const bool decay = damping && c.K4 != 0.;   // exp(K4 * u2) is exactly 1 when K4 is 0
	const double inv_xs = 1.0 / xs;
	const double c1_ax = c.K1 * c.Axx;
	const double c1_2axy_base = 2.0 * c.K1 * c.Axy;
	const double c1_ay_base = c.K1 * c.Ayy;
	const double c_off = -c.K5 - c.K3;
	for (int i = 0; i < ydim; i++)
	{
		// FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM2D, and the body of CTF::getCTF up to its sin
		const double Y = (double)(i < xdim ? i : i - ydim) / ys;
		const double Y2 = Y * Y;
		const double c1_2axy = c1_2axy_base * Y;
		const double c1_ay = c1_ay_base * Y2 + c_off;
		#pragma omp simd
		for (int j = 0; j < xdim; j++)
		{
			const double X = (double)j * inv_xs;
			const double X2 = X * X;
			const double u2 = X2 + Y2;
			phase[j] = c1_ax * X2 + c1_2axy * X + c1_ay + c.K2 * (u2 * u2);
			arg[j] = c.K4 * u2;
		}
		if (avx512)
			sin_exp8(phase, arg, m, s, decay ? e : nullptr);
		else if (avx2)
			sin_exp4(phase, arg, m, s, decay ? e : nullptr);
		else
			for (int j = 0; j < xdim; j++)
			{
				s[j] = sin(phase[j]);
				if (decay) e[j] = exp(arg[j]);
			}
		// the rest of CTF::getCTF
		double *o = out + (size_t)i * xdim;
		for (int j = 0; j < xdim; j++)
		{
			double v = (intact_first_peak && fabs(phase[j]) < M_PI / 2.) ? 1. : -s[j];
			if (decay) v *= e[j];
			if (do_abs) v = fabs(v);
			else if (only_flip_phases) v = (v < 0.) ? -1. : 1.;
			v *= c.scale;
			if (fabs(v) < 1e-8) v = (v >= 0 ? 1 : -1) * 1e-8;
			o[j] = v;
		}
	}
}

Record::Record(long part) : f(nullptr)
{
	static const char *dir = getenv("TT_RELION_RECORD_PREP");
	static std::atomic<int> left([] { const char *e = getenv("TT_RELION_RECORD_PREP_N"); return e ? atoi(e) : 8; }());
	if (dir && left.fetch_sub(1) > 0)
		f = fopen((std::string(dir) + "/prep." + std::to_string(getpid()) + "." + std::to_string(part) + ".bin").c_str(), "wb");
}

void Record::put(const char *name, const char *dtype, const void *data, size_t item, long ydim, long xdim)
{
	fprintf(f, "%s %s %ld %ld\n", name, dtype, ydim, xdim);
	fwrite(data, item, (size_t)ydim * xdim, f);
}

bool cache_enabled()
{
	static const bool on = [] { const char *e = getenv("TT_RELION_PREP_CACHE"); return e && e[0] != '0' && e[0] != '\0'; }();
	return on;
}

namespace
{
struct ImgCacheEntry
{
	int dx = 0, dy = 0, n = 0;
	std::vector<float> fnomask;
	std::vector<float> fimg;
	std::vector<double> power;
	size_t bytes() const
	{
		return fnomask.size() * sizeof(float) + fimg.size() * sizeof(float) + power.size() * sizeof(double) + sizeof(*this);
	}
};

struct CtfCacheEntry
{
	int ydim = 0, xdim = 0;
	std::vector<float> ctf;
	size_t bytes() const { return ctf.size() * sizeof(float) + sizeof(*this); }
};

constexpr size_t CACHE_SHARDS = 256;
struct ImgShard { std::mutex m; std::unordered_map<long, ImgCacheEntry> map; };
struct CtfShard { std::mutex m; std::unordered_map<long, CtfCacheEntry> map; };

ImgShard g_img_shards[CACHE_SHARDS];
CtfShard g_ctf_shards[CACHE_SHARDS];
std::atomic<size_t> g_cache_bytes{0};

size_t cache_limit_bytes()
{
	static const size_t lim = [] {
		const char *e = getenv("TT_RELION_PREP_CACHE_MB");
		size_t mb = e ? (size_t)strtoull(e, nullptr, 10) : 20480UL;
		return mb * 1024UL * 1024UL;
	}();
	return lim;
}

struct alignas(64) ShmSlotHdr
{
	std::atomic<uint64_t> img_seq;
	int32_t dx, dy, n;
	float fn_scale;
	float fi_scale;
	int32_t pad0;
	std::atomic<uint64_t> ctf_seq;
	int32_t ctf_ydim, ctf_xdim, pad1, pad2;
};

struct ShmCache
{
	char *base = nullptr;
	size_t total_bytes = 0;
	size_t slot_bytes = 0;
	size_t max_slots = 0;
	int n = 0;
	bool use_fp16 = true;
	size_t nf = 0;
	size_t np = 0;
	size_t nctf = 0;
	size_t off_fn = 0;
	size_t off_fi = 0;
	size_t off_pw = 0;
	size_t off_ctf = 0;

	char *slot_ptr(long part_id) const { return base + (size_t)part_id * slot_bytes; }
};

static inline uint16_t f32_to_f16_scalar(float x)
{
	uint32_t bits;
	std::memcpy(&bits, &x, sizeof(bits));
	const uint32_t sign = (bits >> 16) & 0x8000u;
	int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
	uint32_t mant = bits & 0x7fffffu;
	if (exp <= 0)
	{
		if (exp < -10) return (uint16_t)sign;
		mant = (mant | 0x800000u) >> (1 - exp);
		return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
	}
	if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
	return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float f16_to_f32_scalar(uint16_t h)
{
	const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	const uint32_t exp = (h >> 10) & 0x1fu;
	const uint32_t mant = h & 0x3ffu;
	uint32_t bits;
	if (exp == 0)
	{
		if (mant == 0) bits = sign;
		else
		{
			float v = std::ldexp((float)mant, -24);
			return sign ? -v : v;
		}
	}
	else if (exp == 31)
	{
		bits = sign | 0x7f800000u | (mant << 13);
	}
	else
	{
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}
	float out;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

__attribute__((target("avx512f,f16c")))
static void f64_to_f16_avx512(const double *src, uint16_t *dst, size_t n, double inv_scale)
{
	const __m512d vs = _mm512_set1_pd(inv_scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d d = _mm512_mul_pd(_mm512_loadu_pd(src + i), vs);
		__m256 f = _mm512_cvtpd_ps(d);
		__m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm_storeu_si128((__m128i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar((float)(src[i] * inv_scale));
}

__attribute__((target("avx2,f16c")))
static void f64_to_f16_avx2(const double *src, uint16_t *dst, size_t n, double inv_scale)
{
	const __m256d vs = _mm256_set1_pd(inv_scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m128 f0 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(src + i), vs));
		__m128 f1 = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(src + i + 4), vs));
		__m256 f = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);
		__m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm_storeu_si128((__m128i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar((float)(src[i] * inv_scale));
}

__attribute__((target("avx512f,f16c")))
static void f32_to_f16_avx512(const float *src, uint16_t *dst, size_t n, float inv_scale)
{
	const __m512 vs = _mm512_set1_ps(inv_scale);
	size_t i = 0;
	for (; i + 16 <= n; i += 16)
	{
		__m512 f = _mm512_mul_ps(_mm512_loadu_ps(src + i), vs);
		__m256i h = _mm512_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm256_storeu_si256((__m256i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar(src[i] * inv_scale);
}

__attribute__((target("avx2,f16c")))
static void f32_to_f16_avx2(const float *src, uint16_t *dst, size_t n, float inv_scale)
{
	const __m256 vs = _mm256_set1_ps(inv_scale);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m256 f = _mm256_mul_ps(_mm256_loadu_ps(src + i), vs);
		__m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
		_mm_storeu_si128((__m128i *)(dst + i), h);
	}
	for (; i < n; i++) dst[i] = f32_to_f16_scalar(src[i] * inv_scale);
}

__attribute__((target("avx512f,f16c")))
static void f16_to_f64_avx512(const uint16_t *src, double *dst, size_t n, double mult)
{
	const __m512d vm = _mm512_set1_pd(mult);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m128i h = _mm_loadu_si128((const __m128i *)(src + i));
		__m256 f = _mm256_cvtph_ps(h);
		__m512d d = _mm512_mul_pd(_mm512_cvtps_pd(f), vm);
		_mm512_storeu_pd(dst + i, d);
	}
	for (; i < n; i++) dst[i] = (double)f16_to_f32_scalar(src[i]) * mult;
}

__attribute__((target("avx2,f16c")))
static void f16_to_f64_avx2(const uint16_t *src, double *dst, size_t n, double mult)
{
	const __m256d vm = _mm256_set1_pd(mult);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m128i h = _mm_loadu_si128((const __m128i *)(src + i));
		__m256 f = _mm256_cvtph_ps(h);
		__m256d d0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), vm);
		__m256d d1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(f, 1)), vm);
		_mm256_storeu_pd(dst + i, d0);
		_mm256_storeu_pd(dst + i + 4, d1);
	}
	for (; i < n; i++) dst[i] = (double)f16_to_f32_scalar(src[i]) * mult;
}

__attribute__((target("avx512f")))
static void f32_to_f64_avx512(const float *src, double *dst, size_t n, double mult)
{
	const __m512d vm = _mm512_set1_pd(mult);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d d = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(src + i)), vm);
		_mm512_storeu_pd(dst + i, d);
	}
	for (; i < n; i++) dst[i] = (double)src[i] * mult;
}

__attribute__((target("avx2")))
static void f32_to_f64_avx2(const float *src, double *dst, size_t n, double mult)
{
	const __m256d vm = _mm256_set1_pd(mult);
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
	{
		__m256d d = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(src + i)), vm);
		_mm256_storeu_pd(dst + i, d);
	}
	for (; i < n; i++) dst[i] = (double)src[i] * mult;
}

static void f64_to_f16_scaled(const double *src, uint16_t *dst, size_t n, float &scale_out)
{
	static const bool has_avx512_f16 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
	static const bool has_avx2_f16 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
	double mx = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const double a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	if (mx <= 0.0 || !std::isfinite(mx))
	{
		scale_out = 1.0f;
		std::memset(dst, 0, n * sizeof(uint16_t));
		return;
	}
	scale_out = (float)(mx / 32768.0);
	const double inv_scale = 32768.0 / mx;
	if (has_avx512_f16) f64_to_f16_avx512(src, dst, n, inv_scale);
	else if (has_avx2_f16) f64_to_f16_avx2(src, dst, n, inv_scale);
	else for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16_scalar((float)(src[i] * inv_scale));
}

static void f32_to_f16_scaled(const float *src, uint16_t *dst, size_t n, float post_scale, float &scale_out)
{
	static const bool has_avx512_f16 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
	static const bool has_avx2_f16 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
	float mx = 0.0f;
	for (size_t i = 0; i < n; i++)
	{
		const float a = std::fabs(src[i]);
		if (a > mx) mx = a;
	}
	if (mx <= 0.0f || !std::isfinite(mx))
	{
		scale_out = 1.0f;
		std::memset(dst, 0, n * sizeof(uint16_t));
		return;
	}
	scale_out = (mx / 32768.0f) * post_scale;
	const float inv_scale = 32768.0f / mx;
	if (has_avx512_f16) f32_to_f16_avx512(src, dst, n, inv_scale);
	else if (has_avx2_f16) f32_to_f16_avx2(src, dst, n, inv_scale);
	else for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16_scalar(src[i] * inv_scale);
}

static void f16_to_f64_scaled(const uint16_t *src, double *dst, size_t n, double mult)
{
	static const bool has_avx512_f16 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
	static const bool has_avx2_f16 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
	if (has_avx512_f16) f16_to_f64_avx512(src, dst, n, mult);
	else if (has_avx2_f16) f16_to_f64_avx2(src, dst, n, mult);
	else for (size_t i = 0; i < n; i++) dst[i] = (double)f16_to_f32_scalar(src[i]) * mult;
}

static void f32_to_f64_scaled(const float *src, double *dst, size_t n, double mult)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) f32_to_f64_avx512(src, dst, n, mult);
	else if (has_avx2) f32_to_f64_avx2(src, dst, n, mult);
	else for (size_t i = 0; i < n; i++) dst[i] = (double)src[i] * mult;
}

static bool shm_use_fp16()
{
	static const bool on = [] {
		const char *e = getenv("TT_RELION_PREP_CACHE_FP16");
		return !(e && e[0] == '0');
	}();
	return on;
}

std::mutex g_shm_mu;
std::atomic<ShmCache *> g_shm_ptr{nullptr};
bool g_shm_attempted = false;

const char *shm_cache_path()
{
	static const char *p = [] {
		const char *e = getenv("TT_RELION_PREP_CACHE_SHM");
		return (e && e[0] != '\0') ? e : nullptr;
	}();
	return p;
}

ShmCache *get_shm_cache(int n)
{
	ShmCache *cur = g_shm_ptr.load(std::memory_order_acquire);
	if (cur) return cur;
	const char *path = shm_cache_path();
	if (!path || n <= 0) return nullptr;
	std::lock_guard<std::mutex> lk(g_shm_mu);
	cur = g_shm_ptr.load(std::memory_order_relaxed);
	if (cur) return cur;
	if (g_shm_attempted) return nullptr;
	g_shm_attempted = true;

	const bool use_fp16 = shm_use_fp16();
	const size_t elem_bytes = use_fp16 ? sizeof(uint16_t) : sizeof(float);
	const size_t nf = 2UL * (size_t)n * (size_t)(n / 2 + 1);
	const size_t np = (size_t)(n / 2 + 1);
	const size_t nctf = 0UL; // CTFRead2D is <0.8% CPU; omit CTF from SHM to fit 100% of particles
	const size_t off_fn = sizeof(ShmSlotHdr);
	const size_t off_fi = off_fn + nf * elem_bytes;
	const size_t off_pw = (off_fi + nf * elem_bytes + 7UL) & ~7UL;
	const size_t off_ctf = 0UL;
	const size_t slot_bytes = (off_pw + np * sizeof(double) + 63UL) & ~63UL;
	const size_t max_slots = cache_limit_bytes() / slot_bytes;
	if (max_slots == 0) return nullptr;
	const size_t total_bytes = max_slots * slot_bytes;

	int fd = open(path, O_RDWR | O_CREAT, 0600);
	if (fd < 0) return nullptr;
	struct stat st;
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < total_bytes)
	{
		if (ftruncate(fd, (off_t)total_bytes) != 0) { close(fd); return nullptr; }
	}
	void *p = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (p == MAP_FAILED) return nullptr;

	ShmCache *sc = new ShmCache();
	sc->base = (char *)p;
	sc->total_bytes = total_bytes;
	sc->slot_bytes = slot_bytes;
	sc->max_slots = max_slots;
	sc->n = n;
	sc->use_fp16 = use_fp16;
	sc->nf = nf;
	sc->np = np;
	sc->nctf = nctf;
	sc->off_fn = off_fn;
	sc->off_fi = off_fi;
	sc->off_pw = off_pw;
	sc->off_ctf = off_ctf;
	g_shm_ptr.store(sc, std::memory_order_release);
	return sc;
}
}

bool cache_can_store(long part_id, int n)
{
	if (!cache_enabled()) return false;
	if (ShmCache *sc = get_shm_cache(n))
		return part_id >= 0 && (size_t)part_id < sc->max_slots && n == sc->n;
	return g_cache_bytes.load(std::memory_order_relaxed) < cache_limit_bytes();
}

bool cache_lookup_img_f64(long part_id, int dx, int dy, int cur, int n, float normcorr,
                          double *fnomask_out, double *fimg_out,
                          double *power_out, double &highres_xi2_out)
{
	if (ShmCache *sc = get_shm_cache(n))
	{
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n != sc->n) return false;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s1 = hdr->img_seq.load(std::memory_order_acquire);
		if (s1 == 0 || (s1 & 1UL)) return false;
		if (hdr->dx != dx || hdr->dy != dy || hdr->n != n) return false;
		if (!fnomask_out || !fimg_out)
		{
			std::atomic_thread_fence(std::memory_order_acquire);
			return hdr->img_seq.load(std::memory_order_relaxed) == s1;
		}
		const int ix = n / 2 + 1, ox = cur / 2 + 1;
		const double nc = (double)normcorr;
		if (sc->use_fp16)
		{
			const double fn_mult = (double)hdr->fn_scale * nc;
			const double fi_mult = (double)hdr->fi_scale * nc;
			const uint16_t *fn = reinterpret_cast<const uint16_t *>(sp + sc->off_fn);
			const uint16_t *fi = reinterpret_cast<const uint16_t *>(sp + sc->off_fi);
			for (int i = 0; i < cur; i++)
			{
				const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
				const size_t drow = 2UL * (size_t)i * (size_t)ox;
				const size_t cnt = 2UL * (size_t)ox;
				f16_to_f64_scaled(fn + srow, fnomask_out + drow, cnt, fn_mult);
				f16_to_f64_scaled(fi + srow, fimg_out + drow, cnt, fi_mult);
			}
		}
		else
		{
			const float *fn = reinterpret_cast<const float *>(sp + sc->off_fn);
			const float *fi = reinterpret_cast<const float *>(sp + sc->off_fi);
			for (int i = 0; i < cur; i++)
			{
				const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
				const size_t drow = 2UL * (size_t)i * (size_t)ox;
				const size_t cnt = 2UL * (size_t)ox;
				f32_to_f64_scaled(fn + srow, fnomask_out + drow, cnt, nc);
				f32_to_f64_scaled(fi + srow, fimg_out + drow, cnt, nc);
			}
		}
		if (cur < n && power_out)
		{
			const double nc2 = nc * nc;
			const int np = (int)sc->np;
			const double *pw = reinterpret_cast<const double *>(sp + sc->off_pw);
			#pragma omp simd
			for (int i = 0; i < np; i++) power_out[i] = pw[i] * nc2;
			double high = 0.0;
			const int first = cur / 2 + 1;
			for (int s = first; s < np; s++) high += pw[s];
			highres_xi2_out = high * nc2;
		}
		else
		{
			highres_xi2_out = 0.0;
		}
		std::atomic_thread_fence(std::memory_order_acquire);
		return hdr->img_seq.load(std::memory_order_relaxed) == s1;
	}
	auto &sh = g_img_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	if (it == sh.map.end()) return false;
	const auto &e = it->second;
	if (e.dx != dx || e.dy != dy || e.n != n) return false;
	if (!fnomask_out || !fimg_out) return true;
	const int ix = n / 2 + 1, ox = cur / 2 + 1;
	const double nc = (double)normcorr;
	const float *fn = e.fnomask.data(), *fi = e.fimg.data();
	for (int i = 0; i < cur; i++)
	{
		const size_t srow = 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
		const size_t drow = 2UL * (size_t)i * (size_t)ox;
		const size_t cnt = 2UL * (size_t)ox;
		f32_to_f64_scaled(fn + srow, fnomask_out + drow, cnt, nc);
		f32_to_f64_scaled(fi + srow, fimg_out + drow, cnt, nc);
	}
	if (cur < n && power_out)
	{
		const double nc2 = nc * nc;
		const int np = (int)e.power.size();
		const double *pw = e.power.data();
		#pragma omp simd
		for (int i = 0; i < np; i++) power_out[i] = pw[i] * nc2;
		double high = 0.0;
		const int first = cur / 2 + 1;
		for (int s = first; s < np; s++) high += pw[s];
		highres_xi2_out = high * nc2;
	}
	else
	{
		highres_xi2_out = 0.0;
	}
	return true;
}

void cache_store_img_f64_full(long part_id, int dx, int dy, int n,
                              const double *fnomask_full_f64,
                              const float *fouriers_full_f32, float scale,
                              const double *power_full_f64)
{
	if (ShmCache *sc = get_shm_cache(n))
	{
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n != sc->n) return;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s = hdr->img_seq.load(std::memory_order_relaxed);
		if (s & 1UL) return;
		if (!hdr->img_seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
		hdr->dx = dx; hdr->dy = dy; hdr->n = n;
		double *pw = reinterpret_cast<double *>(sp + sc->off_pw);
		const size_t nf = sc->nf;
		if (sc->use_fp16)
		{
			uint16_t *fn = reinterpret_cast<uint16_t *>(sp + sc->off_fn);
			uint16_t *fi = reinterpret_cast<uint16_t *>(sp + sc->off_fi);
			float fn_s = 1.0f, fi_s = 1.0f;
			f64_to_f16_scaled(fnomask_full_f64, fn, nf, fn_s);
			f32_to_f16_scaled(fouriers_full_f32, fi, nf, scale, fi_s);
			hdr->fn_scale = fn_s;
			hdr->fi_scale = fi_s;
		}
		else
		{
			float *fn = reinterpret_cast<float *>(sp + sc->off_fn);
			float *fi = reinterpret_cast<float *>(sp + sc->off_fi);
			hdr->fn_scale = 1.0f;
			hdr->fi_scale = 1.0f;
			#pragma omp simd
			for (size_t i = 0; i < nf; i++) fn[i] = (float)fnomask_full_f64[i];
			#pragma omp simd
			for (size_t i = 0; i < nf; i++) fi[i] = fouriers_full_f32[i] * scale;
		}
		std::memcpy(pw, power_full_f64, sc->np * sizeof(double));
		hdr->img_seq.store(s + 2UL, std::memory_order_release);
		return;
	}
	const size_t nf = 2UL * (size_t)n * (size_t)(n / 2 + 1);
	const size_t np = (size_t)(n / 2 + 1);
	const size_t need = 2UL * nf * sizeof(float) + np * sizeof(double) + sizeof(ImgCacheEntry);
	auto &sh = g_img_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	const size_t old_b = (it != sh.map.end()) ? it->second.bytes() : 0UL;
	if (need > old_b && g_cache_bytes.load(std::memory_order_relaxed) + (need - old_b) > cache_limit_bytes())
		return;
	auto &e = sh.map[part_id];
	e.dx = dx; e.dy = dy; e.n = n;
	e.fnomask.resize(nf);
	e.fimg.resize(nf);
	float *fn = e.fnomask.data(), *fi = e.fimg.data();
	#pragma omp simd
	for (size_t i = 0; i < nf; i++) fn[i] = (float)fnomask_full_f64[i];
	#pragma omp simd
	for (size_t i = 0; i < nf; i++) fi[i] = fouriers_full_f32[i] * scale;
	e.power.assign(power_full_f64, power_full_f64 + np);
	if (need >= old_b) g_cache_bytes.fetch_add(need - old_b, std::memory_order_relaxed);
	else g_cache_bytes.fetch_sub(old_b - need, std::memory_order_relaxed);
}

bool cache_lookup_ctf(long part_id, int ydim, int xdim, double *ctf_out)
{
	if (ShmCache *sc = g_shm_ptr.load(std::memory_order_acquire))
	{
		const size_t n = (size_t)ydim * (size_t)xdim;
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n > sc->nctf) return false;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s1 = hdr->ctf_seq.load(std::memory_order_acquire);
		if (s1 == 0 || (s1 & 1UL)) return false;
		if (hdr->ctf_ydim != ydim || hdr->ctf_xdim != xdim) return false;
		const float *src = reinterpret_cast<const float *>(sp + sc->off_ctf);
		#pragma omp simd
		for (size_t i = 0; i < n; i++) ctf_out[i] = (double)src[i];
		std::atomic_thread_fence(std::memory_order_acquire);
		return hdr->ctf_seq.load(std::memory_order_relaxed) == s1;
	}
	auto &sh = g_ctf_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	if (it == sh.map.end()) return false;
	const auto &e = it->second;
	if (e.ydim != ydim || e.xdim != xdim) return false;
	const size_t n = e.ctf.size();
	const float *src = e.ctf.data();
	#pragma omp simd
	for (size_t i = 0; i < n; i++) ctf_out[i] = (double)src[i];
	return true;
}

void cache_store_ctf(long part_id, int ydim, int xdim, const double *ctf_in)
{
	if (ShmCache *sc = g_shm_ptr.load(std::memory_order_acquire))
	{
		const size_t n = (size_t)ydim * (size_t)xdim;
		if (part_id < 0 || (size_t)part_id >= sc->max_slots || n > sc->nctf) return;
		char *sp = sc->slot_ptr(part_id);
		auto *hdr = reinterpret_cast<ShmSlotHdr *>(sp);
		uint64_t s = hdr->ctf_seq.load(std::memory_order_relaxed);
		if (s & 1UL) return;
		if (!hdr->ctf_seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
		hdr->ctf_ydim = ydim; hdr->ctf_xdim = xdim;
		float *dst = reinterpret_cast<float *>(sp + sc->off_ctf);
		#pragma omp simd
		for (size_t i = 0; i < n; i++) dst[i] = (float)ctf_in[i];
		hdr->ctf_seq.store(s + 2UL, std::memory_order_release);
		return;
	}
	const size_t n = (size_t)ydim * (size_t)xdim;
	const size_t need = n * sizeof(float) + sizeof(CtfCacheEntry);
	auto &sh = g_ctf_shards[(size_t)part_id & (CACHE_SHARDS - 1)];
	std::lock_guard<std::mutex> lk(sh.m);
	auto it = sh.map.find(part_id);
	const size_t old_b = (it != sh.map.end()) ? it->second.bytes() : 0UL;
	if (need > old_b && g_cache_bytes.load(std::memory_order_relaxed) + (need - old_b) > cache_limit_bytes())
		return;
	auto &e = sh.map[part_id];
	e.ydim = ydim; e.xdim = xdim;
	e.ctf.resize(n);
	float *dst = e.ctf.data();
	#pragma omp simd
	for (size_t i = 0; i < n; i++) dst[i] = (float)ctf_in[i];
	if (need >= old_b) g_cache_bytes.fetch_add(need - old_b, std::memory_order_relaxed);
	else g_cache_bytes.fetch_sub(old_b - need, std::memory_order_relaxed);
}

namespace
{
__attribute__((target("avx512f")))
void trans2_pack_avx512(const double *fimg_reim, const double *ctf,
                        float *dst_re, float *dst_im, size_t n,
                        float inv_scale, bool do_ctf_div)
{
	const __m512i idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
	const __m512i idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
	const __m512d v_inv = _mm512_set1_pd((double)inv_scale);
	const __m512d v_eps = _mm512_set1_pd(1e-8);
	const __m512d v_sign = _mm512_set1_pd(-0.0);
	size_t i = 0;
	if (!do_ctf_div)
	{
		for (; i + 8 <= n; i += 8)
		{
			__m512d a = _mm512_loadu_pd(fimg_reim + 2 * i);
			__m512d b = _mm512_loadu_pd(fimg_reim + 2 * i + 8);
			__m512d re = _mm512_permutex2var_pd(a, idx_re, b);
			__m512d im = _mm512_permutex2var_pd(a, idx_im, b);
			_mm256_storeu_ps(dst_re + i, _mm512_cvtpd_ps(_mm512_mul_pd(re, v_inv)));
			_mm256_storeu_ps(dst_im + i, _mm512_cvtpd_ps(_mm512_mul_pd(im, v_inv)));
		}
	}
	else
	{
		for (; i + 8 <= n; i += 8)
		{
			__m512d a = _mm512_loadu_pd(fimg_reim + 2 * i);
			__m512d b = _mm512_loadu_pd(fimg_reim + 2 * i + 8);
			__m512d re = _mm512_permutex2var_pd(a, idx_re, b);
			__m512d im = _mm512_permutex2var_pd(a, idx_im, b);
			__m512d c = _mm512_loadu_pd(ctf + i);
			__m512d ac = _mm512_castsi512_pd(_mm512_andnot_si512(_mm512_castpd_si512(v_sign), _mm512_castpd_si512(c)));
			__mmask8 m = _mm512_cmp_pd_mask(ac, v_eps, _CMP_GT_OQ);
			__m512d pc = _mm512_mask_div_pd(v_inv, m, v_inv, c);
			pc = _mm512_cvtps_pd(_mm512_cvtpd_ps(pc));
			_mm256_storeu_ps(dst_re + i, _mm512_cvtpd_ps(_mm512_mul_pd(re, pc)));
			_mm256_storeu_ps(dst_im + i, _mm512_cvtpd_ps(_mm512_mul_pd(im, pc)));
		}
	}
	for (; i < n; i++)
	{
		float pc = inv_scale;
		if (do_ctf_div && std::fabs(ctf[i]) > 1e-8)
			pc = (float)((double)pc / ctf[i]);
		dst_re[i] = (float)(fimg_reim[2 * i] * (double)pc);
		dst_im[i] = (float)(fimg_reim[2 * i + 1] * (double)pc);
	}
}

__attribute__((target("avx2")))
void trans2_pack_avx2(const double *fimg_reim, const double *ctf,
                      float *dst_re, float *dst_im, size_t n,
                      float inv_scale, bool do_ctf_div)
{
	const __m256d v_inv = _mm256_set1_pd((double)inv_scale);
	const __m256d v_eps = _mm256_set1_pd(1e-8);
	const __m256d v_sign = _mm256_set1_pd(-0.0);
	size_t i = 0;
	if (!do_ctf_div)
	{
		for (; i + 4 <= n; i += 4)
		{
			__m256d a = _mm256_loadu_pd(fimg_reim + 2 * i);
			__m256d b = _mm256_loadu_pd(fimg_reim + 2 * i + 4);
			__m256d lo = _mm256_unpacklo_pd(a, b);
			__m256d hi = _mm256_unpackhi_pd(a, b);
			__m256d re = _mm256_permute4x64_pd(lo, 0xD8);
			__m256d im = _mm256_permute4x64_pd(hi, 0xD8);
			_mm_storeu_ps(dst_re + i, _mm256_cvtpd_ps(_mm256_mul_pd(re, v_inv)));
			_mm_storeu_ps(dst_im + i, _mm256_cvtpd_ps(_mm256_mul_pd(im, v_inv)));
		}
	}
	else
	{
		for (; i + 4 <= n; i += 4)
		{
			__m256d a = _mm256_loadu_pd(fimg_reim + 2 * i);
			__m256d b = _mm256_loadu_pd(fimg_reim + 2 * i + 4);
			__m256d lo = _mm256_unpacklo_pd(a, b);
			__m256d hi = _mm256_unpackhi_pd(a, b);
			__m256d re = _mm256_permute4x64_pd(lo, 0xD8);
			__m256d im = _mm256_permute4x64_pd(hi, 0xD8);
			__m256d c = _mm256_loadu_pd(ctf + i);
			__m256d ac = _mm256_andnot_pd(v_sign, c);
			__m256d m = _mm256_cmp_pd(ac, v_eps, _CMP_GT_OQ);
			__m256d div = _mm256_div_pd(v_inv, c);
			__m256d pc = _mm256_blendv_pd(v_inv, div, m);
			pc = _mm256_cvtps_pd(_mm256_cvtpd_ps(pc));
			_mm_storeu_ps(dst_re + i, _mm256_cvtpd_ps(_mm256_mul_pd(re, pc)));
			_mm_storeu_ps(dst_im + i, _mm256_cvtpd_ps(_mm256_mul_pd(im, pc)));
		}
	}
	for (; i < n; i++)
	{
		float pc = inv_scale;
		if (do_ctf_div && std::fabs(ctf[i]) > 1e-8)
			pc = (float)((double)pc / ctf[i]);
		dst_re[i] = (float)(fimg_reim[2 * i] * (double)pc);
		dst_im[i] = (float)(fimg_reim[2 * i + 1] * (double)pc);
	}
}

__attribute__((target("avx512f")))
void trans3_deinterleave_avx512(const double *dm_reim, const double *dn_reim,
                                float *dst_re, float *dst_im,
                                float *dst_nre, float *dst_nim, size_t n)
{
	const __m512i idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
	const __m512i idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		__m512d ma = _mm512_loadu_pd(dm_reim + 2 * i);
		__m512d mb = _mm512_loadu_pd(dm_reim + 2 * i + 8);
		_mm256_storeu_ps(dst_re + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(ma, idx_re, mb)));
		_mm256_storeu_ps(dst_im + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(ma, idx_im, mb)));
		__m512d na = _mm512_loadu_pd(dn_reim + 2 * i);
		__m512d nb = _mm512_loadu_pd(dn_reim + 2 * i + 8);
		_mm256_storeu_ps(dst_nre + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(na, idx_re, nb)));
		_mm256_storeu_ps(dst_nim + i, _mm512_cvtpd_ps(_mm512_permutex2var_pd(na, idx_im, nb)));
	}
	for (; i < n; i++)
	{
		dst_re[i] = (float)dm_reim[2 * i];
		dst_im[i] = (float)dm_reim[2 * i + 1];
		dst_nre[i] = (float)dn_reim[2 * i];
		dst_nim[i] = (float)dn_reim[2 * i + 1];
	}
}

__attribute__((target("avx2")))
void trans3_deinterleave_avx2(const double *dm_reim, const double *dn_reim,
                              float *dst_re, float *dst_im,
                              float *dst_nre, float *dst_nim, size_t n)
{
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
	{
		__m256d ma = _mm256_loadu_pd(dm_reim + 2 * i);
		__m256d mb = _mm256_loadu_pd(dm_reim + 2 * i + 4);
		_mm_storeu_ps(dst_re + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpacklo_pd(ma, mb), 0xD8)));
		_mm_storeu_ps(dst_im + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpackhi_pd(ma, mb), 0xD8)));
		__m256d na = _mm256_loadu_pd(dn_reim + 2 * i);
		__m256d nb = _mm256_loadu_pd(dn_reim + 2 * i + 4);
		_mm_storeu_ps(dst_nre + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpacklo_pd(na, nb), 0xD8)));
		_mm_storeu_ps(dst_nim + i, _mm256_cvtpd_ps(_mm256_permute4x64_pd(_mm256_unpackhi_pd(na, nb), 0xD8)));
	}
	for (; i < n; i++)
	{
		dst_re[i] = (float)dm_reim[2 * i];
		dst_im[i] = (float)dm_reim[2 * i + 1];
		dst_nre[i] = (float)dn_reim[2 * i];
		dst_nim[i] = (float)dn_reim[2 * i + 1];
	}
}
}

void window_f64(const float *f, int n, int cur, float scale, double *out)
{
	const int ix = n / 2 + 1, ox = cur / 2 + 1;
	const double sc = (double)scale;
	const size_t cnt = 2UL * (size_t)ox;
	for (int i = 0; i < cur; i++)
	{
		const float *s = f + 2UL * (size_t)(i < ox ? i : i - cur + n) * (size_t)ix;
		double *d = out + 2UL * (size_t)i * (size_t)ox;
		f32_to_f64_scaled(s, d, cnt, sc);
	}
}

namespace
{
struct alignas(64) RawShmSlotHdr
{
	std::atomic<uint64_t> seq;
	int32_t n;
	int32_t pad[13];
};

struct RawShmCache
{
	char *base = nullptr;
	size_t total_bytes = 0;
	size_t slot_bytes = 0;
	size_t max_slots = 0;
	int n = 0;

	char *slot_ptr(long part_id) const { return base + (size_t)part_id * slot_bytes; }
};

const char *raw_shm_path()
{
	static const char *p = [] {
		const char *e = getenv("TT_RELION_RAW_SHM");
		return (e && e[0] != '\0' && e[0] != '0') ? e : nullptr;
	}();
	return p;
}

size_t raw_shm_limit_bytes()
{
	static const size_t lim = [] {
		const char *e = getenv("TT_RELION_RAW_SHM_MB");
		size_t mb = e ? (size_t)strtoull(e, nullptr, 10) : 61440UL;
		return mb * 1024UL * 1024UL;
	}();
	return lim;
}

std::mutex g_raw_shm_mu;
std::atomic<RawShmCache *> g_raw_shm_ptr{nullptr};
bool g_raw_shm_attempted = false;

RawShmCache *get_raw_shm(int n)
{
	RawShmCache *cur = g_raw_shm_ptr.load(std::memory_order_acquire);
	if (cur) return cur;
	const char *path = raw_shm_path();
	if (!path || n <= 0) return nullptr;
	std::lock_guard<std::mutex> lk(g_raw_shm_mu);
	cur = g_raw_shm_ptr.load(std::memory_order_relaxed);
	if (cur) return cur;
	if (g_raw_shm_attempted) return nullptr;
	g_raw_shm_attempted = true;

	const size_t npix = (size_t)n * (size_t)n;
	const size_t slot_bytes = (sizeof(RawShmSlotHdr) + npix * sizeof(float) + 63UL) & ~63UL;
	const size_t max_slots = raw_shm_limit_bytes() / slot_bytes;
	if (max_slots == 0) return nullptr;
	const size_t total_bytes = max_slots * slot_bytes;

	int fd = open(path, O_RDWR | O_CREAT, 0600);
	if (fd < 0) return nullptr;
	struct stat st;
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < total_bytes)
	{
		if (ftruncate(fd, (off_t)total_bytes) != 0) { close(fd); return nullptr; }
	}
	void *p = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (p == MAP_FAILED) return nullptr;

	RawShmCache *rc = new RawShmCache();
	rc->base = (char *)p;
	rc->total_bytes = total_bytes;
	rc->slot_bytes = slot_bytes;
	rc->max_slots = max_slots;
	rc->n = n;
	g_raw_shm_ptr.store(rc, std::memory_order_release);
	return rc;
}

__attribute__((target("avx512f")))
void f64_to_f32_avx512(const double *src, float *dst, size_t n)
{
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
		_mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_loadu_pd(src + i)));
	for (; i < n; i++) dst[i] = (float)src[i];
}

__attribute__((target("avx2")))
void f64_to_f32_avx2(const double *src, float *dst, size_t n)
{
	size_t i = 0;
	for (; i + 4 <= n; i += 4)
		_mm_storeu_ps(dst + i, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i)));
	for (; i < n; i++) dst[i] = (float)src[i];
}
}

bool raw_shm_enabled()
{
	return raw_shm_path() != nullptr;
}

const float *raw_shm_get(long part_id, int n)
{
	RawShmCache *rc = get_raw_shm(n);
	if (!rc || part_id < 0 || (size_t)part_id >= rc->max_slots || n != rc->n)
		return nullptr;
	char *sp = rc->slot_ptr(part_id);
	auto *hdr = reinterpret_cast<RawShmSlotHdr *>(sp);
	if (hdr->seq.load(std::memory_order_acquire) != 2UL || hdr->n != n)
		return nullptr;
	return reinterpret_cast<const float *>(sp + sizeof(RawShmSlotHdr));
}

void raw_shm_put(long part_id, int n, const double *src)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	RawShmCache *rc = get_raw_shm(n);
	if (!rc || part_id < 0 || (size_t)part_id >= rc->max_slots || n != rc->n)
		return;
	char *sp = rc->slot_ptr(part_id);
	auto *hdr = reinterpret_cast<RawShmSlotHdr *>(sp);
	uint64_t expected = 0UL;
	if (!hdr->seq.compare_exchange_strong(expected, 1UL, std::memory_order_acquire))
		return;
	float *dst = reinterpret_cast<float *>(sp + sizeof(RawShmSlotHdr));
	const size_t npix = (size_t)n * (size_t)n;
	if (has_avx512) f64_to_f32_avx512(src, dst, npix);
	else if (has_avx2) f64_to_f32_avx2(src, dst, npix);
	else for (size_t i = 0; i < npix; i++) dst[i] = (float)src[i];
	hdr->n = n;
	hdr->seq.store(2UL, std::memory_order_release);
}

void raw_shm_put(long part_id, int n, const float *src)
{
	RawShmCache *rc = get_raw_shm(n);
	if (!rc || part_id < 0 || (size_t)part_id >= rc->max_slots || n != rc->n)
		return;
	char *sp = rc->slot_ptr(part_id);
	auto *hdr = reinterpret_cast<RawShmSlotHdr *>(sp);
	uint64_t expected = 0UL;
	if (!hdr->seq.compare_exchange_strong(expected, 1UL, std::memory_order_acquire))
		return;
	float *dst = reinterpret_cast<float *>(sp + sizeof(RawShmSlotHdr));
	std::memcpy(dst, src, (size_t)n * (size_t)n * sizeof(float));
	hdr->n = n;
	hdr->seq.store(2UL, std::memory_order_release);
}

void trans2_pack(const double *fimg_reim, const double *ctf,
                 float *dst_re, float *dst_im, size_t n,
                 float inv_scale, bool do_ctf_div)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) trans2_pack_avx512(fimg_reim, ctf, dst_re, dst_im, n, inv_scale, do_ctf_div);
	else if (has_avx2) trans2_pack_avx2(fimg_reim, ctf, dst_re, dst_im, n, inv_scale, do_ctf_div);
	else
	{
		for (size_t i = 0; i < n; i++)
		{
			float pc = inv_scale;
			if (do_ctf_div && std::fabs(ctf[i]) > 1e-8)
				pc = (float)((double)pc / ctf[i]);
			dst_re[i] = (float)(fimg_reim[2 * i] * (double)pc);
			dst_im[i] = (float)(fimg_reim[2 * i + 1] * (double)pc);
		}
	}
}

void trans3_deinterleave(const double *dm_reim, const double *dn_reim,
                         float *dst_re, float *dst_im,
                         float *dst_nre, float *dst_nim, size_t n)
{
	static const bool has_avx512 = __builtin_cpu_supports("avx512f");
	static const bool has_avx2 = __builtin_cpu_supports("avx2");
	if (has_avx512) trans3_deinterleave_avx512(dm_reim, dn_reim, dst_re, dst_im, dst_nre, dst_nim, n);
	else if (has_avx2) trans3_deinterleave_avx2(dm_reim, dn_reim, dst_re, dst_im, dst_nre, dst_nim, n);
	else
	{
		for (size_t i = 0; i < n; i++)
		{
			dst_re[i] = (float)dm_reim[2 * i];
			dst_im[i] = (float)dm_reim[2 * i + 1];
			dst_nre[i] = (float)dn_reim[2 * i];
			dst_nim[i] = (float)dn_reim[2 * i + 1];
		}
	}
}

namespace
{
struct alignas(64) PowerSlotHdr
{
	std::atomic<uint64_t> seq;
	int32_t dx;
	int32_t dy;
	int32_t n;
	uint32_t rad_bits;
	uint32_t edge_bits;
	uint32_t pad[9];
};

struct PowerChunk
{
	int n = 0;
	int ix = 0;
	size_t stride = 0;
	std::vector<char> buf;

	explicit PowerChunk(int box_n)
	{
		n = box_n;
		ix = box_n / 2 + 1;
		stride = (sizeof(PowerSlotHdr) + (size_t)ix * sizeof(double) + 63UL) & ~63UL;
		buf.assign(1024UL * stride, 0);
	}

	char *slot(size_t idx) { return buf.data() + idx * stride; }
};

constexpr size_t POWER_CHUNK_SHIFT = 10;
constexpr size_t POWER_CHUNK_MASK = (1UL << POWER_CHUNK_SHIFT) - 1UL;
constexpr size_t POWER_MAX_CHUNKS = 2048; // up to 2,097,152 particles

std::atomic<PowerChunk *> g_power_chunks[POWER_MAX_CHUNKS];
std::mutex g_power_chunk_mu;

bool power_cache_enabled()
{
	static const bool on = [] {
		const char *e = getenv("TT_RELION_POWER_CACHE");
		return !(e && e[0] == '0' && e[1] == '\0');
	}();
	return on;
}

inline uint32_t f32_bits(float v)
{
	uint32_t u = 0;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

PowerChunk *get_power_chunk(size_t ci, int n, bool create)
{
	if (ci >= POWER_MAX_CHUNKS || n <= 0) return nullptr;
	PowerChunk *c = g_power_chunks[ci].load(std::memory_order_acquire);
	if (c || !create) return c;
	std::lock_guard<std::mutex> lk(g_power_chunk_mu);
	c = g_power_chunks[ci].load(std::memory_order_relaxed);
	if (!c)
	{
		c = new PowerChunk(n);
		g_power_chunks[ci].store(c, std::memory_order_release);
	}
	return c;
}
}

bool power_cache_lookup(long part_id, int dx, int dy, const Tables &t,
                        float normcorr_val, int first, double *spectrum_out, double &high_out)
{
	if (!power_cache_enabled() || part_id < 0 || !spectrum_out) return false;
	const size_t ci = (size_t)part_id >> POWER_CHUNK_SHIFT;
	const size_t si = (size_t)part_id & POWER_CHUNK_MASK;
	PowerChunk *c = get_power_chunk(ci, t.n, false);
	if (!c || c->n != t.n) return false;
	char *sp = c->slot(si);
	auto *hdr = reinterpret_cast<PowerSlotHdr *>(sp);
	const uint64_t s1 = hdr->seq.load(std::memory_order_acquire);
	if (s1 == 0UL || (s1 & 1UL)) return false;
	const uint32_t rb = f32_bits(t.radius), eb = f32_bits(t.edge);
	if (hdr->dx != dx || hdr->dy != dy || hdr->n != t.n || hdr->rad_bits != rb || hdr->edge_bits != eb)
		return false;
	const int ix = c->ix;
	const double *src = reinterpret_cast<const double *>(sp + sizeof(PowerSlotHdr));
	const double nc = (double)normcorr_val;
	const double nc2 = nc * nc;
	double high = 0.0;
	for (int s = 0; s < ix; s++)
	{
		const double ps = src[s] * nc2;
		spectrum_out[s] = ps;
		if (s >= first) high += ps;
	}
	std::atomic_thread_fence(std::memory_order_acquire);
	const uint64_t s2 = hdr->seq.load(std::memory_order_relaxed);
	if (s1 != s2) return false;
	high_out = high;
	return true;
}

void power_cache_store(long part_id, int dx, int dy, const Tables &t,
                       float normcorr_val, const double *spectrum_in)
{
	if (!power_cache_enabled() || part_id < 0 || !spectrum_in || normcorr_val == 0.0f) return;
	const size_t ci = (size_t)part_id >> POWER_CHUNK_SHIFT;
	const size_t si = (size_t)part_id & POWER_CHUNK_MASK;
	PowerChunk *c = get_power_chunk(ci, t.n, true);
	if (!c || c->n != t.n) return;
	char *sp = c->slot(si);
	auto *hdr = reinterpret_cast<PowerSlotHdr *>(sp);
	uint64_t s = hdr->seq.load(std::memory_order_relaxed);
	if (s & 1UL) return;
	if (!hdr->seq.compare_exchange_strong(s, s + 1UL, std::memory_order_acquire)) return;
	hdr->dx = dx;
	hdr->dy = dy;
	hdr->n = t.n;
	hdr->rad_bits = f32_bits(t.radius);
	hdr->edge_bits = f32_bits(t.edge);
	const int ix = c->ix;
	double *dst = reinterpret_cast<double *>(sp + sizeof(PowerSlotHdr));
	const double nc = (double)normcorr_val;
	const double inv_nc2 = 1.0 / (nc * nc);
	for (int i = 0; i < ix; i++) dst[i] = spectrum_in[i] * inv_nc2;
	hdr->seq.store(s + 2UL, std::memory_order_release);
}

}
