"""Compiled C + OpenMP helpers for MotionCor3 host preprocessing and polynomial warping.

Compiled once on demand into ~/.cache/tt-cryo/ with an atomic rename so concurrent
processes share one .so without racing. Falls back cleanly to None if no C compiler is available.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile

import numpy as np

_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
static inline int mc_nthreads(int cap) {
    int n = omp_get_max_threads();
    return n > cap ? cap : (n < 1 ? 1 : n);
}
#else
static inline int mc_nthreads(int cap) { (void)cap; return 1; }
#endif


static inline uint16_t f32_to_bf16_rne(float v) {
    union { float f; uint32_t u; } x;
    x.f = v;
    uint32_t u = x.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

void f32_to_bf16_c(const float * __restrict__ src, uint16_t * __restrict__ dst, size_t n) {
    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(4))
    for (size_t i = 0; i < n; i++) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

void warp_frame_poly_bf16_c(
    const float * __restrict__ src,
    uint16_t * __restrict__ dst,
    int h,
    int w,
    const double * __restrict__ c0,
    const double * __restrict__ c1,
    double gx0,
    double gy0
) {
    const float half_h = 0.5f * (float)h;
    const float inv_half_h = 1.0f / (half_h > 1.0f ? half_h : 1.0f);
    const float half_w = 0.5f * (float)w;
    const float inv_half_w = 1.0f / (half_w > 1.0f ? half_w : 1.0f);
    const float max_x = (float)(w - 1);
    const float max_y = (float)(h - 1);

    const float c00 = (float)(c0[0] + gx0);
    const float c01 = (float)c0[1];
    const float c02 = (float)c0[2];
    const float c03 = (float)c0[3];
    const float c04 = (float)c0[4];
    const float c05 = (float)c0[5];

    const float c10 = (float)(c1[0] + gy0);
    const float c11 = (float)c1[1];
    const float c12 = (float)c1[2];
    const float c13 = (float)c1[3];
    const float c14 = (float)c1[4];
    const float c15 = (float)c1[5];

    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(8))
    for (int y = 0; y < h; y++) {
        const float ny = ((float)y - half_h) * inv_half_h;
        const float ny2 = ny * ny;
        const float ax = c00 + c02 * ny + c05 * ny2;
        const float bx = c01 + c04 * ny;
        const float ay = c10 + c12 * ny + c15 * ny2;
        const float by = c11 + c14 * ny;
        uint16_t * __restrict__ out_row = dst + (size_t)y * (size_t)w;

        for (int x = 0; x < w; x++) {
            const float nx = ((float)x - half_w) * inv_half_w;
            float sx = (float)x - (ax + nx * (bx + c03 * nx));
            float sy = (float)y - (ay + nx * (by + c13 * nx));

            if (sx < 0.0f) sx = 0.0f;
            else if (sx > max_x) sx = max_x;
            if (sy < 0.0f) sy = 0.0f;
            else if (sy > max_y) sy = max_y;

            const int x0 = (int)sx;
            const int y0 = (int)sy;
            const int x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
            const int y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
            const float fx = sx - (float)x0;
            const float fy = sy - (float)y0;
            const float omx = 1.0f - fx;
            const float omy = 1.0f - fy;

            const float *r0 = src + (size_t)y0 * (size_t)w;
            const float *r1 = src + (size_t)y1 * (size_t)w;
            const float v0 = omx * r0[x0] + fx * r0[x1];
            const float v1 = omx * r1[x0] + fx * r1[x1];
            out_row[x] = f32_to_bf16_rne(omy * v0 + fy * v1);
        }
    }
}

void warp_frame_poly_c(
    const float * __restrict__ src,
    float * __restrict__ dst,
    int h,
    int w,
    const double * __restrict__ c0,
    const double * __restrict__ c1,
    double gx0,
    double gy0
) {
    const float half_h = 0.5f * (float)h;
    const float inv_half_h = 1.0f / (half_h > 1.0f ? half_h : 1.0f);
    const float half_w = 0.5f * (float)w;
    const float inv_half_w = 1.0f / (half_w > 1.0f ? half_w : 1.0f);
    const float max_x = (float)(w - 1);
    const float max_y = (float)(h - 1);

    const float c00 = (float)(c0[0] + gx0);
    const float c01 = (float)c0[1];
    const float c02 = (float)c0[2];
    const float c03 = (float)c0[3];
    const float c04 = (float)c0[4];
    const float c05 = (float)c0[5];

    const float c10 = (float)(c1[0] + gy0);
    const float c11 = (float)c1[1];
    const float c12 = (float)c1[2];
    const float c13 = (float)c1[3];
    const float c14 = (float)c1[4];
    const float c15 = (float)c1[5];

    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(8))
    for (int y = 0; y < h; y++) {
        const float ny = ((float)y - half_h) * inv_half_h;
        const float ny2 = ny * ny;
        const float ax = c00 + c02 * ny + c05 * ny2;
        const float bx = c01 + c04 * ny;
        const float ay = c10 + c12 * ny + c15 * ny2;
        const float by = c11 + c14 * ny;
        float * __restrict__ out_row = dst + (size_t)y * (size_t)w;

        for (int x = 0; x < w; x++) {
            const float nx = ((float)x - half_w) * inv_half_w;
            float sx = (float)x - (ax + nx * (bx + c03 * nx));
            float sy = (float)y - (ay + nx * (by + c13 * nx));

            if (sx < 0.0f) sx = 0.0f;
            else if (sx > max_x) sx = max_x;
            if (sy < 0.0f) sy = 0.0f;
            else if (sy > max_y) sy = max_y;

            const int x0 = (int)sx;
            const int y0 = (int)sy;
            const int x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
            const int y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);
            const float fx = sx - (float)x0;
            const float fy = sy - (float)y0;
            const float omx = 1.0f - fx;
            const float omy = 1.0f - fy;

            const float *r0 = src + (size_t)y0 * (size_t)w;
            const float *r1 = src + (size_t)y1 * (size_t)w;
            const float v0 = omx * r0[x0] + fx * r0[x1];
            const float v1 = omx * r1[x0] + fx * r1[x1];
            out_row[x] = omy * v0 + fy * v1;
        }
    }
}

void box_downsample_c(
    const float * __restrict__ src,
    float * __restrict__ dst,
    int n_frames,
    int h,
    int w,
    int factor
) {
    const int oh = h / factor;
    const int ow = w / factor;
    const float inv = 1.0f / (float)(factor * factor);
    const size_t src_frame = (size_t)h * (size_t)w;
    const size_t dst_frame = (size_t)oh * (size_t)ow;

    if (factor == 2) {
        #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
        for (int ty = 0; ty < n_frames * oh; ty++) {
            const int t = ty / oh;
            const int oy = ty % oh;
            const float *r0 = src + (size_t)t * src_frame + (size_t)(2 * oy) * (size_t)w;
            const float *r1 = r0 + w;
            float *out_row = dst + (size_t)t * dst_frame + (size_t)oy * (size_t)ow;
            for (int ox = 0; ox < ow; ox++) {
                const int ix = 2 * ox;
                out_row[ox] = 0.25f * (r0[ix] + r0[ix + 1] + r1[ix] + r1[ix + 1]);
            }
        }
        return;
    }

    if (factor == 4) {
        #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
        for (int ty = 0; ty < n_frames * oh; ty++) {
            const int t = ty / oh;
            const int oy = ty % oh;
            const float *r0 = src + (size_t)t * src_frame + (size_t)(4 * oy) * (size_t)w;
            const float *r1 = r0 + w;
            const float *r2 = r1 + w;
            const float *r3 = r2 + w;
            float *out_row = dst + (size_t)t * dst_frame + (size_t)oy * (size_t)ow;
            for (int ox = 0; ox < ow; ox++) {
                const int ix = 4 * ox;
                float s0 = r0[ix] + r0[ix + 1] + r0[ix + 2] + r0[ix + 3];
                float s1 = r1[ix] + r1[ix + 1] + r1[ix + 2] + r1[ix + 3];
                float s2 = r2[ix] + r2[ix + 1] + r2[ix + 2] + r2[ix + 3];
                float s3 = r3[ix] + r3[ix + 1] + r3[ix + 2] + r3[ix + 3];
                out_row[ox] = 0.0625f * (s0 + s1 + s2 + s3);
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
    for (int ty = 0; ty < n_frames * oh; ty++) {
        const int t = ty / oh;
        const int oy = ty % oh;
        const float *fsrc = src + (size_t)t * src_frame;
        float *out_row = dst + (size_t)t * dst_frame + (size_t)oy * (size_t)ow;
        for (int ox = 0; ox < ow; ox++) {
            float acc = 0.0f;
            for (int dy = 0; dy < factor; dy++) {
                const float *r = fsrc + (size_t)(oy * factor + dy) * (size_t)w + (size_t)(ox * factor);
                for (int dx = 0; dx < factor; dx++) {
                    acc += r[dx];
                }
            }
            out_row[ox] = acc * inv;
        }
    }
}


void box_ds2_bf16_and_ds4_f32_c(
    const float * __restrict__ src,
    uint16_t * __restrict__ ds2_bf16,
    float * __restrict__ ds4_f32,
    int h,
    int w
) {
    const int h2 = h >> 1;
    const int w2 = w >> 1;
    const int h4 = h >> 2;
    const int w4 = w >> 2;
    (void)h2;
    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
    for (int y4 = 0; y4 < h4; y4++) {
        const float *r0 = src + (size_t)(4 * y4) * (size_t)w;
        const float *r1 = r0 + w;
        const float *r2 = r1 + w;
        const float *r3 = r2 + w;
        uint16_t *d2_0 = ds2_bf16 + (size_t)(2 * y4) * (size_t)w2;
        uint16_t *d2_1 = d2_0 + w2;
        float *d4 = ds4_f32 + (size_t)y4 * (size_t)w4;
        for (int x4 = 0; x4 < w4; x4++) {
            const int x = 4 * x4;
            const float a00 = 0.25f * (r0[x]     + r0[x + 1] + r1[x]     + r1[x + 1]);
            const float a01 = 0.25f * (r0[x + 2] + r0[x + 3] + r1[x + 2] + r1[x + 3]);
            const float a10 = 0.25f * (r2[x]     + r2[x + 1] + r3[x]     + r3[x + 1]);
            const float a11 = 0.25f * (r2[x + 2] + r2[x + 3] + r3[x + 2] + r3[x + 3]);
            d2_0[2 * x4]     = f32_to_bf16_rne(a00);
            d2_0[2 * x4 + 1] = f32_to_bf16_rne(a01);
            d2_1[2 * x4]     = f32_to_bf16_rne(a10);
            d2_1[2 * x4 + 1] = f32_to_bf16_rne(a11);
            d4[x4] = 0.25f * (a00 + a01 + a10 + a11);
        }
    }
}


void crop_patches_bf16_c(
    const float * __restrict__ ds4,
    uint16_t * __restrict__ out_u16,
    int n_frames,
    int h4,
    int w4,
    int n_patches,
    const int * __restrict__ p_y0,
    const int * __restrict__ p_x0,
    const int * __restrict__ dy_int,
    const int * __restrict__ dx_int,
    int pxh,
    int pxw
) {
    const size_t frame_stride = (size_t)h4 * (size_t)w4;
    const size_t patch_stride = (size_t)pxh * (size_t)pxw;
    const int total = n_patches * n_frames;
    const int max_y = h4 - pxh;
    const int max_x = w4 - pxw;

    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
    for (int pt = 0; pt < total; pt++) {
        const int p = pt / n_frames;
        const int t = pt - p * n_frames;
        int sy = p_y0[p] - dy_int[t];
        int sx = p_x0[p] - dx_int[t];
        if (sy < 0) sy = 0;
        else if (sy > max_y) sy = max_y;
        if (sx < 0) sx = 0;
        else if (sx > max_x) sx = max_x;

        const float *fsrc = ds4 + (size_t)t * frame_stride + (size_t)sy * (size_t)w4 + (size_t)sx;
        uint16_t *dst = out_u16 + (size_t)pt * patch_stride;
        for (int r = 0; r < pxh; r++) {
            const float *srow = fsrc + (size_t)r * (size_t)w4;
            uint16_t *drow = dst + (size_t)r * (size_t)pxw;
            for (int c = 0; c < pxw; c++) {
                drow[c] = f32_to_bf16_rne(srow[c]);
            }
        }
    }
}

void dose_weight_2d_or_4d_c(
    float * __restrict__ step_out,
    float * __restrict__ inv_norm_out,
    int out_h,
    int out_w,
    int n_frames,
    double dose_per_frame,
    double pixel_size_eff,
    double voltage_kv,
    int w_work,
    int use_4d,
    int h1,
    int h2,
    int w1,
    int w2_keep
) {
    const int out_w_half = out_w / 2 + 1;
    const double vscale = (voltage_kv < 250.0) ? 0.8 : 1.0;
    const double inv_h_ps = 1.0 / ((double)out_h * pixel_size_eff);
    const double inv_w_ps = 1.0 / ((double)out_w * pixel_size_eff);
    const int half_h = (out_h + 1) / 2;
    const double nf = (double)n_frames;

    if (use_4d) {
        const size_t total = (size_t)w2_keep * (size_t)w1 * (size_t)h2 * (size_t)h1;
        for (size_t i = 0; i < total; i++) {
            step_out[i] = 0.0f;
            inv_norm_out[i] = 0.0f;
        }
        const size_t s_w2 = (size_t)w1 * (size_t)h2 * (size_t)h1;
        const size_t s_w1 = (size_t)h2 * (size_t)h1;
        const size_t s_h2 = (size_t)h1;

        #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
        for (int y = 0; y < out_h; y++) {
            const int fy_i = (y < half_h) ? y : (y - out_h);
            const double fy = (double)fy_i * inv_h_ps;
            const double fy2 = fy * fy;
            const int ih2 = y / h1;
            const int ih1 = y % h1;
            const size_t y_off = (size_t)ih2 * s_h2 + (size_t)ih1;

            for (int x = 0; x < out_w_half; x++) {
                const double fx = (double)x * inv_w_ps;
                double sw, inorm;
                if (y == 0 && x == 0) {
                    sw = 1.0;
                    inorm = 1.0 / sqrt(nf > 1e-12 ? nf : 1e-12);
                } else {
                    const double freq = sqrt(fx * fx + fy2);
                    const double ne = (0.245 * pow(freq, -1.665) + 2.81) * vscale;
                    const double a = -dose_per_frame / (2.0 * ne);
                    sw = exp(a);
                    const double r = sw * sw;
                    const double omr = 1.0 - r;
                    double sum_w2;
                    if (omr > 1e-7) {
                        sum_w2 = r * (1.0 - pow(r, nf)) / omr;
                    } else {
                        sum_w2 = nf;
                    }
                    inorm = 1.0 / sqrt(sum_w2 > 1e-12 ? sum_w2 : 1e-12);
                }
                const int iw2 = x / w1;
                const int iw1 = x % w1;
                const size_t idx = (size_t)iw2 * s_w2 + (size_t)iw1 * s_w1 + y_off;
                step_out[idx] = (float)sw;
                inv_norm_out[idx] = (float)inorm;
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static) num_threads(mc_nthreads(16))
    for (int y = 0; y < out_h; y++) {
        const int fy_i = (y < half_h) ? y : (y - out_h);
        const double fy = (double)fy_i * inv_h_ps;
        const double fy2 = fy * fy;
        float *srow = step_out + (size_t)y * (size_t)w_work;
        float *irow = inv_norm_out + (size_t)y * (size_t)w_work;

        for (int x = 0; x < out_w_half; x++) {
            const double fx = (double)x * inv_w_ps;
            if (y == 0 && x == 0) {
                srow[0] = 1.0f;
                irow[0] = (float)(1.0 / sqrt(nf > 1e-12 ? nf : 1e-12));
            } else {
                const double freq = sqrt(fx * fx + fy2);
                const double ne = (0.245 * pow(freq, -1.665) + 2.81) * vscale;
                const double a = -dose_per_frame / (2.0 * ne);
                const double sw = exp(a);
                const double r = sw * sw;
                const double omr = 1.0 - r;
                double sum_w2 = (omr > 1e-7) ? (r * (1.0 - pow(r, nf)) / omr) : nf;
                srow[x] = (float)sw;
                irow[x] = (float)(1.0 / sqrt(sum_w2 > 1e-12 ? sum_w2 : 1e-12));
            }
        }
        for (int x = out_w_half; x < w_work; x++) {
            srow[x] = 0.0f;
            irow[x] = 0.0f;
        }
    }
}
"""

_LIB: ctypes.CDLL | None = None
_TRIED = False


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    try:
        h = hashlib.sha256(_C_SRC.encode()).hexdigest()[:16]
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "tt-cryo")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"motioncorr_fast_{h}.so")
        if not os.path.exists(so_path):
            fd, c_path = tempfile.mkstemp(suffix=".c", dir=cache_dir)
            tmp_so = f"{so_path}.{os.getpid()}.tmp"
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(_C_SRC)
                subprocess.run(
                    ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-lm", "-o", tmp_so],
                    check=True,
                    capture_output=True,
                )
                os.replace(tmp_so, so_path)
            finally:
                for p in (c_path, tmp_so):
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
        lib = ctypes.CDLL(so_path)
        f32p = ctypes.POINTER(ctypes.c_float)
        f64p = ctypes.POINTER(ctypes.c_double)

        lib.warp_frame_poly_c.argtypes = [
            f32p, f32p, ctypes.c_int, ctypes.c_int, f64p, f64p, ctypes.c_double, ctypes.c_double
        ]
        lib.warp_frame_poly_c.restype = None
        lib.f32_to_bf16_c.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
        ]
        lib.f32_to_bf16_c.restype = None
        lib.warp_frame_poly_bf16_c.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.warp_frame_poly_bf16_c.restype = None

        lib.box_downsample_c.argtypes = [
            f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        lib.box_downsample_c.restype = None
        lib.box_ds2_bf16_and_ds4_f32_c.argtypes = [
            f32p,
            ctypes.POINTER(ctypes.c_uint16),
            f32p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.box_ds2_bf16_and_ds4_f32_c.restype = None
        i32p = ctypes.POINTER(ctypes.c_int)
        lib.crop_patches_bf16_c.argtypes = [
            f32p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
            i32p, i32p, i32p, i32p,
            ctypes.c_int, ctypes.c_int,
        ]
        lib.crop_patches_bf16_c.restype = None



        lib.dose_weight_2d_or_4d_c.argtypes = [
            f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.dose_weight_2d_or_4d_c.restype = None

        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def warp_frame_poly_fast(
    frame: np.ndarray,
    coeffs: np.ndarray,
    gx0: float,
    gy0: float,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Warp a single 2D float32 frame by global + 2D quadratic polynomial shift."""
    lib = _load_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(frame, dtype=np.float32)
    h, w = int(src.shape[0]), int(src.shape[1])
    if out is None or out.shape != (h, w) or out.dtype != np.float32 or not out.flags.c_contiguous:
        out = np.empty((h, w), dtype=np.float32)
    c0 = np.ascontiguousarray(coeffs[0], dtype=np.float64)
    c1 = np.ascontiguousarray(coeffs[1], dtype=np.float64)
    lib.warp_frame_poly_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h,
        w,
        c0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(gx0),
        float(gy0),
    )
    return out


def box_downsample_fast(frames: np.ndarray, factor: int) -> np.ndarray | None:
    """Fast OpenMP box downsample of (T, H, W) float32 frames."""
    lib = _load_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(frames, dtype=np.float32)
    n_frames, h, w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    oh, ow = h // factor, w // factor
    out = np.empty((n_frames, oh, ow), dtype=np.float32)
    lib.box_downsample_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_frames,
        h,
        w,
        int(factor),
    )
    return out


def dose_weight_step_invnorm_fast(
    out_h: int,
    out_w: int,
    n_frames: int,
    dose_per_frame: float,
    pixel_size_eff: float,
    voltage_kv: float,
    w_work: int,
    *,
    use_4d: bool,
    h1: int = 0,
    h2: int = 0,
    w1: int = 0,
    w2_keep: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute (step_w, inv_norm) directly in 2D or 4D FFT layout via geometric series."""
    lib = _load_lib()
    if lib is None:
        return None
    if use_4d:
        shape = (w2_keep, w1, h2, h1)
    else:
        shape = (out_h, w_work)
    step_out = np.empty(shape, dtype=np.float32)
    inv_norm_out = np.empty(shape, dtype=np.float32)
    lib.dose_weight_2d_or_4d_c(
        step_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        inv_norm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(out_h),
        int(out_w),
        int(n_frames),
        float(dose_per_frame),
        float(pixel_size_eff),
        float(voltage_kv),
        int(w_work),
        1 if use_4d else 0,
        int(h1),
        int(h2),
        int(w1),
        int(w2_keep),
    )
    return step_out, inv_norm_out


def f32_to_bf16_fast(src: np.ndarray, out: np.ndarray | None = None) -> np.ndarray | None:
    """Fast OpenMP float32 -> bfloat16 (as uint16) conversion."""
    lib = _load_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(src, dtype=np.float32)
    if out is None or out.shape != arr.shape or out.dtype != np.uint16 or not out.flags.c_contiguous:
        out = np.empty(arr.shape, dtype=np.uint16)
    lib.f32_to_bf16_c(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        int(arr.size),
    )
    return out


def warp_frame_poly_bf16_fast(
    src: np.ndarray,
    coeffs: np.ndarray,
    gx0: float,
    gy0: float,
    out: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fast OpenMP polynomial frame warp writing bfloat16 (as uint16) directly."""
    lib = _load_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(src, dtype=np.float32)
    h, w = int(src.shape[0]), int(src.shape[1])
    if out is None or out.shape != (h, w) or out.dtype != np.uint16 or not out.flags.c_contiguous:
        out = np.empty((h, w), dtype=np.uint16)
    c0 = np.ascontiguousarray(coeffs[0], dtype=np.float64)
    c1 = np.ascontiguousarray(coeffs[1], dtype=np.float64)
    lib.warp_frame_poly_bf16_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        h,
        w,
        c0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        c1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(gx0),
        float(gy0),
    )
    return out


def box_ds2_bf16_and_ds4_f32_fast(
    frame: np.ndarray,
    out_ds2_u16: np.ndarray,
    out_ds4_f32: np.ndarray,
) -> bool:
    """Single-pass OpenMP 2x2 bf16 + 4x4 f32 box downsample of one (H, W) float32 frame."""
    lib = _load_lib()
    if lib is None:
        return False
    src = np.ascontiguousarray(frame, dtype=np.float32)
    h, w = int(src.shape[0]), int(src.shape[1])
    lib.box_ds2_bf16_and_ds4_f32_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_ds2_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out_ds4_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h,
        w,
    )
    return True


def crop_patches_bf16_fast(
    ds4: np.ndarray,
    p_y0: np.ndarray,
    p_x0: np.ndarray,
    dy_int: np.ndarray,
    dx_int: np.ndarray,
    pxh: int,
    pxw: int,
    out_u16: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fused OpenMP crop + float32->bf16 conversion of (P, T, pxh, pxw) patches from (T, h4, w4) ds4."""
    lib = _load_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(ds4, dtype=np.float32)
    n_frames, h4, w4 = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    py0 = np.ascontiguousarray(p_y0, dtype=np.int32)
    px0 = np.ascontiguousarray(p_x0, dtype=np.int32)
    dyi = np.ascontiguousarray(dy_int, dtype=np.int32)
    dxi = np.ascontiguousarray(dx_int, dtype=np.int32)
    n_patches = int(py0.size)
    if out_u16 is None or out_u16.shape != (n_patches, n_frames, pxh, pxw) or out_u16.dtype != np.uint16:
        out_u16 = np.empty((n_patches, n_frames, pxh, pxw), dtype=np.uint16)
    i32p = ctypes.POINTER(ctypes.c_int)
    lib.crop_patches_bf16_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        n_frames, h4, w4, n_patches,
        py0.ctypes.data_as(i32p), px0.ctypes.data_as(i32p),
        dyi.ctypes.data_as(i32p), dxi.ctypes.data_as(i32p),
        int(pxh), int(pxw),
    )
    return out_u16
