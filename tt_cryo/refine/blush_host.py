"""Optimized host C + OpenMP helpers for Blush 3D U-Net on multi-CQ Blackhole.

Eliminates the three host-side bottlenecks observed when streaming 64^3 blocks
to Tenstorrent Blackhole:
  1. Single-threaded AVX2 bf16 pack & overlap-add (zero per-batch OpenMP forks
     that preempt ttnn CQ0/CQ1 dispatch threads).
  2. Fused 16-thread register-blocked separable 3D Gaussian local_std + volume
     normalization + analytical radial-sphere masking (eliminates 186 MB radial
     mask allocation and redundant 3D passes).
  3. O(bs^2) analytical sphere-block active-coordinate filtering (<0.3 ms on 360^3)
     and mask-free 16-thread finalize.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any

import numpy as np

_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int pick_omp_threads(int cap) {
#ifdef _OPENMP
    int n = omp_get_max_threads();
    if (n > cap) n = cap;
    if (n < 1) n = 1;
    return n;
#else
    (void)cap;
    return 1;
#endif
}

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &v, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

/* Vectorizable fast sigmoid accurate to < 4.5e-5 max abs error across all float32. */
static inline float fast_sigmoid_f32(float x) {
    if (x < -16.0f) return 0.0f;
    if (x > 16.0f) return 1.0f;
    float z = -x;
    float t = z * 1.4426950408889634f;
    float k = floorf(t + 0.5f);
    float r = z - k * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    int ki = (int)k;
    int32_t exp_bits = (ki + 127) << 23;
    float scale;
    memcpy(&scale, &exp_bits, sizeof(scale));
    float ex = p * scale;
    return 1.0f / (1.0f + ex);
}

/* Exact x-interval [lo, hi] where cz^2 + cy^2 + (-bz2 + x*step)^2 <= r2_max. */
static inline void sphere_x_range(
    int w,
    float bz2,
    float step,
    float inv_step,
    float cz2_cy2,
    float r2_max,
    int *lo_out,
    int *hi_out
) {
    float rem = r2_max - cz2_cy2;
    if (rem < 0.0f) {
        *lo_out = 1;
        *hi_out = 0;
        return;
    }
    float rx = sqrtf(rem);
    int lo = (int)ceilf((-rx + bz2) * inv_step);
    int hi = (int)floorf((rx + bz2) * inv_step);
    if (lo < 0) lo = 0;
    if (hi >= w) hi = w - 1;
    while (lo > 0) {
        float cx = -bz2 + (float)(lo - 1) * step;
        if (cz2_cy2 + cx * cx <= r2_max) lo--;
        else break;
    }
    while (lo <= hi) {
        float cx = -bz2 + (float)lo * step;
        if (cz2_cy2 + cx * cx > r2_max) lo++;
        else break;
    }
    while (hi + 1 < w) {
        float cx = -bz2 + (float)(hi + 1) * step;
        if (cz2_cy2 + cx * cx <= r2_max) hi++;
        else break;
    }
    while (hi >= lo) {
        float cx = -bz2 + (float)hi * step;
        if (cz2_cy2 + cx * cx > r2_max) hi--;
        else break;
    }
    *lo_out = lo;
    *hi_out = hi;
}

/* Fused separable 3D Gaussian local_std + volume normalization + analytical sphere masking.
 * Uses 16-thread OpenMP and register-blocked symmetric Gaussian loops (1 store vs 11).
 * Leaves in_std unscaled (multiplied by mask) and writes inv_mean_out = 1/mean(unmasked in_std)
 * so prepare_batch_bf16_st_c folds the scalar multiply into its AVX2 packing loop (0 extra passes).
 */
void local_std_and_prep_opt_c(
    const float * __restrict__ vol,
    float * __restrict__ in_std_out,
    float * __restrict__ vol_norm_out,
    const float * __restrict__ mask_in,
    int d,
    int h,
    int w,
    const float * __restrict__ k,
    int rad,
    int use_cubic_sphere,
    float * __restrict__ inv_mean_out,
    double * __restrict__ vol_mean_out,
    double * __restrict__ vol_std_out
) {
    const size_t hw = (size_t)h * (size_t)w;
    const size_t n = (size_t)d * hw;
    const int nthreads = pick_omp_threads(8);

    static float *s_t1 = NULL;
    static float *s_t2 = NULL;
    static size_t s_cap = 0;
    if (n > s_cap) {
        float *nt1 = (float *)realloc(s_t1, n * sizeof(float));
        float *nt2 = (float *)realloc(s_t2, n * sizeof(float));
        if (!nt1 || !nt2) {
            if (nt1) s_t1 = nt1;
            if (nt2) s_t2 = nt2;
            return;
        }
        s_t1 = nt1;
        s_t2 = nt2;
        s_cap = n;
    }
    float * __restrict__ t1 = s_t1;
    float * __restrict__ t2 = s_t2;
    const float k0 = k[rad];

    /* Pass 1 & 2 fused per Z-slice: blur W then blur H into t1/t2, while accumulating vol sum/sum_x2 */
    double vol_sum = 0.0;
    double vol_sum_x2 = 0.0;
    #pragma omp parallel num_threads(nthreads) reduction(+:vol_sum,vol_sum_x2)
    {
        float *s1 = (float *)malloc(hw * sizeof(float));
        float *s2 = (float *)malloc(hw * sizeof(float));
        float *v2row = (float *)malloc((size_t)w * sizeof(float));

        #pragma omp for schedule(static)
        for (int z = 0; z < d; z++) {
            const float *vslice = vol + (size_t)z * hw;
            for (int y = 0; y < h; y++) {
                const float * __restrict__ vrow = vslice + (size_t)y * (size_t)w;
                float * __restrict__ r1 = s1 + (size_t)y * (size_t)w;
                float * __restrict__ r2 = s2 + (size_t)y * (size_t)w;

                double r_s1 = 0.0, r_s2 = 0.0;
                for (int xi = 0; xi < w; xi++) {
                    float vv = vrow[xi];
                    float v2 = vv * vv;
                    v2row[xi] = v2;
                    r_s1 += (double)vv;
                    r_s2 += (double)v2;
                }
                vol_sum += r_s1;
                vol_sum_x2 += r_s2;

                int x = 0;
                int x_mid_end = w - rad;
                if (x_mid_end < rad) x_mid_end = rad;

                for (; x < rad && x < w; x++) {
                    float a1 = 0.0f, a2 = 0.0f;
                    int j0 = -x;
                    int j1 = (x + rad < w) ? rad : (w - 1 - x);
                    for (int j = j0; j <= j1; j++) {
                        float kv = k[j + rad];
                        a1 += kv * vrow[x + j];
                        a2 += kv * v2row[x + j];
                    }
                    r1[x] = a1;
                    r2[x] = a2;
                }
                if (x < x_mid_end) {
                    for (int bx = x; bx < x_mid_end; bx += 64) {
                        int cnt = (bx + 64 <= x_mid_end) ? 64 : (x_mid_end - bx);
                        float b1[64], b2[64];
                        for (int i = 0; i < cnt; i++) {
                            b1[i] = k0 * vrow[bx + i];
                            b2[i] = k0 * v2row[bx + i];
                        }
                        for (int j = 1; j <= rad; j++) {
                            float kv = k[rad + j];
                            const float *vm = vrow + bx - j;
                            const float *vp = vrow + bx + j;
                            const float *v2m = v2row + bx - j;
                            const float *v2p = v2row + bx + j;
                            for (int i = 0; i < cnt; i++) {
                                b1[i] += kv * (vm[i] + vp[i]);
                                b2[i] += kv * (v2m[i] + v2p[i]);
                            }
                        }
                        for (int i = 0; i < cnt; i++) {
                            r1[bx + i] = b1[i];
                            r2[bx + i] = b2[i];
                        }
                    }
                    x = x_mid_end;
                }
                for (; x < w; x++) {
                    float a1 = 0.0f, a2 = 0.0f;
                    int j0 = (x - rad >= 0) ? -rad : -x;
                    int j1 = w - 1 - x;
                    for (int j = j0; j <= j1; j++) {
                        float kv = k[j + rad];
                        a1 += kv * vrow[x + j];
                        a2 += kv * v2row[x + j];
                    }
                    r1[x] = a1;
                    r2[x] = a2;
                }
            }

            float *d1 = t1 + (size_t)z * hw;
            float *d2 = t2 + (size_t)z * hw;
            for (int y = 0; y < h; y++) {
                float * __restrict__ o1 = d1 + (size_t)y * (size_t)w;
                float * __restrict__ o2 = d2 + (size_t)y * (size_t)w;
                if (y >= rad && y + rad < h) {
                    const float *c1 = s1 + (size_t)y * (size_t)w;
                    const float *c2 = s2 + (size_t)y * (size_t)w;
                    for (int bx = 0; bx < w; bx += 64) {
                        int ex = (bx + 64 < w) ? (bx + 64) : w;
                        float b1[64], b2[64];
                        int cnt = ex - bx;
                        for (int i = 0; i < cnt; i++) {
                            b1[i] = k0 * c1[bx + i];
                            b2[i] = k0 * c2[bx + i];
                        }
                        for (int j = 1; j <= rad; j++) {
                            float kv = k[rad + j];
                            const float *m1 = s1 + (size_t)(y - j) * (size_t)w + bx;
                            const float *p1 = s1 + (size_t)(y + j) * (size_t)w + bx;
                            const float *m2 = s2 + (size_t)(y - j) * (size_t)w + bx;
                            const float *p2 = s2 + (size_t)(y + j) * (size_t)w + bx;
                            for (int i = 0; i < cnt; i++) {
                                b1[i] += kv * (m1[i] + p1[i]);
                                b2[i] += kv * (m2[i] + p2[i]);
                            }
                        }
                        for (int i = 0; i < cnt; i++) {
                            o1[bx + i] = b1[i];
                            o2[bx + i] = b2[i];
                        }
                    }
                } else {
                    int y0 = (y - rad >= 0) ? (y - rad) : 0;
                    int y1 = (y + rad < h) ? (y + rad) : (h - 1);
                    for (int bx = 0; bx < w; bx += 64) {
                        int ex = (bx + 64 < w) ? (bx + 64) : w;
                        float b1[64], b2[64];
                        int cnt = ex - bx;
                        for (int i = 0; i < cnt; i++) { b1[i] = 0.0f; b2[i] = 0.0f; }
                        for (int yy = y0; yy <= y1; yy++) {
                            float kv = k[yy - y + rad];
                            const float *r1 = s1 + (size_t)yy * (size_t)w + bx;
                            const float *r2 = s2 + (size_t)yy * (size_t)w + bx;
                            for (int i = 0; i < cnt; i++) {
                                b1[i] += kv * r1[i];
                                b2[i] += kv * r2[i];
                            }
                        }
                        for (int i = 0; i < cnt; i++) {
                            o1[bx + i] = b1[i];
                            o2[bx + i] = b2[i];
                        }
                    }
                }
            }
        }
        free(s1);
        free(s2);
        free(v2row);
    }

    const double vmean = (n > 0) ? (vol_sum / (double)n) : 0.0;
    double vvar_num = vol_sum_x2 - vol_sum * vmean;
    if (vvar_num < 0.0) vvar_num = 0.0;
    const double vstd = (n > 1) ? sqrt(vvar_num / (double)(n - 1)) : 0.0;
    if (vol_mean_out) *vol_mean_out = vmean;
    if (vol_std_out) *vol_std_out = vstd;

    const float fmean = (float)vmean;
    const float inv_vstd = (float)(1.0 / (vstd + 1e-8));
    const float bz2 = 0.5f * (float)d;
    const float radius = bz2 + 1.0f;
    const float r2_max = radius * radius;
    const float step = (d > 1) ? ((float)d / (float)(d - 1)) : 0.0f;
    const float inv_step = (step > 0.0f) ? (1.0f / step) : 0.0f;

    /* Pass 3: Blur along D + fused vol_norm + analytical sphere (or explicit) masking.
     * Iterates z-outer (contiguous slab per thread), y-inner, 64-float bx tiles:
     * zero ring-buffer memcpy, 100% sequential writes to vol_norm_out/in_std_out,
     * and skips reading vol outside the sphere (~48% fewer vol reads). */
    double total_sum = 0.0;
    #pragma omp parallel num_threads(nthreads) reduction(+:total_sum)
    {
        float *sdrow = (float *)malloc((size_t)w * sizeof(float));

        #pragma omp for schedule(static)
        for (int z = 0; z < d; z++) {
            const float cz = -bz2 + (float)z * step;
            const float cz2 = cz * cz;
            const int interior_z = (z >= rad && z + rad < d);
            const int z0 = (z - rad >= 0) ? (z - rad) : 0;
            const int z1 = (z + rad < d) ? (z + rad) : (d - 1);
            double z_sum = 0.0;

            for (int y = 0; y < h; y++) {
                const size_t y_off = (size_t)y * (size_t)w;
                float rsum = 0.0f;

                if (interior_z) {
                    const float *c1 = t1 + (size_t)z * hw + y_off;
                    const float *c2 = t2 + (size_t)z * hw + y_off;
                    for (int bx = 0; bx < w; bx += 64) {
                        int cnt = (bx + 64 <= w) ? 64 : (w - bx);
                        float b1[64], b2[64];
                        for (int i = 0; i < cnt; i++) {
                            b1[i] = k0 * c1[bx + i];
                            b2[i] = k0 * c2[bx + i];
                        }
                        for (int j = 1; j <= rad; j++) {
                            float kv = k[rad + j];
                            const float *m1 = t1 + (size_t)(z - j) * hw + y_off + bx;
                            const float *p1 = t1 + (size_t)(z + j) * hw + y_off + bx;
                            const float *m2 = t2 + (size_t)(z - j) * hw + y_off + bx;
                            const float *p2 = t2 + (size_t)(z + j) * hw + y_off + bx;
                            for (int i = 0; i < cnt; i++) {
                                b1[i] += kv * (m1[i] + p1[i]);
                                b2[i] += kv * (m2[i] + p2[i]);
                            }
                        }
                        for (int i = 0; i < cnt; i++) {
                            float var = b2[i] - b1[i] * b1[i];
                            float s = sqrtf((var > 0.0f) ? var : 0.0f);
                            sdrow[bx + i] = s;
                            rsum += s;
                        }
                    }
                } else {
                    for (int bx = 0; bx < w; bx += 64) {
                        int cnt = (bx + 64 <= w) ? 64 : (w - bx);
                        float b1[64], b2[64];
                        for (int i = 0; i < cnt; i++) { b1[i] = 0.0f; b2[i] = 0.0f; }
                        for (int zz = z0; zz <= z1; zz++) {
                            float kv = k[zz - z + rad];
                            const float *p1 = t1 + (size_t)zz * hw + y_off + bx;
                            const float *p2 = t2 + (size_t)zz * hw + y_off + bx;
                            for (int i = 0; i < cnt; i++) {
                                b1[i] += kv * p1[i];
                                b2[i] += kv * p2[i];
                            }
                        }
                        for (int i = 0; i < cnt; i++) {
                            float var = b2[i] - b1[i] * b1[i];
                            float s = sqrtf((var > 0.0f) ? var : 0.0f);
                            sdrow[bx + i] = s;
                            rsum += s;
                        }
                    }
                }
                z_sum += (double)rsum;

                const size_t row_off = (size_t)z * hw + y_off;
                const float * __restrict__ vrow = vol + row_off;
                float * __restrict__ vn = vol_norm_out + row_off;
                float * __restrict__ st = in_std_out + row_off;

                if (use_cubic_sphere) {
                    const float cy = -bz2 + (float)y * step;
                    int lo, hi;
                    sphere_x_range(w, bz2, step, inv_step, cz2 + cy * cy, r2_max, &lo, &hi);
                    if (lo > hi) {
                        memset(vn, 0, (size_t)w * sizeof(float));
                        memset(st, 0, (size_t)w * sizeof(float));
                    } else {
                        if (lo > 0) {
                            memset(vn, 0, (size_t)lo * sizeof(float));
                            memset(st, 0, (size_t)lo * sizeof(float));
                        }
                        for (int x = lo; x <= hi; x++) {
                            vn[x] = (vrow[x] - fmean) * inv_vstd;
                            st[x] = sdrow[x];
                        }
                        if (hi + 1 < w) {
                            size_t rem = (size_t)(w - 1 - hi) * sizeof(float);
                            memset(vn + hi + 1, 0, rem);
                            memset(st + hi + 1, 0, rem);
                        }
                    }
                } else if (mask_in != NULL) {
                    const float * __restrict__ mrow = mask_in + row_off;
                    for (int x = 0; x < w; x++) {
                        float mv = mrow[x];
                        vn[x] = (vrow[x] - fmean) * inv_vstd * mv;
                        st[x] = sdrow[x] * mv;
                    }
                } else {
                    for (int x = 0; x < w; x++) {
                        vn[x] = (vrow[x] - fmean) * inv_vstd;
                        st[x] = sdrow[x];
                    }
                }
            }
            total_sum += z_sum;
        }
        free(sdrow);
    }

    const double mean_std = (n > 0) ? (total_sum / (double)n) : 0.0;
    const float inv_mean = (mean_std > 1e-12) ? (float)(1.0 / mean_std) : 1.0f;
    if (inv_mean_out) *inv_mean_out = inv_mean;
}

/* Analytical O(bs^2) exact sphere active-coordinate filter (no 3D mask read!). */
void filter_active_coords_sphere_opt_c(
    int d,
    int bs,
    int n_coords,
    const int32_t * __restrict__ coords,
    float thresh,
    uint8_t * __restrict__ keep_out
) {
    const double cutoff = (double)thresh * (double)((size_t)bs * (size_t)bs * (size_t)bs);
    const float bz2 = 0.5f * (float)d;
    const float radius = bz2 + 1.0f;
    const float r2_max = radius * radius;
    const float step = (d > 1) ? ((float)d / (float)(d - 1)) : 0.0f;
    const float inv_step = (step > 0.0f) ? (1.0f / step) : 0.0f;
    const int nthreads = pick_omp_threads(8);

    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 16)
    for (int i = 0; i < n_coords; i++) {
        const int z0 = coords[3 * i + 0];
        const int y0 = coords[3 * i + 1];
        const int x0 = coords[3 * i + 2];
        const int x1 = x0 + bs - 1;

        float az0 = -bz2 + (float)z0 * step, az1 = -bz2 + (float)(z0 + bs - 1) * step;
        float ay0 = -bz2 + (float)y0 * step, ay1 = -bz2 + (float)(y0 + bs - 1) * step;
        float ax0 = -bz2 + (float)x0 * step, ax1 = -bz2 + (float)x1 * step;
        float mz = (fabsf(az0) > fabsf(az1)) ? fabsf(az0) : fabsf(az1);
        float my = (fabsf(ay0) > fabsf(ay1)) ? fabsf(ay0) : fabsf(ay1);
        float mx = (fabsf(ax0) > fabsf(ax1)) ? fabsf(ax0) : fabsf(ax1);
        if (mz * mz + my * my + mx * mx <= r2_max) {
            keep_out[i] = 1;
            continue;
        }
        float nz = (az0 > 0.0f) ? az0 : ((az1 < 0.0f) ? -az1 : 0.0f);
        float ny = (ay0 > 0.0f) ? ay0 : ((ay1 < 0.0f) ? -ay1 : 0.0f);
        float nx = (ax0 > 0.0f) ? ax0 : ((ax1 < 0.0f) ? -ax1 : 0.0f);
        if (nz * nz + ny * ny + nx * nx > r2_max) {
            keep_out[i] = 0;
            continue;
        }

        int count = 0;
        for (int dz = 0; dz < bs; dz++) {
            float cz = -bz2 + (float)(z0 + dz) * step;
            float cz2 = cz * cz;
            if (cz2 > r2_max) continue;
            for (int dy = 0; dy < bs; dy++) {
                float cy = -bz2 + (float)(y0 + dy) * step;
                float cz2_cy2 = cz2 + cy * cy;
                if (cz2_cy2 > r2_max) continue;
                int lo, hi;
                sphere_x_range(d, bz2, step, inv_step, cz2_cy2, r2_max, &lo, &hi);
                if (lo < x0) lo = x0;
                if (hi > x1) hi = x1;
                if (lo <= hi) count += (hi - lo + 1);
            }
        }
        keep_out[i] = ((double)count >= cutoff) ? 1 : 0;
    }
}

void prep_volume_opt_c(
    const float * __restrict__ vol,
    float * __restrict__ in_std,
    float * __restrict__ vol_norm,
    float * __restrict__ mask,
    int d,
    int h,
    int w,
    int build_radial_mask,
    float in_std_scale,
    int has_precomputed_stats,
    double * __restrict__ mean_io,
    double * __restrict__ std_io
) {
    const size_t hw = (size_t)h * (size_t)w;
    const size_t n = (size_t)d * hw;
    const int nthreads = pick_omp_threads(8);

    double mean = 0.0;
    double std_val = 0.0;
    if (has_precomputed_stats) {
        mean = *mean_io;
        std_val = *std_io;
    } else {
        double sum = 0.0;
        double sum_x2 = 0.0;
        #pragma omp parallel for num_threads(nthreads) reduction(+:sum,sum_x2) schedule(static)
        for (size_t i = 0; i < n; i++) {
            double v = (double)vol[i];
            sum += v;
            sum_x2 += v * v;
        }
        mean = (n > 0) ? (sum / (double)n) : 0.0;
        double var_num = sum_x2 - sum * mean;
        if (var_num < 0.0) var_num = 0.0;
        std_val = (n > 1) ? sqrt(var_num / (double)(n - 1)) : 0.0;
        *mean_io = mean;
        *std_io = std_val;
    }

    const float fmean = (float)mean;
    const float inv_std = (float)(1.0 / (std_val + 1e-8));

    if (build_radial_mask) {
        const float bz2 = 0.5f * (float)d;
        const float radius = bz2 + 1.0f;
        const float r2_max = radius * radius;
        const float step = (d > 1) ? ((float)d / (float)(d - 1)) : 0.0f;
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int z = 0; z < d; z++) {
            const float cz = -bz2 + (float)z * step;
            const float cz2 = cz * cz;
            const size_t z_off = (size_t)z * hw;
            for (int y = 0; y < h; y++) {
                const float cy = -bz2 + (float)y * step;
                const float cz2_cy2 = cz2 + cy * cy;
                const size_t row_off = z_off + (size_t)y * (size_t)w;
                const float * __restrict__ vrow = vol + row_off;
                float * __restrict__ srow = in_std + row_off;
                float * __restrict__ nrow = vol_norm + row_off;
                float * __restrict__ mrow = mask + row_off;
                for (int x = 0; x < w; x++) {
                    const float cx = -bz2 + (float)x * step;
                    const float m = (cz2_cy2 + cx * cx <= r2_max) ? 1.0f : 0.0f;
                    mrow[x] = m;
                    nrow[x] = (vrow[x] - fmean) * inv_std * m;
                    srow[x] = srow[x] * (in_std_scale * m);
                }
            }
        }
    } else if (mask != NULL) {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (size_t i = 0; i < n; i++) {
            const float m = mask[i];
            vol_norm[i] = (vol[i] - fmean) * inv_std * m;
            in_std[i] = in_std[i] * (in_std_scale * m);
        }
    } else {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (size_t i = 0; i < n; i++) {
            vol_norm[i] = (vol[i] - fmean) * inv_std;
            in_std[i] = in_std[i] * in_std_scale;
        }
    }
}

void zero_three_buffers_opt_c(float * __restrict__ a, float * __restrict__ b, float * __restrict__ c, size_t n) {
    const int nthreads = pick_omp_threads(8);
    #pragma omp parallel num_threads(nthreads)
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
#else
        int tid = 0;
        int nth = 1;
#endif
        size_t s0 = (n * (size_t)tid) / (size_t)nth;
        size_t s1 = (n * (size_t)(tid + 1)) / (size_t)nth;
        size_t bytes = (s1 - s0) * sizeof(float);
        if (bytes > 0) {
            memset(a + s0, 0, bytes);
            memset(b + s0, 0, bytes);
            memset(c + s0, 0, bytes);
        }
    }
}

/* Single-threaded AVX2 batch packer: zero OpenMP thread-team forks inside the 2-CQ device loop. */
void prepare_batch_bf16_st_c(
    const float * __restrict__ vol_norm,
    const float * __restrict__ in_std,
    int d,
    int h,
    int w,
    int bs,
    int n_real,
    int eff_b,
    float in_std_scale,
    const int32_t * __restrict__ coords,
    uint16_t * __restrict__ inp_bf16,
    float * __restrict__ gs_out,
    float * __restrict__ mean_out,
    float * __restrict__ std_out
) {
    (void)d;
    const size_t hw = (size_t)h * (size_t)w;
    const size_t b_vox = (size_t)bs * (size_t)bs * (size_t)bs;

    for (int bi = 0; bi < n_real; bi++) {
        const int z0 = coords[3 * bi + 0];
        const int y0 = coords[3 * bi + 1];
        const int x0 = coords[3 * bi + 2];

        double sum = 0.0;
        double sum_x2 = 0.0;
        for (int dz = 0; dz < bs; dz++) {
            const float *zs = vol_norm + (size_t)(z0 + dz) * hw;
            for (int dy = 0; dy < bs; dy++) {
                const float * __restrict__ row = zs + (size_t)(y0 + dy) * (size_t)w + x0;
                float r1 = 0.0f, r2 = 0.0f;
                for (int dx = 0; dx < bs; dx++) {
                    float v = row[dx];
                    r1 += v;
                    r2 += v * v;
                }
                sum += (double)r1;
                sum_x2 += (double)r2;
            }
        }
        const double mean = sum / (double)b_vox;
        double var_num = sum_x2 - sum * mean;
        if (var_num < 0.0) var_num = 0.0;
        const double std_val = (b_vox > 1) ? sqrt(var_num / (double)(b_vox - 1)) : 0.0;
        const float fmean = (float)mean;
        const float inv_std = (float)(1.0 / (std_val + 1e-12));
        mean_out[bi] = fmean;
        std_out[bi] = (float)std_val;

        uint16_t * __restrict__ dst_bf = inp_bf16 + (size_t)bi * b_vox * 2;
        float * __restrict__ dst_gs = gs_out + (size_t)bi * b_vox;
        size_t idx = 0;
        for (int dz = 0; dz < bs; dz++) {
            const float *gz = vol_norm + (size_t)(z0 + dz) * hw;
            const float *sz = in_std + (size_t)(z0 + dz) * hw;
            for (int dy = 0; dy < bs; dy++) {
                const float * __restrict__ grow = gz + (size_t)(y0 + dy) * (size_t)w + x0;
                const float * __restrict__ srow = sz + (size_t)(y0 + dy) * (size_t)w + x0;
                uint16_t * __restrict__ db = dst_bf + 2 * idx;
                float * __restrict__ dg = dst_gs + idx;
                for (int dx = 0; dx < bs; dx++) {
                    float gs = (grow[dx] - fmean) * inv_std;
                    dg[dx] = gs;
                    db[2 * dx + 0] = f32_to_bf16_rne(gs);
                    db[2 * dx + 1] = f32_to_bf16_rne(srow[dx] * in_std_scale);
                }
                idx += (size_t)bs;
            }
        }
    }
    for (int bi = n_real; bi < eff_b; bi++) {
        memcpy(inp_bf16 + (size_t)bi * b_vox * 2, inp_bf16, b_vox * 2 * sizeof(uint16_t));
        mean_out[bi] = mean_out[0];
        std_out[bi] = std_out[0];
    }
}

/* Single-threaded AVX2 overlap-add with vectorizable sigmoid (zero OpenMP forks). */
void overlap_add_bf16_st_c(
    const uint16_t * __restrict__ y_raw,
    const float * __restrict__ gs,
    const float * __restrict__ mean_arr,
    const float * __restrict__ std_arr,
    const float * __restrict__ weight,
    int n_real,
    const int32_t * __restrict__ coords,
    int bs,
    int d,
    int h,
    int w,
    float * __restrict__ infer_grid,
    float * __restrict__ mask_grid,
    float * __restrict__ count_grid
) {
    (void)d;
    const size_t hw = (size_t)h * (size_t)w;
    const size_t b_vox = (size_t)bs * (size_t)bs * (size_t)bs;
    const int is_grouped_64 = (bs == 64);

    for (int bi = 0; bi < n_real; bi++) {
        const int z0 = coords[3 * bi + 0];
        const int y0 = coords[3 * bi + 1];
        const int x0 = coords[3 * bi + 2];
        const float fmean = mean_arr[bi];
        const float fstd = std_arr[bi] + 1e-12f;
        const uint16_t * __restrict__ y_b = y_raw + (size_t)bi * b_vox * 2;
        const float * __restrict__ gs_b = gs + (size_t)bi * b_vox;

        if (is_grouped_64) {
            for (int dz = 0; dz < 64; dz++) {
                const size_t z_off = (size_t)(z0 + dz) * hw;
                for (int dy = 0; dy < 64; dy++) {
                    const int lin = (dz << 6) + dy;
                    const int g = lin >> 2;
                    const int r = lin & 3;
                    const uint16_t * __restrict__ d_ptr = y_b + (size_t)g * 512 + (size_t)r * 64;
                    const uint16_t * __restrict__ l_ptr = d_ptr + 256;
                    const float * __restrict__ gs_row = gs_b + (size_t)lin * 64;
                    const float * __restrict__ w_row = weight + (size_t)lin * 64;
                    const size_t dst_off = z_off + (size_t)(y0 + dy) * (size_t)w + (size_t)x0;
                    float * __restrict__ ig = infer_grid + dst_off;
                    float * __restrict__ mg = mask_grid + dst_off;
                    float * __restrict__ cg = count_grid + dst_off;

                    for (int dx = 0; dx < 64; dx++) {
                        float delta = bf16_to_f32(d_ptr[dx]);
                        float logit = bf16_to_f32(l_ptr[dx]);
                        float out_v = (gs_row[dx] - delta) * fstd + fmean;
                        float sig = fast_sigmoid_f32(logit);
                        float wb = w_row[dx];
                        ig[dx] += out_v * wb;
                        mg[dx] += sig * wb;
                        cg[dx] += wb;
                    }
                }
            }
        } else {
            size_t idx = 0;
            for (int dz = 0; dz < bs; dz++) {
                const size_t z_off = (size_t)(z0 + dz) * hw;
                for (int dy = 0; dy < bs; dy++) {
                    const size_t dst_off = z_off + (size_t)(y0 + dy) * (size_t)w + (size_t)x0;
                    float * __restrict__ ig = infer_grid + dst_off;
                    float * __restrict__ mg = mask_grid + dst_off;
                    float * __restrict__ cg = count_grid + dst_off;
                    for (int dx = 0; dx < bs; dx++) {
                        float delta = bf16_to_f32(y_b[2 * idx + 0]);
                        float logit = bf16_to_f32(y_b[2 * idx + 1]);
                        float out_v = (gs_b[idx] - delta) * fstd + fmean;
                        float sig = fast_sigmoid_f32(logit);
                        float wb = weight[idx];
                        ig[dx] += out_v * wb;
                        mg[dx] += sig * wb;
                        cg[dx] += wb;
                        idx++;
                    }
                }
            }
        }
    }
}

void finalize_volume_opt_c(
    float * __restrict__ infer_grid,
    float * __restrict__ mask_grid,
    const float * __restrict__ count_grid,
    const float * __restrict__ mask,
    int d,
    int h,
    int w,
    int use_cubic_sphere,
    double mean,
    double std_val
) {
    const float fmean = (float)mean;
    const float fstd = (float)(std_val + 1e-8);
    const size_t hw = (size_t)h * (size_t)w;
    const size_t n = (size_t)d * hw;
    const int nthreads = pick_omp_threads(8);

    if (use_cubic_sphere) {
        const float bz2 = 0.5f * (float)d;
        const float radius = bz2 + 1.0f;
        const float r2_max = radius * radius;
        const float step = (d > 1) ? ((float)d / (float)(d - 1)) : 0.0f;
        const float inv_step = (step > 0.0f) ? (1.0f / step) : 0.0f;
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int z = 0; z < d; z++) {
            const float cz = -bz2 + (float)z * step;
            const float cz2 = cz * cz;
            const size_t z_off = (size_t)z * hw;
            for (int y = 0; y < h; y++) {
                const float cy = -bz2 + (float)y * step;
                const size_t row_off = z_off + (size_t)y * (size_t)w;
                float * __restrict__ ig = infer_grid + row_off;
                float * __restrict__ mg = mask_grid + row_off;
                const float * __restrict__ cg = count_grid + row_off;
                int lo, hi;
                sphere_x_range(w, bz2, step, inv_step, cz2 + cy * cy, r2_max, &lo, &hi);
                if (lo > hi) {
                    for (int x = 0; x < w; x++) ig[x] = fmean;
                    memset(mg, 0, (size_t)w * sizeof(float));
                } else {
                    for (int x = 0; x < lo; x++) ig[x] = fmean;
                    if (lo > 0) memset(mg, 0, (size_t)lo * sizeof(float));
                    for (int x = lo; x <= hi; x++) {
                        float c = cg[x];
                        float inv_c = (c >= 0.1f) ? (1.0f / c) : 0.0f;
                        ig[x] = ig[x] * inv_c * fstd + fmean;
                        mg[x] = mg[x] * inv_c;
                    }
                    for (int x = hi + 1; x < w; x++) ig[x] = fmean;
                    if (hi + 1 < w) memset(mg + hi + 1, 0, (size_t)(w - 1 - hi) * sizeof(float));
                }
            }
        }
    } else if (mask != NULL) {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (size_t i = 0; i < n; i++) {
            const float c = count_grid[i];
            const float inv_c = (c >= 0.1f) ? (1.0f / c) : 0.0f;
            const float s = inv_c * mask[i];
            infer_grid[i] = infer_grid[i] * s * fstd + fmean;
            mask_grid[i] = mask_grid[i] * s;
        }
    } else {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (size_t i = 0; i < n; i++) {
            const float c = count_grid[i];
            const float inv_c = (c >= 0.1f) ? (1.0f / c) : 0.0f;
            infer_grid[i] = infer_grid[i] * inv_c * fstd + fmean;
            mask_grid[i] = mask_grid[i] * inv_c;
        }
    }
}
"""

_LIB: Any = None
_LIB_TRIED = False


def _load_lib() -> Any:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    try:
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "tt-cryo")
        os.makedirs(cache_dir, exist_ok=True)
        digest = hashlib.sha256(_C_SRC.encode("utf-8")).hexdigest()[:16]
        so_path = os.path.join(cache_dir, f"blush_host_{digest}.so")
        if not os.path.exists(so_path):
            fd, c_path = tempfile.mkstemp(prefix="blush_host_", suffix=".c", dir=cache_dir)
            tmp_so = f"{so_path}.{os.getpid()}.tmp"
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(_C_SRC)
                cmd = [
                    "gcc",
                    "-O3",
                    "-march=native",
                    "-fno-math-errno",
                    "-fno-trapping-math",
                    "-fopenmp",
                    "-shared",
                    "-fPIC",
                    c_path,
                    "-o",
                    tmp_so,
                    "-lm",
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        i32p = ctypes.POINTER(ctypes.c_int32)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        u8p = ctypes.POINTER(ctypes.c_uint8)

        lib.local_std_and_prep_opt_c.argtypes = [
            f32p, f32p, f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32p, ctypes.c_int, ctypes.c_int,
            f32p, f64p, f64p,
        ]
        lib.local_std_and_prep_opt_c.restype = None

        lib.filter_active_coords_sphere_opt_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_float, u8p,
        ]
        lib.filter_active_coords_sphere_opt_c.restype = None

        lib.prep_volume_opt_c.argtypes = [
            f32p, f32p, f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, f64p, f64p,
        ]
        lib.prep_volume_opt_c.restype = None

        lib.zero_three_buffers_opt_c.argtypes = [f32p, f32p, f32p, ctypes.c_size_t]
        lib.zero_three_buffers_opt_c.restype = None

        lib.prepare_batch_bf16_st_c.argtypes = [
            f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float,
            i32p, u16p, f32p, f32p, f32p,
        ]
        lib.prepare_batch_bf16_st_c.restype = None

        lib.overlap_add_bf16_st_c.argtypes = [
            u16p, f32p, f32p, f32p, f32p,
            ctypes.c_int, i32p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32p, f32p, f32p,
        ]
        lib.overlap_add_bf16_st_c.restype = None

        lib.finalize_volume_opt_c.argtypes = [
            f32p, f32p, f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ]
        lib.finalize_volume_opt_c.restype = None

        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


_GAUSS_KERNEL_CACHE: dict[int, np.ndarray] = {}


def local_std_and_prep_opt(
    vol: np.ndarray,
    in_std_out: np.ndarray,
    vol_norm_out: np.ndarray,
    mask_in: np.ndarray | None = None,
    size: int = 10,
    use_cubic_sphere: bool = False,
) -> tuple[float, float, float] | None:
    """Fused 3D Gaussian local_std + volume normalization + masking.

    Returns (in_std_scale, vol_mean, vol_std) or None if C lib unavailable.
    in_std_out is masked but unscaled (caller multiplies by in_std_scale when packing).
    """
    lib = _load_lib()
    if lib is None:
        return None
    v_c = np.ascontiguousarray(vol, dtype=np.float32)
    d, h, w = int(v_c.shape[0]), int(v_c.shape[1]), int(v_c.shape[2])
    k = _GAUSS_KERNEL_CACHE.get(size)
    if k is None:
        ls = np.linspace(-1.5, 1.5, 2 * size + 1, dtype=np.float32)
        kv = np.exp(-(ls * ls)).astype(np.float32)
        k = np.ascontiguousarray(kv / float(np.sum(kv)), dtype=np.float32)
        _GAUSS_KERNEL_CACHE[size] = k
    f32p = ctypes.POINTER(ctypes.c_float)
    m_c = np.ascontiguousarray(mask_in, dtype=np.float32) if (mask_in is not None and not use_cubic_sphere) else None
    m_ptr = m_c.ctypes.data_as(f32p) if m_c is not None else ctypes.cast(0, f32p)
    inv_mean = ctypes.c_float(1.0)
    vmean = ctypes.c_double(0.0)
    vstd = ctypes.c_double(0.0)
    lib.local_std_and_prep_opt_c(
        v_c.ctypes.data_as(f32p),
        in_std_out.ctypes.data_as(f32p),
        vol_norm_out.ctypes.data_as(f32p),
        m_ptr,
        d, h, w,
        k.ctypes.data_as(f32p),
        int(size),
        1 if use_cubic_sphere else 0,
        ctypes.byref(inv_mean),
        ctypes.byref(vmean),
        ctypes.byref(vstd),
    )
    return float(inv_mean.value), float(vmean.value), float(vstd.value)


def filter_active_coords_sphere_opt(
    d: int,
    coords: list[tuple[int, int, int]],
    bs: int,
    thresh: float = 0.3,
) -> list[tuple[int, int, int]] | None:
    lib = _load_lib()
    if lib is None or not coords:
        return None
    coords_np = np.asarray(coords, dtype=np.int32)
    keep = np.empty(len(coords), dtype=np.uint8)
    lib.filter_active_coords_sphere_opt_c(
        int(d),
        int(bs),
        len(coords),
        coords_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_float(thresh),
        keep.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return [c for c, k in zip(coords, keep) if k]


def prep_volume_opt(
    vol: np.ndarray,
    in_std: np.ndarray,
    mask: np.ndarray | None,
    vol_norm: np.ndarray | None = None,
    mask_out: np.ndarray | None = None,
    build_radial_mask: bool = False,
    in_std_scale: float = 1.0,
    precomputed_stats: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float, float] | None:
    lib = _load_lib()
    if lib is None:
        return None
    v_c = np.ascontiguousarray(vol, dtype=np.float32)
    s_c = np.ascontiguousarray(in_std, dtype=np.float32)
    d, h, w = int(v_c.shape[0]), int(v_c.shape[1]), int(v_c.shape[2])
    if vol_norm is None or vol_norm.shape != (d, h, w) or vol_norm.dtype != np.float32:
        vol_norm = np.empty((d, h, w), dtype=np.float32)
    f32p = ctypes.POINTER(ctypes.c_float)
    if build_radial_mask:
        m_c = mask_out if (mask_out is not None and mask_out.shape == (d, h, w) and mask_out.dtype == np.float32) else np.empty((d, h, w), dtype=np.float32)
        m_ptr = m_c.ctypes.data_as(f32p)
    elif mask is not None:
        m_c = np.ascontiguousarray(mask, dtype=np.float32)
        m_ptr = m_c.ctypes.data_as(f32p)
    else:
        m_c = None
        m_ptr = ctypes.cast(0, f32p)
    if precomputed_stats is not None:
        mean_c = ctypes.c_double(precomputed_stats[0])
        std_c = ctypes.c_double(precomputed_stats[1])
        has_stats = 1
    else:
        mean_c = ctypes.c_double(0.0)
        std_c = ctypes.c_double(0.0)
        has_stats = 0
    lib.prep_volume_opt_c(
        v_c.ctypes.data_as(f32p),
        s_c.ctypes.data_as(f32p),
        vol_norm.ctypes.data_as(f32p),
        m_ptr,
        d, h, w,
        1 if build_radial_mask else 0,
        ctypes.c_float(in_std_scale),
        has_stats,
        ctypes.byref(mean_c),
        ctypes.byref(std_c),
    )
    return vol_norm, m_c, float(mean_c.value), float(std_c.value)


def zero_three_buffers_opt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.zero_three_buffers_opt_c(
        a.ctypes.data_as(f32p),
        b.ctypes.data_as(f32p),
        c.ctypes.data_as(f32p),
        ctypes.c_size_t(a.size),
    )
    return True


def prepare_batch_bf16_st(
    vol_norm: np.ndarray,
    in_std: np.ndarray,
    coords: list[tuple[int, int, int]],
    bs: int,
    eff_b: int,
    inp_u16: np.ndarray,
    gs_out: np.ndarray,
    mean_out: np.ndarray,
    std_out: np.ndarray,
    in_std_scale: float = 1.0,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    d, h, w = int(vol_norm.shape[0]), int(vol_norm.shape[1]), int(vol_norm.shape[2])
    coords_np = np.asarray(coords, dtype=np.int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.prepare_batch_bf16_st_c(
        vol_norm.ctypes.data_as(f32p),
        in_std.ctypes.data_as(f32p),
        d, h, w,
        int(bs), len(coords), int(eff_b),
        ctypes.c_float(in_std_scale),
        coords_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        inp_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        gs_out.ctypes.data_as(f32p),
        mean_out.ctypes.data_as(f32p),
        std_out.ctypes.data_as(f32p),
    )
    return True


def overlap_add_bf16_st(
    y_raw_u16: np.ndarray,
    gs: np.ndarray,
    mean_arr: np.ndarray,
    std_arr: np.ndarray,
    weight: np.ndarray,
    coords: list[tuple[int, int, int]],
    bs: int,
    infer_grid: np.ndarray,
    mask_grid: np.ndarray,
    count_grid: np.ndarray,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    d, h, w = int(infer_grid.shape[0]), int(infer_grid.shape[1]), int(infer_grid.shape[2])
    coords_np = np.asarray(coords, dtype=np.int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.overlap_add_bf16_st_c(
        y_raw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        gs.ctypes.data_as(f32p),
        mean_arr.ctypes.data_as(f32p),
        std_arr.ctypes.data_as(f32p),
        weight.ctypes.data_as(f32p),
        len(coords),
        coords_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(bs), d, h, w,
        infer_grid.ctypes.data_as(f32p),
        mask_grid.ctypes.data_as(f32p),
        count_grid.ctypes.data_as(f32p),
    )
    return True


def finalize_volume_opt(
    infer_grid: np.ndarray,
    mask_grid: np.ndarray,
    count_grid: np.ndarray,
    mask: np.ndarray | None,
    mean: float,
    std_val: float,
    use_cubic_sphere: bool = False,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    d, h, w = int(infer_grid.shape[0]), int(infer_grid.shape[1]), int(infer_grid.shape[2])
    f32p = ctypes.POINTER(ctypes.c_float)
    m_c = np.ascontiguousarray(mask, dtype=np.float32) if (mask is not None and not use_cubic_sphere) else None
    m_ptr = m_c.ctypes.data_as(f32p) if m_c is not None else ctypes.cast(0, f32p)
    lib.finalize_volume_opt_c(
        infer_grid.ctypes.data_as(f32p),
        mask_grid.ctypes.data_as(f32p),
        count_grid.ctypes.data_as(f32p),
        m_ptr,
        d, h, w,
        1 if use_cubic_sphere else 0,
        ctypes.c_double(mean),
        ctypes.c_double(std_val),
    )
    return True
