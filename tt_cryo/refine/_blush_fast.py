"""Compiled C + OpenMP helpers for Blush 3D U-Net host preprocessing and overlap-add.

Compiled once on demand into ~/.cache/tt-cryo/ with an atomic rename so concurrent
processes share one .so without racing. Falls back cleanly to None if no C compiler is available.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import tempfile

import numpy as np

_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

/* Exact separable 3D Gaussian local standard deviation matching get_local_std().
 * Zero-padded boundaries, identical to dense Toeplitz _gaussian_blur_matrix().
 * If inv_mean_out is non-NULL, skips the 4th normalization pass and writes 1/mean_std
 * so prep_volume_c can fuse the scaling into its single masking pass.
 */
void local_std_3d_c(
    const float * __restrict__ vol,
    float * __restrict__ out,
    int d,
    int h,
    int w,
    const float * __restrict__ k,
    int rad,
    float * __restrict__ inv_mean_out,
    double * __restrict__ vol_mean_out,
    double * __restrict__ vol_std_out
) {
    const size_t hw = (size_t)h * (size_t)w;
    const size_t n = (size_t)d * hw;

    /* Reuse static scratch buffers across calls to avoid Linux mmap/munmap page-fault overhead */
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
    float *t1 = s_t1;
    float *t2 = s_t2;

    /* Pass 1 & 2 fused per Z-slice: blur W into thread-local slice, then blur H into t1/t2 */
    double vol_sum = 0.0;
    double vol_sum_x2 = 0.0;
    #pragma omp parallel reduction(+:vol_sum,vol_sum_x2)
    {
        float *s1 = (float *)malloc(hw * sizeof(float));
        float *s2 = (float *)malloc(hw * sizeof(float));
        float *v2row = (float *)malloc((size_t)w * sizeof(float));

        #pragma omp for schedule(static)
        for (int z = 0; z < d; z++) {
            const float *vslice = vol + (size_t)z * hw;
            /* Blur along W */
            for (int y = 0; y < h; y++) {
                const float *vrow = vslice + (size_t)y * (size_t)w;
                float *r1 = s1 + (size_t)y * (size_t)w;
                float *r2 = s2 + (size_t)y * (size_t)w;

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

                /* Left boundary */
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
                /* Interior (symmetric kernel folding + SIMD across x) */
                if (x < x_mid_end) {
                    int x_start = x;
                    float k0 = k[rad];
                    for (int xi = x_start; xi < x_mid_end; xi++) {
                        r1[xi] = k0 * vrow[xi];
                        r2[xi] = k0 * v2row[xi];
                    }
                    for (int j = 1; j <= rad; j++) {
                        float kv = k[rad + j];
                        const float *vm = vrow - j;
                        const float *vp = vrow + j;
                        const float *v2m = v2row - j;
                        const float *v2p = v2row + j;
                        for (int xi = x_start; xi < x_mid_end; xi++) {
                            r1[xi] += kv * (vm[xi] + vp[xi]);
                            r2[xi] += kv * (v2m[xi] + v2p[xi]);
                        }
                    }
                    x = x_mid_end;
                }
                /* Right boundary */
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

            /* Blur along H */
            float *d1 = t1 + (size_t)z * hw;
            float *d2 = t2 + (size_t)z * hw;
            for (int y = 0; y < h; y++) {
                float *o1 = d1 + (size_t)y * (size_t)w;
                float *o2 = d2 + (size_t)y * (size_t)w;
                if (y >= rad && y + rad < h) {
                    float k0 = k[rad];
                    const float *c1 = s1 + (size_t)y * (size_t)w;
                    const float *c2 = s2 + (size_t)y * (size_t)w;
                    for (int x = 0; x < w; x++) {
                        o1[x] = k0 * c1[x];
                        o2[x] = k0 * c2[x];
                    }
                    for (int j = 1; j <= rad; j++) {
                        float kv = k[rad + j];
                        const float *m1 = s1 + (size_t)(y - j) * (size_t)w;
                        const float *p1 = s1 + (size_t)(y + j) * (size_t)w;
                        const float *m2 = s2 + (size_t)(y - j) * (size_t)w;
                        const float *p2 = s2 + (size_t)(y + j) * (size_t)w;
                        for (int x = 0; x < w; x++) {
                            o1[x] += kv * (m1[x] + p1[x]);
                            o2[x] += kv * (m2[x] + p2[x]);
                        }
                    }
                } else {
                    memset(o1, 0, (size_t)w * sizeof(float));
                    memset(o2, 0, (size_t)w * sizeof(float));
                    int y0 = (y - rad >= 0) ? (y - rad) : 0;
                    int y1 = (y + rad < h) ? (y + rad) : (h - 1);
                    for (int yy = y0; yy <= y1; yy++) {
                        float kv = k[yy - y + rad];
                        const float *r1 = s1 + (size_t)yy * (size_t)w;
                        const float *r2 = s2 + (size_t)yy * (size_t)w;
                        for (int x = 0; x < w; x++) {
                            o1[x] += kv * r1[x];
                            o2[x] += kv * r2[x];
                        }
                    }
                }
            }
        }
        free(s1);
        free(s2);
        free(v2row);
    }

    /* Pass 3: Blur along D with L1/L2-resident ring buffer per y-plane (1x DRAM read per element). */
    double total_sum = 0.0;
    const int klen = 2 * rad + 1;
    #pragma omp parallel reduction(+:total_sum)
    {
        float *ring1 = (float *)malloc((size_t)klen * (size_t)w * sizeof(float));
        float *ring2 = (float *)malloc((size_t)klen * (size_t)w * sizeof(float));
        float *row1 = (float *)malloc((size_t)w * sizeof(float));
        float *row2 = (float *)malloc((size_t)w * sizeof(float));

        #pragma omp for schedule(static)
        for (int y = 0; y < h; y++) {
            const size_t y_off = (size_t)y * (size_t)w;
            double y_sum = 0.0;
            /* Preload z = 0..min(rad, d-1) into ring buffer */
            int init_end = (rad < d) ? rad : (d - 1);
            for (int zz = 0; zz <= init_end; zz++) {
                int slot = zz % klen;
                memcpy(ring1 + (size_t)slot * (size_t)w, t1 + (size_t)zz * hw + y_off, (size_t)w * sizeof(float));
                memcpy(ring2 + (size_t)slot * (size_t)w, t2 + (size_t)zz * hw + y_off, (size_t)w * sizeof(float));
            }
            for (int z = 0; z < d; z++) {
                /* Load z + rad if in bounds (for z > 0, since z=0 already preloaded z=rad) */
                if (z > 0 && z + rad < d) {
                    int zz = z + rad;
                    int slot = zz % klen;
                    memcpy(ring1 + (size_t)slot * (size_t)w, t1 + (size_t)zz * hw + y_off, (size_t)w * sizeof(float));
                    memcpy(ring2 + (size_t)slot * (size_t)w, t2 + (size_t)zz * hw + y_off, (size_t)w * sizeof(float));
                }
                if (z >= rad && z + rad < d) {
                    float k0 = k[rad];
                    const float *c1 = ring1 + (size_t)(z % klen) * (size_t)w;
                    const float *c2 = ring2 + (size_t)(z % klen) * (size_t)w;
                    for (int x = 0; x < w; x++) {
                        row1[x] = k0 * c1[x];
                        row2[x] = k0 * c2[x];
                    }
                    for (int j = 1; j <= rad; j++) {
                        float kv = k[rad + j];
                        const float *m1 = ring1 + (size_t)((z - j) % klen) * (size_t)w;
                        const float *p1 = ring1 + (size_t)((z + j) % klen) * (size_t)w;
                        const float *m2 = ring2 + (size_t)((z - j) % klen) * (size_t)w;
                        const float *p2 = ring2 + (size_t)((z + j) % klen) * (size_t)w;
                        for (int x = 0; x < w; x++) {
                            row1[x] += kv * (m1[x] + p1[x]);
                            row2[x] += kv * (m2[x] + p2[x]);
                        }
                    }
                } else {
                    memset(row1, 0, (size_t)w * sizeof(float));
                    memset(row2, 0, (size_t)w * sizeof(float));
                    int z0 = (z - rad >= 0) ? (z - rad) : 0;
                    int z1 = (z + rad < d) ? (z + rad) : (d - 1);
                    for (int zz = z0; zz <= z1; zz++) {
                        float kv = k[zz - z + rad];
                        const float *p1 = ring1 + (size_t)(zz % klen) * (size_t)w;
                        const float *p2 = ring2 + (size_t)(zz % klen) * (size_t)w;
                        for (int x = 0; x < w; x++) {
                            row1[x] += kv * p1[x];
                            row2[x] += kv * p2[x];
                        }
                    }
                }
                float *orow = out + (size_t)z * hw + y_off;
                float rsum = 0.0f;
                for (int x = 0; x < w; x++) {
                    float v = row2[x] - row1[x] * row1[x];
                    float s = (v > 0.0f) ? sqrtf(v) : 0.0f;
                    orow[x] = s;
                    rsum += s;
                }
                y_sum += (double)rsum;
            }
            total_sum += y_sum;
        }
        free(ring1);
        free(ring2);
        free(row1);
        free(row2);
    }

    if (vol_mean_out != NULL && vol_std_out != NULL) {
        double vmean = vol_sum / (double)n;
        double vvar = vol_sum_x2 - vol_sum * vmean;
        if (vvar < 0.0) vvar = 0.0;
        *vol_mean_out = vmean;
        *vol_std_out = (n > 1) ? sqrt(vvar / (double)(n - 1)) : 0.0;
    }
    double mean_std = total_sum / (double)n;
    float inv_mean = (mean_std > 0.0) ? (float)(1.0 / mean_std) : 1.0f;
    if (inv_mean_out != NULL) {
        *inv_mean_out = inv_mean;
    } else if (mean_std > 0.0) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            out[i] *= inv_mean;
        }
    }
}

/* Fused radial mask + single-pass global mean/std + vol_norm + in_std scaling/masking. */
void prep_volume_c(
    const float * __restrict__ vol,
    float * __restrict__ in_std,
    float * __restrict__ mask,
    float * __restrict__ vol_norm,
    int d,
    int h,
    int w,
    int build_radial_mask,
    float in_std_scale,
    int have_stats,
    double *mean_out,
    double *std_out
) {
    const size_t hw = (size_t)h * (size_t)w;
    const size_t n = (size_t)d * hw;

    double mean, std_val;
    if (have_stats) {
        mean = *mean_out;
        std_val = *std_out;
    } else {
        double sum = 0.0;
        double sum_x2 = 0.0;
        #pragma omp parallel for reduction(+:sum,sum_x2) schedule(static)
        for (size_t i = 0; i < n; i++) {
            double v = (double)vol[i];
            sum += v;
            sum_x2 += v * v;
        }
        mean = sum / (double)n;
        double var_num = sum_x2 - sum * mean;
        if (var_num < 0.0) var_num = 0.0;
        /* Match torch.std() default Bessel correction (ddof=1) */
        std_val = (n > 1) ? sqrt(var_num / (double)(n - 1)) : 0.0;
        *mean_out = mean;
        *std_out = std_val;
    }

    const float fmean = (float)mean;
    const float inv_std = (float)(1.0 / (std_val + 1e-8));

    if (build_radial_mask) {
        const float bz2 = 0.5f * (float)d;
        const float radius = bz2 + 1.0f;
        const float r2_max = radius * radius;
        const float step = (d > 1) ? ((float)d / (float)(d - 1)) : 0.0f;

        #pragma omp parallel for schedule(static)
        for (int z = 0; z < d; z++) {
            float lz = -bz2 + (float)z * step;
            float lz2 = lz * lz;
            for (int y = 0; y < h; y++) {
                float ly = -bz2 + (float)y * step;
                float lzy2 = lz2 + ly * ly;
                size_t off = (size_t)z * hw + (size_t)y * (size_t)w;
                for (int x = 0; x < w; x++) {
                    float lx = -bz2 + (float)x * step;
                    float m = ((lzy2 + lx * lx) <= r2_max) ? 1.0f : 0.0f;
                    mask[off + x] = m;
                    vol_norm[off + x] = (vol[off + x] - fmean) * inv_std * m;
                    in_std[off + x] *= (m * in_std_scale);
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            float m = mask[i];
            vol_norm[i] = (vol[i] - fmean) * inv_std * m;
            in_std[i] *= (m * in_std_scale);
        }
    }
}

/* Pack a batch of B 64^3 blocks from vol_norm & in_std into interleaved bf16 (B, 64^3, 2),
 * and also save per-block standardized grid_standard (float32), mean, and std.
 */
void prepare_batch_bf16_c(
    const float * __restrict__ vol_norm,
    const float * __restrict__ in_std,
    int d,
    int h,
    int w,
    int bs,
    int batch_sz,
    const int32_t * __restrict__ coords,
    uint16_t * __restrict__ inp_bf16,
    float * __restrict__ gs_out,
    float * __restrict__ mean_out,
    float * __restrict__ std_out
) {
    const size_t hw = (size_t)h * (size_t)w;
    const size_t b_vox = (size_t)bs * (size_t)bs * (size_t)bs;

    #pragma omp parallel for schedule(static) if(batch_sz >= 2)
    for (int bi = 0; bi < batch_sz; bi++) {
        const int z0 = coords[3 * bi + 0];
        const int y0 = coords[3 * bi + 1];
        const int x0 = coords[3 * bi + 2];

        double sum = 0.0;
        for (int dz = 0; dz < bs; dz++) {
            const float *zs = vol_norm + (size_t)(z0 + dz) * hw;
            for (int dy = 0; dy < bs; dy++) {
                const float *row = zs + (size_t)(y0 + dy) * (size_t)w + x0;
                for (int dx = 0; dx < bs; dx++) {
                    sum += (double)row[dx];
                }
            }
        }
        const double mean = sum / (double)b_vox;

        double sum_sq = 0.0;
        for (int dz = 0; dz < bs; dz++) {
            const float *zs = vol_norm + (size_t)(z0 + dz) * hw;
            for (int dy = 0; dy < bs; dy++) {
                const float *row = zs + (size_t)(y0 + dy) * (size_t)w + x0;
                for (int dx = 0; dx < bs; dx++) {
                    double diff = (double)row[dx] - mean;
                    sum_sq += diff * diff;
                }
            }
        }
        const double std_val = (b_vox > 1) ? sqrt(sum_sq / (double)(b_vox - 1)) : 0.0;
        const float fmean = (float)mean;
        const float inv_std = (float)(1.0 / (std_val + 1e-12));
        mean_out[bi] = fmean;
        std_out[bi] = (float)std_val;

        uint16_t *dst_bf = inp_bf16 + (size_t)bi * b_vox * 2;
        float *dst_gs = gs_out + (size_t)bi * b_vox;
        size_t idx = 0;
        for (int dz = 0; dz < bs; dz++) {
            const float *gz = vol_norm + (size_t)(z0 + dz) * hw;
            const float *sz = in_std + (size_t)(z0 + dz) * hw;
            for (int dy = 0; dy < bs; dy++) {
                const float *grow = gz + (size_t)(y0 + dy) * (size_t)w + x0;
                const float *srow = sz + (size_t)(y0 + dy) * (size_t)w + x0;
                for (int dx = 0; dx < bs; dx++) {
                    float gs = (grow[dx] - fmean) * inv_std;
                    dst_gs[idx] = gs;
                    dst_bf[2 * idx + 0] = f32_to_bf16_rne(gs);
                    dst_bf[2 * idx + 1] = f32_to_bf16_rne(srow[dx]);
                    idx++;
                }
            }
        }
    }
}

/* Overlap-add raw bf16 device outputs into infer_grid, mask_grid, count_grid in-place. */
void overlap_add_bf16_c(
    const uint16_t * __restrict__ y_raw_bf16,
    const float * __restrict__ gs_in,
    const float * __restrict__ mean_in,
    const float * __restrict__ std_in,
    const float * __restrict__ weight_block,
    int d,
    int h,
    int w,
    int bs,
    int n_valid,
    const int32_t * __restrict__ coords,
    float * __restrict__ infer_grid,
    float * __restrict__ mask_grid,
    float * __restrict__ count_grid
) {
    const size_t hw = (size_t)h * (size_t)w;
    const size_t b_vox = (size_t)bs * (size_t)bs * (size_t)bs;

    for (int bi = 0; bi < n_valid; bi++) {
        const int z0 = coords[3 * bi + 0];
        const int y0 = coords[3 * bi + 1];
        const int x0 = coords[3 * bi + 2];
        const float fmean = mean_in[bi];
        const float fstd = std_in[bi] + 1e-12f;
        const uint16_t *yr = y_raw_bf16 + (size_t)bi * b_vox * 2;
        const float *gs = gs_in + (size_t)bi * b_vox;

        if (bs == 64) {
            #pragma omp parallel for schedule(static)
            for (int dz = 0; dz < 64; dz++) {
                const size_t zoff = (size_t)(z0 + dz) * hw;
                const size_t loc_z = (size_t)dz * 4096;
                for (int dy = 0; dy < 64; dy++) {
                    const size_t off = zoff + (size_t)(y0 + dy) * (size_t)w + (size_t)x0;
                    const size_t loc_zy = loc_z + (size_t)dy * 64;
                    const size_t chunk = loc_zy >> 8;
                    const size_t coff = loc_zy & 255;
                    const uint16_t *d_ptr = yr + chunk * 512 + coff;
                    const uint16_t *l_ptr = yr + chunk * 512 + 256 + coff;
                    const float *gs_row = gs + loc_zy;
                    const float *wb_row = weight_block + loc_zy;
                    float *ig = infer_grid + off;
                    float *mg = mask_grid + off;
                    float *cg = count_grid + off;
                    for (int dx = 0; dx < 64; dx++) {
                        const float delta = bf16_to_f32(d_ptr[dx]);
                        const float logit = bf16_to_f32(l_ptr[dx]);
                        const float wb = wb_row[dx];
                        const float out_v = (gs_row[dx] - delta) * fstd + fmean;
                        const float sig = 1.0f / (1.0f + expf(-logit));
                        ig[dx] += out_v * wb;
                        mg[dx] += sig * wb;
                        cg[dx] += wb;
                    }
                }
            }
        } else {
            size_t idx = 0;
            for (int dz = 0; dz < bs; dz++) {
                const size_t zoff = (size_t)(z0 + dz) * hw;
                for (int dy = 0; dy < bs; dy++) {
                    const size_t off = zoff + (size_t)(y0 + dy) * (size_t)w + (size_t)x0;
                    float *ig = infer_grid + off;
                    float *mg = mask_grid + off;
                    float *cg = count_grid + off;
                    for (int dx = 0; dx < bs; dx++) {
                        const float delta = bf16_to_f32(yr[2 * idx + 0]);
                        const float logit = bf16_to_f32(yr[2 * idx + 1]);
                        const float wb = weight_block[idx];
                        const float out_v = (gs[idx] - delta) * fstd + fmean;
                        const float sig = 1.0f / (1.0f + expf(-logit));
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

/* Single-pass final normalization of infer_grid and mask_grid. */
void finalize_volume_c(
    float * __restrict__ infer_grid,
    float * __restrict__ mask_grid,
    const float * __restrict__ count_grid,
    const float * __restrict__ mask,
    double mean,
    double std_val,
    size_t n
) {
    const float fmean = (float)mean;
    const float fstd = (float)(std_val + 1e-8);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        const float c = count_grid[i];
        const float inv_c = (c >= 0.1f) ? (1.0f / c) : 0.0f;
        const float m = mask[i];
        const float s = inv_c * m;
        infer_grid[i] = infer_grid[i] * s * fstd + fmean;
        mask_grid[i] = mask_grid[i] * s;
    }
}

/* Check mean(mask[z:z+bs, y:y+bs, x:x+bs]) >= thresh for all candidate block coords in parallel. */
void filter_active_coords_c(
    const float * __restrict__ mask,
    int d,
    int h,
    int w,
    int bs,
    int n_coords,
    const int32_t * __restrict__ coords,
    float thresh,
    int is_radial_sphere,
    uint8_t * __restrict__ keep_out
) {
    const size_t hw = (size_t)h * (size_t)w;
    const double cutoff = (double)thresh * (double)((size_t)bs * (size_t)bs * (size_t)bs);
    const float bz2 = 0.5f * (float)d;
    const float radius = bz2 + 1.0f;
    const float r2_max = radius * radius;
    const float step = (d > 1) ? ((float)d / (float)(d - 1)) : 0.0f;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n_coords; i++) {
        const int z0 = coords[3 * i + 0];
        const int y0 = coords[3 * i + 1];
        const int x0 = coords[3 * i + 2];
        if (is_radial_sphere) {
            float az0 = -bz2 + (float)z0 * step, az1 = -bz2 + (float)(z0 + bs - 1) * step;
            float ay0 = -bz2 + (float)y0 * step, ay1 = -bz2 + (float)(y0 + bs - 1) * step;
            float ax0 = -bz2 + (float)x0 * step, ax1 = -bz2 + (float)(x0 + bs - 1) * step;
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
        }
        double s = 0.0;
        for (int dz = 0; dz < bs; dz++) {
            const float *zs = mask + (size_t)(z0 + dz) * hw;
            float zsum = 0.0f;
            for (int dy = 0; dy < bs; dy++) {
                const float *row = zs + (size_t)(y0 + dy) * (size_t)w + x0;
                for (int dx = 0; dx < bs; dx++) {
                    zsum += row[dx];
                }
            }
            s += (double)zsum;
        }
        keep_out[i] = (s >= cutoff) ? 1 : 0;
    }
}

/* Parallel first-touch zero initialization of three float32 buffers. */
void zero_three_buffers_c(float * __restrict__ a, float * __restrict__ b, float * __restrict__ c, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) {
        a[i] = 0.0f;
        b[i] = 0.0f;
        c[i] = 0.0f;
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
        so_path = os.path.join(cache_dir, f"blush_fast_{h}.so")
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
        i32p = ctypes.POINTER(ctypes.c_int32)
        u16p = ctypes.POINTER(ctypes.c_uint16)

        lib.local_std_3d_c.argtypes = [f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p, ctypes.c_int, f32p, f64p, f64p]
        lib.local_std_3d_c.restype = None

        lib.prep_volume_c.argtypes = [
            f32p, f32p, f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, f64p, f64p,
        ]
        lib.prep_volume_c.restype = None

        lib.prepare_batch_bf16_c.argtypes = [
            f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, i32p, u16p, f32p, f32p, f32p,
        ]
        lib.prepare_batch_bf16_c.restype = None

        lib.overlap_add_bf16_c.argtypes = [
            u16p, f32p, f32p, f32p, f32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, i32p, f32p, f32p, f32p,
        ]
        lib.overlap_add_bf16_c.restype = None

        lib.finalize_volume_c.argtypes = [
            f32p, f32p, f32p, f32p, ctypes.c_double, ctypes.c_double, ctypes.c_size_t
        ]
        lib.finalize_volume_c.restype = None
        lib.filter_active_coords_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.filter_active_coords_c.restype = None
        lib.zero_three_buffers_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.zero_three_buffers_c.restype = None

        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def local_std_3d_fast(
    vol: np.ndarray,
    size: int = 10,
    out: np.ndarray | None = None,
    return_scale: bool = False,
    return_vol_stats: bool = False,
) -> Any:
    lib = _load_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(vol, dtype=np.float32)
    d, h, w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    ls = np.linspace(-1.5, 1.5, 2 * size + 1, dtype=np.float32)
    k = np.exp(-(ls * ls)).astype(np.float32)
    k = np.ascontiguousarray(k / float(np.sum(k)), dtype=np.float32)
    if out is None or out.shape != (d, h, w) or out.dtype != np.float32:
        out = np.empty((d, h, w), dtype=np.float32)
    inv_mean = ctypes.c_float(1.0)
    vmean = ctypes.c_double(0.0)
    vstd = ctypes.c_double(0.0)
    lib.local_std_3d_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d, h, w,
        k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(size),
        ctypes.byref(inv_mean) if return_scale else None,
        ctypes.byref(vmean) if return_vol_stats else None,
        ctypes.byref(vstd) if return_vol_stats else None,
    )
    if return_vol_stats:
        return out, float(inv_mean.value), float(vmean.value), float(vstd.value)
    if return_scale:
        return out, float(inv_mean.value)
    return out


def prep_volume_fast(
    vol: np.ndarray,
    in_std: np.ndarray,
    mask: np.ndarray | None,
    *,
    build_radial_mask: bool,
    in_std_scale: float = 1.0,
    precomputed_stats: tuple[float, float] | None = None,
    vol_norm_out: np.ndarray | None = None,
    mask_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    lib = _load_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(vol, dtype=np.float32)
    std_arr = np.ascontiguousarray(in_std, dtype=np.float32)
    d, h, w = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    if mask is None:
        if mask_out is not None and mask_out.shape == (d, h, w) and mask_out.dtype == np.float32:
            mask_arr = mask_out
        else:
            mask_arr = np.empty((d, h, w), dtype=np.float32)
    else:
        mask_arr = np.ascontiguousarray(mask, dtype=np.float32)
    if vol_norm_out is not None and vol_norm_out.shape == (d, h, w) and vol_norm_out.dtype == np.float32:
        vol_norm = vol_norm_out
    else:
        vol_norm = np.empty((d, h, w), dtype=np.float32)
    have_stats = 1 if precomputed_stats is not None else 0
    mean_v = ctypes.c_double(precomputed_stats[0] if precomputed_stats is not None else 0.0)
    std_v = ctypes.c_double(precomputed_stats[1] if precomputed_stats is not None else 0.0)
    lib.prep_volume_c(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        std_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vol_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d, h, w,
        1 if build_radial_mask else 0,
        float(in_std_scale),
        have_stats,
        ctypes.byref(mean_v),
        ctypes.byref(std_v),
    )
    return vol_norm, mask_arr, float(mean_v.value), float(std_v.value)


def prepare_batch_bf16_fast(
    vol_norm: np.ndarray,
    in_std: np.ndarray,
    coords: list[tuple[int, int, int]],
    bs: int,
    batch_sz: int,
    inp_u16: np.ndarray,
    gs_buf: np.ndarray,
    mean_buf: np.ndarray,
    std_buf: np.ndarray,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    d, h, w = int(vol_norm.shape[0]), int(vol_norm.shape[1]), int(vol_norm.shape[2])
    c_arr = np.empty((batch_sz, 3), dtype=np.int32)
    for i in range(batch_sz):
        z, y, x = coords[i] if i < len(coords) else coords[0]
        c_arr[i, 0] = z
        c_arr[i, 1] = y
        c_arr[i, 2] = x
    lib.prepare_batch_bf16_c(
        vol_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        in_std.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d, h, w, int(bs), int(batch_sz),
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        inp_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        gs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mean_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        std_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return True


def overlap_add_bf16_fast(
    y_raw_u16: np.ndarray,
    gs_buf: np.ndarray,
    mean_buf: np.ndarray,
    std_buf: np.ndarray,
    weight_block: np.ndarray,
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
    n_valid = len(coords)
    c_arr = np.asarray(coords, dtype=np.int32).reshape(n_valid, 3)
    lib.overlap_add_bf16_c(
        y_raw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        gs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mean_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        std_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        weight_block.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d, h, w, int(bs), int(n_valid),
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        infer_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        count_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return True


def finalize_volume_fast(
    infer_grid: np.ndarray,
    mask_grid: np.ndarray,
    count_grid: np.ndarray,
    mask: np.ndarray,
    mean: float,
    std_val: float,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    n = int(infer_grid.size)
    lib.finalize_volume_c(
        infer_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        count_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(mean),
        float(std_val),
        n,
    )
    return True


def filter_active_coords_fast(
    mask_np: np.ndarray,
    coords: list[tuple[int, int, int]],
    bs: int,
    thresh: float = 0.3,
    is_radial_sphere: bool = False,
) -> list[tuple[int, int, int]] | None:
    lib = _load_lib()
    if lib is None or not coords:
        return None
    m_c = np.ascontiguousarray(mask_np, dtype=np.float32)
    d, h, w = m_c.shape
    c_arr = np.asarray(coords, dtype=np.int32)
    keep = np.empty(len(coords), dtype=np.uint8)
    lib.filter_active_coords_c(
        m_c.ctypes.data,
        int(d),
        int(h),
        int(w),
        int(bs),
        int(len(coords)),
        c_arr.ctypes.data,
        float(thresh),
        1 if is_radial_sphere else 0,
        keep.ctypes.data,
    )
    return [coords[i] for i in range(len(coords)) if keep[i]]


def alloc_zero_three_fast(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _load_lib()
    if lib is None:
        return None
    a = np.empty(shape, dtype=np.float32)
    b = np.empty(shape, dtype=np.float32)
    c = np.empty(shape, dtype=np.float32)
    lib.zero_three_buffers_c(a.ctypes.data, b.ctypes.data, c.ctypes.data, int(a.size))
    return a, b, c


def zero_three_inplace_fast(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    lib.zero_three_buffers_c(a.ctypes.data, b.ctypes.data, c.ctypes.data, int(a.size))
    return True
