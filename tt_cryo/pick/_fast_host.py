"""Compiled C/OpenMP host prep & unpack helpers for tt_cryo.pick.

All kernels are bit-exact with the pure-NumPy RNE bfloat16 helpers and fall back
cleanly to None when a C compiler is unavailable.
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
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int pick_num_threads(int cap) {
#ifdef _OPENMP
    int nt = omp_get_max_threads();
    return (nt > cap) ? cap : (nt < 1 ? 1 : nt);
#else
    (void)cap;
    return 1;
#endif
}

static inline uint16_t f32_to_bf16_rne(float v) {
    union { float f; uint32_t u; } x;
    x.f = v;
    uint32_t lsb = (x.u >> 16) & 1u;
    return (uint16_t)((x.u + 0x7FFFu + lsb) >> 16);
}

static inline float bf16_to_f32(uint16_t u16) {
    union { uint32_t u; float f; } x;
    x.u = ((uint32_t)u16) << 16;
    return x.f;
}

static float _f16_lut[65536];
static int _f16_lut_ready = 0;

static float _decode_f16_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } x;
    x.u = bits;
    return x.f;
}

static void _ensure_f16_lut(void) {
    if (_f16_lut_ready) return;
    for (int i = 0; i < 65536; ++i) {
        _f16_lut[i] = _decode_f16_bits((uint16_t)i);
    }
    _f16_lut_ready = 1;
}

void std_mean_f16_c(const uint16_t *src, int64_t n, double *out_mean, double *out_std) {
    _ensure_f16_lut();
    int nt = pick_num_threads(16);
    double sum = 0.0;
    double sum_sq = 0.0;
    #pragma omp parallel for num_threads(nt) reduction(+:sum,sum_sq) schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        double v = (double)_f16_lut[src[i]];
        sum += v;
        sum_sq += v * v;
    }
    double mean = (n > 0) ? (sum / (double)n) : 0.0;
    double var = (n > 0) ? (sum_sq / (double)n - mean * mean) : 0.0;
    if (var < 0.0) var = 0.0;
    *out_mean = mean;
    *out_std = sqrt(var);
}

void denoise_prep_tile_s2d_bf16_from_f16_c(
    const uint16_t *src,
    int src_h,
    int src_w,
    const int64_t *iy_map,
    const int64_t *ix_map,
    int y0,
    int x0,
    int padding,
    int tile,
    float mean_f,
    float inv_std,
    int do_affine,
    uint16_t *out_u16
) {
    _ensure_f16_lut();
    int hh = tile / 2;
    int hw = tile / 2;
    int sx0 = x0 - padding;
    int fast_x = (ix_map == NULL) || (sx0 >= 0 && sx0 + tile <= src_w);
    int nt = pick_num_threads(16);

    #pragma omp parallel for num_threads(nt) schedule(static) if(hh >= 64)
    for (int ry = 0; ry < hh; ++ry) {
        int64_t sy0 = (iy_map != NULL) ? iy_map[y0 + 2 * ry] : (int64_t)(y0 + 2 * ry);
        int64_t sy1 = (iy_map != NULL) ? iy_map[y0 + 2 * ry + 1] : (int64_t)(y0 + 2 * ry + 1);
        const uint16_t *row0 = src + sy0 * (int64_t)src_w;
        const uint16_t *row1 = src + sy1 * (int64_t)src_w;
        uint16_t *dst = out_u16 + (int64_t)ry * hw * 4;

        if (fast_x) {
            int base_x = (ix_map != NULL) ? sx0 : x0;
            const uint16_t *r0 = row0 + base_x;
            const uint16_t *r1 = row1 + base_x;
            if (do_affine) {
                for (int rx = 0; rx < hw; ++rx) {
                    int c = 2 * rx;
                    dst[4 * rx + 0] = f32_to_bf16_rne((_f16_lut[r0[c + 0]] - mean_f) * inv_std);
                    dst[4 * rx + 1] = f32_to_bf16_rne((_f16_lut[r0[c + 1]] - mean_f) * inv_std);
                    dst[4 * rx + 2] = f32_to_bf16_rne((_f16_lut[r1[c + 0]] - mean_f) * inv_std);
                    dst[4 * rx + 3] = f32_to_bf16_rne((_f16_lut[r1[c + 1]] - mean_f) * inv_std);
                }
            } else {
                for (int rx = 0; rx < hw; ++rx) {
                    int c = 2 * rx;
                    dst[4 * rx + 0] = f32_to_bf16_rne(_f16_lut[r0[c + 0]]);
                    dst[4 * rx + 1] = f32_to_bf16_rne(_f16_lut[r0[c + 1]]);
                    dst[4 * rx + 2] = f32_to_bf16_rne(_f16_lut[r1[c + 0]]);
                    dst[4 * rx + 3] = f32_to_bf16_rne(_f16_lut[r1[c + 1]]);
                }
            }
        } else {
            if (do_affine) {
                for (int rx = 0; rx < hw; ++rx) {
                    int64_t c0 = ix_map[x0 + 2 * rx];
                    int64_t c1 = ix_map[x0 + 2 * rx + 1];
                    dst[4 * rx + 0] = f32_to_bf16_rne((_f16_lut[row0[c0]] - mean_f) * inv_std);
                    dst[4 * rx + 1] = f32_to_bf16_rne((_f16_lut[row0[c1]] - mean_f) * inv_std);
                    dst[4 * rx + 2] = f32_to_bf16_rne((_f16_lut[row1[c0]] - mean_f) * inv_std);
                    dst[4 * rx + 3] = f32_to_bf16_rne((_f16_lut[row1[c1]] - mean_f) * inv_std);
                }
            } else {
                for (int rx = 0; rx < hw; ++rx) {
                    int64_t c0 = ix_map[x0 + 2 * rx];
                    int64_t c1 = ix_map[x0 + 2 * rx + 1];
                    dst[4 * rx + 0] = f32_to_bf16_rne(_f16_lut[row0[c0]]);
                    dst[4 * rx + 1] = f32_to_bf16_rne(_f16_lut[row0[c1]]);
                    dst[4 * rx + 2] = f32_to_bf16_rne(_f16_lut[row1[c0]]);
                    dst[4 * rx + 3] = f32_to_bf16_rne(_f16_lut[row1[c1]]);
                }
            }
        }
    }
}


void std_mean_f32_c(const float *src, int64_t n, double *out_mean, double *out_std) {
    int nt = pick_num_threads(8);
    double sum = 0.0;
    #pragma omp parallel for num_threads(nt) reduction(+:sum) schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        sum += (double)src[i];
    }
    double mean = (n > 0) ? (sum / (double)n) : 0.0;
    double sq = 0.0;
    #pragma omp parallel for num_threads(nt) reduction(+:sq) schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        double d = (double)src[i] - mean;
        sq += d * d;
    }
    *out_mean = mean;
    *out_std = (n > 0) ? sqrt(sq / (double)n) : 0.0;
}

void denoise_prep_tile_s2d_bf16_c(
    const float *src,
    int src_h,
    int src_w,
    const int64_t *iy_map,
    const int64_t *ix_map,
    int y0,
    int x0,
    int padding,
    int tile,
    float mean_f,
    float inv_std,
    int do_affine,
    uint16_t *out_u16
) {
    int hh = tile / 2;
    int hw = tile / 2;
    int sx0 = x0 - padding;
    int fast_x = (ix_map == NULL) || (sx0 >= 0 && sx0 + tile <= src_w);
    int nt = pick_num_threads(8);

    #pragma omp parallel for num_threads(nt) schedule(static) if(hh >= 64)
    for (int ry = 0; ry < hh; ++ry) {
        int64_t sy0 = (iy_map != NULL) ? iy_map[y0 + 2 * ry] : (int64_t)(y0 + 2 * ry);
        int64_t sy1 = (iy_map != NULL) ? iy_map[y0 + 2 * ry + 1] : (int64_t)(y0 + 2 * ry + 1);
        const float *row0 = src + sy0 * (int64_t)src_w;
        const float *row1 = src + sy1 * (int64_t)src_w;
        uint16_t *dst = out_u16 + (int64_t)ry * hw * 4;

        if (fast_x) {
            int base_x = (ix_map != NULL) ? sx0 : x0;
            const float *r0 = row0 + base_x;
            const float *r1 = row1 + base_x;
            if (do_affine) {
                for (int rx = 0; rx < hw; ++rx) {
                    int c = 2 * rx;
                    dst[4 * rx + 0] = f32_to_bf16_rne((r0[c + 0] - mean_f) * inv_std);
                    dst[4 * rx + 1] = f32_to_bf16_rne((r0[c + 1] - mean_f) * inv_std);
                    dst[4 * rx + 2] = f32_to_bf16_rne((r1[c + 0] - mean_f) * inv_std);
                    dst[4 * rx + 3] = f32_to_bf16_rne((r1[c + 1] - mean_f) * inv_std);
                }
            } else {
                for (int rx = 0; rx < hw; ++rx) {
                    int c = 2 * rx;
                    dst[4 * rx + 0] = f32_to_bf16_rne(r0[c + 0]);
                    dst[4 * rx + 1] = f32_to_bf16_rne(r0[c + 1]);
                    dst[4 * rx + 2] = f32_to_bf16_rne(r1[c + 0]);
                    dst[4 * rx + 3] = f32_to_bf16_rne(r1[c + 1]);
                }
            }
        } else {
            if (do_affine) {
                for (int rx = 0; rx < hw; ++rx) {
                    int64_t c0 = ix_map[x0 + 2 * rx];
                    int64_t c1 = ix_map[x0 + 2 * rx + 1];
                    dst[4 * rx + 0] = f32_to_bf16_rne((row0[c0] - mean_f) * inv_std);
                    dst[4 * rx + 1] = f32_to_bf16_rne((row0[c1] - mean_f) * inv_std);
                    dst[4 * rx + 2] = f32_to_bf16_rne((row1[c0] - mean_f) * inv_std);
                    dst[4 * rx + 3] = f32_to_bf16_rne((row1[c1] - mean_f) * inv_std);
                }
            } else {
                for (int rx = 0; rx < hw; ++rx) {
                    int64_t c0 = ix_map[x0 + 2 * rx];
                    int64_t c1 = ix_map[x0 + 2 * rx + 1];
                    dst[4 * rx + 0] = f32_to_bf16_rne(row0[c0]);
                    dst[4 * rx + 1] = f32_to_bf16_rne(row0[c1]);
                    dst[4 * rx + 2] = f32_to_bf16_rne(row1[c0]);
                    dst[4 * rx + 3] = f32_to_bf16_rne(row1[c1]);
                }
            }
        }
    }
}

void denoise_unpack_p2s_chfirst_write_f32_c(
    const uint16_t *in_u16,
    int hh,
    int hw,
    int pad,
    int bh,
    int bw,
    float *out_f32,
    int out_w,
    int y0,
    int x0,
    float std_f,
    float mean_f,
    int do_affine
) {
    int64_t plane = (int64_t)hh * (int64_t)hw;
    const uint16_t *p00 = in_u16;
    const uint16_t *p01 = in_u16 + plane;
    const uint16_t *p10 = in_u16 + 2 * plane;
    const uint16_t *p11 = in_u16 + 3 * plane;
    int nt = pick_num_threads(8);

    #pragma omp parallel for num_threads(nt) schedule(static) if(bh >= 128)
    for (int r = 0; r < bh; ++r) {
        int py = pad + r;
        int hy = py >> 1;
        int ey = py & 1;
        const uint16_t *r_even = (ey == 0 ? p00 : p10) + (int64_t)hy * hw;
        const uint16_t *r_odd  = (ey == 0 ? p01 : p11) + (int64_t)hy * hw;
        float *dst = out_f32 + (int64_t)(y0 + r) * out_w + x0;
        int px0 = pad;
        if ((px0 & 1) == 0) {
            int hx0 = px0 >> 1;
            int n_pairs = bw >> 1;
            if (do_affine) {
                for (int k = 0; k < n_pairs; ++k) {
                    dst[2 * k + 0] = bf16_to_f32(r_even[hx0 + k]) * std_f + mean_f;
                    dst[2 * k + 1] = bf16_to_f32(r_odd[hx0 + k])  * std_f + mean_f;
                }
                if (bw & 1) {
                    dst[bw - 1] = bf16_to_f32(r_even[hx0 + n_pairs]) * std_f + mean_f;
                }
            } else {
                for (int k = 0; k < n_pairs; ++k) {
                    dst[2 * k + 0] = bf16_to_f32(r_even[hx0 + k]);
                    dst[2 * k + 1] = bf16_to_f32(r_odd[hx0 + k]);
                }
                if (bw & 1) {
                    dst[bw - 1] = bf16_to_f32(r_even[hx0 + n_pairs]);
                }
            }
        } else {
            for (int c = 0; c < bw; ++c) {
                int px = px0 + c;
                uint16_t u = (px & 1) ? r_odd[px >> 1] : r_even[px >> 1];
                float v = bf16_to_f32(u);
                dst[c] = do_affine ? (v * std_f + mean_f) : v;
            }
        }
    }
}

void batch_s2d_4x2_bf16_c(
    const float *src,
    int b,
    int h,
    int w,
    uint16_t *out_u16
) {
    int hs = h / 4;
    int ws = w / 2;
    int64_t total_rows = (int64_t)b * hs;
    int nt = pick_num_threads(total_rows >= 2048 ? 4 : 2);
    #pragma omp parallel for num_threads(nt) schedule(static) if(total_rows >= 128)
    for (int64_t tr = 0; tr < total_rows; ++tr) {
        int bi = (int)(tr / hs);
        int ry = (int)(tr % hs);
        const float *row0 = src + ((int64_t)bi * h + 4 * ry) * w;
        const float *row1 = row0 + w;
        const float *row2 = row1 + w;
        const float *row3 = row2 + w;
        uint16_t *dst = out_u16 + tr * ws * 8;
        for (int rx = 0; rx < ws; ++rx) {
            int c = 2 * rx;
            dst[8 * rx + 0] = f32_to_bf16_rne(row0[c + 0]);
            dst[8 * rx + 1] = f32_to_bf16_rne(row0[c + 1]);
            dst[8 * rx + 2] = f32_to_bf16_rne(row1[c + 0]);
            dst[8 * rx + 3] = f32_to_bf16_rne(row1[c + 1]);
            dst[8 * rx + 4] = f32_to_bf16_rne(row2[c + 0]);
            dst[8 * rx + 5] = f32_to_bf16_rne(row2[c + 1]);
            dst[8 * rx + 6] = f32_to_bf16_rne(row3[c + 0]);
            dst[8 * rx + 7] = f32_to_bf16_rne(row3[c + 1]);
        }
    }
}

void batch_s2d_2x2_bf16_c(
    const float *src,
    int b,
    int h,
    int w,
    uint16_t *out_u16
) {
    int hs = h / 2;
    int ws = w / 2;
    int64_t total_rows = (int64_t)b * hs;
    int nt = pick_num_threads(8);
    #pragma omp parallel for num_threads(nt) schedule(static) if(total_rows >= 256)
    for (int64_t tr = 0; tr < total_rows; ++tr) {
        int bi = (int)(tr / hs);
        int ry = (int)(tr % hs);
        const float *row0 = src + ((int64_t)bi * h + 2 * ry) * w;
        const float *row1 = row0 + w;
        uint16_t *dst = out_u16 + tr * ws * 4;
        for (int rx = 0; rx < ws; ++rx) {
            int c = 2 * rx;
            dst[4 * rx + 0] = f32_to_bf16_rne(row0[c + 0]);
            dst[4 * rx + 1] = f32_to_bf16_rne(row0[c + 1]);
            dst[4 * rx + 2] = f32_to_bf16_rne(row1[c + 0]);
            dst[4 * rx + 3] = f32_to_bf16_rne(row1[c + 1]);
        }
    }
}

void batch_s2d_2x2_8ch_bf16_c(
    const float *src,
    int b,
    int h,
    int w,
    uint16_t *out_u16
) {
    int hs = h / 2;
    int ws = w / 2;
    int64_t total_rows = (int64_t)b * hs;
    int nt = pick_num_threads(8);
    #pragma omp parallel for num_threads(nt) schedule(static) if(total_rows >= 128)
    for (int64_t tr = 0; tr < total_rows; ++tr) {
        int bi = (int)(tr / hs);
        int ry = (int)(tr % hs);
        const float *row0 = src + ((int64_t)bi * h + 2 * ry) * w;
        const float *row1 = row0 + w;
        uint16_t *dst = out_u16 + tr * ws * 8;
        for (int rx = 0; rx < ws; ++rx) {
            int c = 2 * rx;
            dst[8 * rx + 0] = f32_to_bf16_rne(row0[c + 0]);
            dst[8 * rx + 1] = f32_to_bf16_rne(row0[c + 1]);
            dst[8 * rx + 2] = f32_to_bf16_rne(row1[c + 0]);
            dst[8 * rx + 3] = f32_to_bf16_rne(row1[c + 1]);
            dst[8 * rx + 4] = 0;
            dst[8 * rx + 5] = 0;
            dst[8 * rx + 6] = 0;
            dst[8 * rx + 7] = 0;
        }
    }
}

void topaz_prep_zero_padded_s2d_8ch_bf16_c(
    const float *src,
    int h,
    int w,
    int y_off,
    int x_off,
    int hs,
    int ws,
    uint16_t *out_u16
) {
    int nt = pick_num_threads(8);
    #pragma omp parallel for num_threads(nt) schedule(static) if(hs >= 64)
    for (int ry = 0; ry < hs; ++ry) {
        int y0 = y_off + 2 * ry;
        int y1 = y0 + 1;
        const float *row0 = (y0 >= 0 && y0 < h) ? (src + (int64_t)y0 * w) : NULL;
        const float *row1 = (y1 >= 0 && y1 < h) ? (src + (int64_t)y1 * w) : NULL;
        uint16_t *dst = out_u16 + (int64_t)ry * ws * 8;
        for (int rx = 0; rx < ws; ++rx) {
            int x0 = x_off + 2 * rx;
            int x1 = x0 + 1;
            dst[8 * rx + 0] = (row0 && x0 >= 0 && x0 < w) ? f32_to_bf16_rne(row0[x0]) : 0;
            dst[8 * rx + 1] = (row0 && x1 >= 0 && x1 < w) ? f32_to_bf16_rne(row0[x1]) : 0;
            dst[8 * rx + 2] = (row1 && x0 >= 0 && x0 < w) ? f32_to_bf16_rne(row1[x0]) : 0;
            dst[8 * rx + 3] = (row1 && x1 >= 0 && x1 < w) ? f32_to_bf16_rne(row1[x1]) : 0;
            dst[8 * rx + 4] = 0;
            dst[8 * rx + 5] = 0;
            dst[8 * rx + 6] = 0;
            dst[8 * rx + 7] = 0;
        }
    }
}

void topaz_prep_zero_padded_s2d_bf16_c(
    const float *src,
    int src_h,
    int src_w,
    int y_off,
    int x_off,
    int hs,
    int ws,
    uint16_t *out_u16
) {
    int nt = pick_num_threads(8);
    #pragma omp parallel for num_threads(nt) schedule(static) if(hs >= 64)
    for (int ry = 0; ry < hs; ++ry) {
        int sy0 = y_off + 2 * ry;
        int sy1 = sy0 + 1;
        int v0 = (sy0 >= 0 && sy0 < src_h);
        int v1 = (sy1 >= 0 && sy1 < src_h);
        const float *row0 = v0 ? (src + (int64_t)sy0 * src_w) : NULL;
        const float *row1 = v1 ? (src + (int64_t)sy1 * src_w) : NULL;
        uint16_t *dst = out_u16 + (int64_t)ry * ws * 4;
        for (int rx = 0; rx < ws; ++rx) {
            int sx0 = x_off + 2 * rx;
            int sx1 = sx0 + 1;
            float p00 = (v0 && sx0 >= 0 && sx0 < src_w) ? row0[sx0] : 0.0f;
            float p01 = (v0 && sx1 >= 0 && sx1 < src_w) ? row0[sx1] : 0.0f;
            float p10 = (v1 && sx0 >= 0 && sx0 < src_w) ? row1[sx0] : 0.0f;
            float p11 = (v1 && sx1 >= 0 && sx1 < src_w) ? row1[sx1] : 0.0f;
            dst[4 * rx + 0] = f32_to_bf16_rne(p00);
            dst[4 * rx + 1] = f32_to_bf16_rne(p01);
            dst[4 * rx + 2] = f32_to_bf16_rne(p10);
            dst[4 * rx + 3] = f32_to_bf16_rne(p11);
        }
    }
}

void fp32_to_bf16_c(const float *src, int64_t n, uint16_t *dst) {
    const int nt = pick_num_threads(4);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static) if(n >= 65536)
#endif
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

void fp32_to_bf16_slice_c(const float *__restrict__ src, int h, int w, int x0, int ws, uint16_t *__restrict__ dst) {
    const int nt = pick_num_threads(4);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static) if((int64_t)h * ws >= 65536)
#endif
    for (int y = 0; y < h; ++y) {
        const float *srow = src + (int64_t)y * w + x0;
        uint16_t *drow = dst + (int64_t)y * ws;
        for (int x = 0; x < ws; ++x) {
            drow[x] = f32_to_bf16_rne(srow[x]);
        }
    }
}

void bf16_stitch_h_to_f32_c(
    const uint16_t *__restrict__ s0,
    const uint16_t *__restrict__ s1,
    int exp_h,
    int yw,
    int w0,
    int w1,
    float *__restrict__ out
) {
    const int exp_w = w0 + w1;
    uint32_t *out32 = (uint32_t *)out;
    for (int y = 0; y < exp_h; ++y) {
        const uint16_t *r0 = s0 + (int64_t)y * yw;
        const uint16_t *r1 = s1 + (int64_t)y * yw;
        uint32_t *d = out32 + (int64_t)y * exp_w;
        for (int x = 0; x < w0; ++x) {
            d[x] = ((uint32_t)r0[x]) << 16;
        }
        for (int x = 0; x < w1; ++x) {
            d[w0 + x] = ((uint32_t)r1[x]) << 16;
        }
    }
}

void batch_quantize_u8_lut_c(const float *__restrict__ src, int b, int n_per_img, uint8_t *__restrict__ out_u8) {
    // Quantize (B, 64, 64) float32 -> (B, 16, 32, 8) uint8 in 4x2 space-to-depth order,
    // with 256-entry bf16 LUT replicated into 8 pages (rows B .. B+7) to avoid DRAM bank hotspot.
    const int64_t total = (int64_t)b * (int64_t)n_per_img;
    const int nt = pick_num_threads(4);
    float lo = src[0], hi = src[0];
#ifdef __AVX2__
    const int64_t n_vec = total & ~31LL;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) reduction(min:lo) reduction(max:hi) schedule(static) if(total >= 65536)
#endif
    for (int64_t blk = 0; blk < n_vec; blk += 1024) {
        int64_t end = blk + 1024;
        if (end > n_vec) end = n_vec;
        __m256 vmin = _mm256_loadu_ps(src + blk);
        __m256 vmax = vmin;
        for (int64_t i = blk + 8; i < end; i += 8) {
            __m256 v = _mm256_loadu_ps(src + i);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
        }
        float tmp_min[8], tmp_max[8];
        _mm256_storeu_ps(tmp_min, vmin);
        _mm256_storeu_ps(tmp_max, vmax);
        for (int k = 0; k < 8; ++k) {
            if (tmp_min[k] < lo) lo = tmp_min[k];
            if (tmp_max[k] > hi) hi = tmp_max[k];
        }
    }
    for (int64_t i = n_vec; i < total; ++i) {
        if (src[i] < lo) lo = src[i];
        if (src[i] > hi) hi = src[i];
    }
#else
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) reduction(min:lo) reduction(max:hi) schedule(static) if(total >= 65536)
#endif
    for (int64_t i = 0; i < total; ++i) {
        float v = src[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
#endif
    float span = hi - lo;
    if (span < 1e-8f) span = 1e-8f;
    const float inv_scale = 255.0f / span;
    const float scale = span / 255.0f;

    if (n_per_img == 4096) {
#ifdef __AVX2__
        const __m256 vscale = _mm256_set1_ps(inv_scale);
        const __m256 vbias = _mm256_set1_ps(-lo * inv_scale + 0.5f);
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 v255 = _mm256_set1_ps(255.0f);
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static) if(b >= 16)
#endif
        for (int bi = 0; bi < b; ++bi) {
            const float *im = src + (int64_t)bi * 4096;
            uint8_t *dst = out_u8 + (int64_t)bi * 4096;
            for (int py = 0; py < 16; ++py) {
                const float *r0 = im + (py * 4 + 0) * 64;
                const float *r1 = im + (py * 4 + 1) * 64;
                const float *r2 = im + (py * 4 + 2) * 64;
                const float *r3 = im + (py * 4 + 3) * 64;
                uint8_t *d = dst + py * 256;
                // Process 8 x-columns (= 4 px groups = 32 output bytes) per iteration!
                for (int x = 0; x < 64; x += 8) {
                    __m256 f0 = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_loadu_ps(r0 + x), vscale, vbias), vzero), v255);
                    __m256 f1 = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_loadu_ps(r1 + x), vscale, vbias), vzero), v255);
                    __m256 f2 = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_loadu_ps(r2 + x), vscale, vbias), vzero), v255);
                    __m256 f3 = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_loadu_ps(r3 + x), vscale, vbias), vzero), v255);
                    __m256i i0 = _mm256_cvttps_epi32(f0);
                    __m256i i1 = _mm256_cvttps_epi32(f1);
                    __m256i i2 = _mm256_cvttps_epi32(f2);
                    __m256i i3 = _mm256_cvttps_epi32(f3);
                    // Pack 32-bit -> 16-bit -> 8-bit in lane order:
                    // lane 0 has [0..3], lane 1 has [4..7]. packus_epi32(i0, i1) -> lane0: [r0[0..3], r1[0..3]], lane1: [r0[4..7], r1[4..7]]
                    __m256i p01 = _mm256_packus_epi32(i0, i1);
                    __m256i p23 = _mm256_packus_epi32(i2, i3);
                    // packus_epi16(p01, p23) -> lane0: [r0[0..3], r1[0..3], r2[0..3], r3[0..3]], lane1: [r0[4..7], r1[4..7], r2[4..7], r3[4..7]]
                    __m256i p = _mm256_packus_epi16(p01, p23);
                    // Shuffle within each 128-bit lane to interleave 2-byte pairs:
                    // [r0[0], r0[1], r1[0], r1[1], r2[0], r2[1], r3[0], r3[1],
                    //  r0[2], r0[3], r1[2], r1[3], r2[2], r2[3], r3[2], r3[3]]
                    const __m256i shuf = _mm256_setr_epi8(
                        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                        0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15
                    );
                    __m256i res = _mm256_shuffle_epi8(p, shuf);
                    _mm256_storeu_si256((__m256i *)(d + x * 4), res);
                }
            }
        }
#else
#ifdef _OPENMP
        #pragma omp parallel for num_threads(nt) schedule(static) if(b >= 16)
#endif
        for (int bi = 0; bi < b; ++bi) {
            const float *im = src + (int64_t)bi * 4096;
            uint8_t *dst = out_u8 + (int64_t)bi * 4096;
            for (int py = 0; py < 16; ++py) {
                const float *r0 = im + (py * 4 + 0) * 64;
                const float *r1 = im + (py * 4 + 1) * 64;
                const float *r2 = im + (py * 4 + 2) * 64;
                const float *r3 = im + (py * 4 + 3) * 64;
                uint8_t *d = dst + py * 256;
                for (int px = 0; px < 32; ++px) {
                    const int x = px << 1;
                    float vals[8] = {
                        r0[x], r0[x + 1], r1[x], r1[x + 1],
                        r2[x], r2[x + 1], r3[x], r3[x + 1],
                    };
                    for (int k = 0; k < 8; ++k) {
                        int qi = (int)((vals[k] - lo) * inv_scale + 0.5f);
                        if (qi < 0) qi = 0;
                        else if (qi > 255) qi = 255;
                        d[px * 8 + k] = (uint8_t)qi;
                    }
                }
            }
        }
#endif
    } else {
        for (int64_t i = 0; i < total; ++i) {
            int qi = (int)((src[i] - lo) * inv_scale + 0.5f);
            if (qi < 0) qi = 0;
            else if (qi > 255) qi = 255;
            out_u8[i] = (uint8_t)qi;
        }
    }
    uint16_t *lut0 = (uint16_t *)(out_u8 + total);
    for (int k = 0; k < 256; ++k) {
        lut0[k] = f32_to_bf16_rne(lo + (float)k * scale);
    }
    for (int p = 1; p < 8; ++p) {
        memcpy(out_u8 + total + (int64_t)p * 4096, lut0, 512);
    }
}
"""

_LIB: Any = None
_TRIED = False


def _load_lib() -> Any:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("TT_CRYO_FAST_HOST", "1") in ("0", ""):
        return None
    h = hashlib.sha256(_C_SRC.encode()).hexdigest()[:12]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "tt-cryo")
    so = os.path.join(cache, f"pick_fast_host_{h}.so")
    try:
        if not os.path.exists(so):
            os.makedirs(cache, exist_ok=True)
            fd, tmp_c = tempfile.mkstemp(suffix=".c", dir=cache)
            tmp_so = tmp_c[:-2] + ".so"
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(_C_SRC)
                try:
                    subprocess.check_call(
                        ["cc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", tmp_c, "-lm", "-o", tmp_so],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except subprocess.CalledProcessError:
                    subprocess.check_call(
                        ["cc", "-O3", "-shared", "-fPIC", tmp_c, "-lm", "-o", tmp_so],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                os.replace(tmp_so, so)
            finally:
                for p in (tmp_c, tmp_so):
                    if os.path.exists(p):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
        lib = ctypes.CDLL(so)
        lib.std_mean_f32_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        lib.std_mean_f32_c.restype = None
        lib.std_mean_f16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        lib.std_mean_f16_c.restype = None
        lib.denoise_prep_tile_s2d_bf16_from_f16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.denoise_prep_tile_s2d_bf16_from_f16_c.restype = None
        lib.denoise_prep_tile_s2d_bf16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.denoise_prep_tile_s2d_bf16_c.restype = None
        lib.denoise_unpack_p2s_chfirst_write_f32_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        lib.denoise_unpack_p2s_chfirst_write_f32_c.restype = None
        lib.batch_s2d_4x2_bf16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.batch_s2d_4x2_bf16_c.restype = None
        lib.batch_s2d_2x2_bf16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.batch_s2d_2x2_bf16_c.restype = None
        lib.batch_s2d_2x2_8ch_bf16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.batch_s2d_2x2_8ch_bf16_c.restype = None
        lib.topaz_prep_zero_padded_s2d_8ch_bf16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.topaz_prep_zero_padded_s2d_8ch_bf16_c.restype = None
        lib.topaz_prep_zero_padded_s2d_bf16_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.topaz_prep_zero_padded_s2d_bf16_c.restype = None
        lib.fp32_to_bf16_c.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.fp32_to_bf16_c.restype = None
        lib.fp32_to_bf16_slice_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.fp32_to_bf16_slice_c.restype = None
        lib.bf16_stitch_h_to_f32_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.bf16_stitch_h_to_f32_c.restype = None
        lib.batch_quantize_u8_lut_c.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.batch_quantize_u8_lut_c.restype = None
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def std_mean_f32_fast(arr: np.ndarray) -> tuple[float, float] | None:
    lib = _load_lib()
    if lib is None or arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        return None
    m = ctypes.c_double(0.0)
    s = ctypes.c_double(0.0)
    lib.std_mean_f32_c(arr.ctypes.data, ctypes.c_int64(arr.size), ctypes.byref(m), ctypes.byref(s))
    return float(s.value), float(m.value)


def denoise_prep_tile_s2d_bf16_fast(
    src_img: np.ndarray,
    iy_map: np.ndarray | None,
    ix_map: np.ndarray | None,
    y0: int,
    x0: int,
    padding: int,
    tile: int,
    mean_f: float,
    inv_std: float,
    do_affine: bool,
    out_u16: np.ndarray,
) -> bool:
    lib = _load_lib()
    if lib is None or src_img.dtype != np.float32 or not src_img.flags["C_CONTIGUOUS"]:
        return False
    if iy_map is not None and (iy_map.dtype != np.int64 or not iy_map.flags["C_CONTIGUOUS"]):
        return False
    if ix_map is not None and (ix_map.dtype != np.int64 or not ix_map.flags["C_CONTIGUOUS"]):
        return False
    iy_ptr = iy_map.ctypes.data if iy_map is not None else 0
    ix_ptr = ix_map.ctypes.data if ix_map is not None else 0
    lib.denoise_prep_tile_s2d_bf16_c(
        src_img.ctypes.data,
        int(src_img.shape[0]),
        int(src_img.shape[1]),
        iy_ptr,
        ix_ptr,
        int(y0),
        int(x0),
        int(padding),
        int(tile),
        float(mean_f),
        float(inv_std),
        1 if do_affine else 0,
        out_u16.ctypes.data,
    )
    return True


def denoise_unpack_p2s_chfirst_write_f32_fast(
    in_u16: np.ndarray,
    hh: int,
    hw: int,
    padding: int,
    bh: int,
    bw: int,
    out_arr: np.ndarray,
    y0: int,
    x0: int,
    std_f: float,
    mean_f: float,
    do_affine: bool,
) -> bool:
    lib = _load_lib()
    if lib is None or not in_u16.flags["C_CONTIGUOUS"] or not out_arr.flags["C_CONTIGUOUS"]:
        return False
    lib.denoise_unpack_p2s_chfirst_write_f32_c(
        in_u16.ctypes.data,
        int(hh),
        int(hw),
        int(padding),
        int(bh),
        int(bw),
        out_arr.ctypes.data,
        int(out_arr.shape[1]),
        int(y0),
        int(x0),
        float(std_f),
        float(mean_f),
        1 if do_affine else 0,
    )
    return True


def batch_s2d_4x2_bf16_fast(src: np.ndarray, out_u16: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    b, h, w = src.shape
    if (h & 3) or (w & 1):
        return False
    lib.batch_s2d_4x2_bf16_c(src.ctypes.data, int(b), int(h), int(w), out_u16.ctypes.data)
    return True


def batch_s2d_2x2_bf16_fast(src: np.ndarray, out_u16: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    b, h, w = src.shape
    if (h & 1) or (w & 1):
        return False
    lib.batch_s2d_2x2_bf16_c(src.ctypes.data, int(b), int(h), int(w), out_u16.ctypes.data)
    return True


def batch_s2d_2x2_8ch_bf16_fast(src: np.ndarray, out_u16: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    b, h, w = src.shape
    if (h & 1) or (w & 1):
        return False
    lib.batch_s2d_2x2_8ch_bf16_c(src.ctypes.data, int(b), int(h), int(w), out_u16.ctypes.data)
    return True


def topaz_prep_zero_padded_s2d_8ch_bf16_fast(
    src: np.ndarray,
    y_off: int,
    x_off: int,
    hs: int,
    ws: int,
    out_u16: np.ndarray,
) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    lib.topaz_prep_zero_padded_s2d_8ch_bf16_c(
        src.ctypes.data,
        int(src.shape[0]),
        int(src.shape[1]),
        int(y_off),
        int(x_off),
        int(hs),
        int(ws),
        out_u16.ctypes.data,
    )
    return True


def topaz_prep_zero_padded_s2d_bf16_fast(
    src: np.ndarray,
    y_off: int,
    x_off: int,
    hs: int,
    ws: int,
    out_u16: np.ndarray,
) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    lib.topaz_prep_zero_padded_s2d_bf16_c(
        src.ctypes.data,
        int(src.shape[0]),
        int(src.shape[1]),
        int(y_off),
        int(x_off),
        int(hs),
        int(ws),
        out_u16.ctypes.data,
    )
    return True


def std_mean_f16_fast(arr: np.ndarray) -> tuple[float, float] | None:
    lib = _load_lib()
    if lib is None or arr.dtype != np.float16 or not arr.flags["C_CONTIGUOUS"]:
        return None
    m = ctypes.c_double(0.0)
    s = ctypes.c_double(0.0)
    lib.std_mean_f16_c(arr.ctypes.data, ctypes.c_int64(arr.size), ctypes.byref(m), ctypes.byref(s))
    return float(s.value), float(m.value)


def denoise_prep_tile_s2d_bf16_from_f16_fast(
    src_img: np.ndarray,
    iy_map: np.ndarray | None,
    ix_map: np.ndarray | None,
    y0: int,
    x0: int,
    padding: int,
    tile: int,
    mean_f: float,
    inv_std: float,
    do_affine: bool,
    out_u16: np.ndarray,
) -> bool:
    lib = _load_lib()
    if lib is None or src_img.dtype != np.float16 or not src_img.flags["C_CONTIGUOUS"]:
        return False
    if iy_map is not None and (iy_map.dtype != np.int64 or not iy_map.flags["C_CONTIGUOUS"]):
        return False
    if ix_map is not None and (ix_map.dtype != np.int64 or not ix_map.flags["C_CONTIGUOUS"]):
        return False
    iy_ptr = iy_map.ctypes.data if iy_map is not None else 0
    ix_ptr = ix_map.ctypes.data if ix_map is not None else 0
    lib.denoise_prep_tile_s2d_bf16_from_f16_c(
        src_img.ctypes.data,
        int(src_img.shape[0]),
        int(src_img.shape[1]),
        iy_ptr,
        ix_ptr,
        int(y0),
        int(x0),
        int(padding),
        int(tile),
        float(mean_f),
        float(inv_std),
        1 if do_affine else 0,
        out_u16.ctypes.data,
    )
    return True


def fp32_to_bf16_fast(src: np.ndarray, out_u16: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    lib.fp32_to_bf16_c(src.ctypes.data, ctypes.c_int64(src.size), out_u16.ctypes.data)
    return True


def fp32_to_bf16_slice_fast(src: np.ndarray, x0: int, ws: int, out_u16: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"] or src.ndim != 2:
        return False
    h, w = int(src.shape[0]), int(src.shape[1])
    if x0 < 0 or ws <= 0 or x0 + ws > w or out_u16.size < h * ws:
        return False
    lib.fp32_to_bf16_slice_c(src.ctypes.data, h, w, x0, ws, out_u16.ctypes.data)
    return True


def bf16_stitch_h_to_f32_fast(
    s0_u16: np.ndarray, s1_u16: np.ndarray, exp_h: int, yw: int, w0: int, w1: int, out_f32: np.ndarray
) -> bool:
    lib = _load_lib()
    if lib is None or not s0_u16.flags["C_CONTIGUOUS"] or not s1_u16.flags["C_CONTIGUOUS"]:
        return False
    lib.bf16_stitch_h_to_f32_c(s0_u16.ctypes.data, s1_u16.ctypes.data, exp_h, yw, w0, w1, out_f32.ctypes.data)
    return True


def batch_quantize_u8_lut_fast(src: np.ndarray, out_u8: np.ndarray) -> bool:
    lib = _load_lib()
    if lib is None or src.dtype != np.float32 or not src.flags["C_CONTIGUOUS"]:
        return False
    b = int(src.shape[0])
    n_per_img = int(src.size // b) if b > 0 else 0
    if n_per_img < 512 or out_u8.size < (b + 8) * n_per_img:
        return False
    lib.batch_quantize_u8_lut_c(src.ctypes.data, b, n_per_img, out_u8.ctypes.data)
    return True
