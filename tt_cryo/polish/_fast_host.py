"""Compiled C/OpenMP host helpers for tt_cryo.polish.

All kernels match the pure-NumPy float64 reference formulas and fall back cleanly
to None when a C compiler is unavailable or TT_CRYO_FAST_HOST=0.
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
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int polish_num_threads(int cap) {
#ifdef _OPENMP
    int nt = omp_get_max_threads();
    return (nt > cap) ? cap : (nt < 1 ? 1 : nt);
#else
    (void)cap;
    return 1;
#endif
}

/* Pass 1: compute per-patch background noise std and argmax peak index. */
void patch_stats_and_argmax_c(
    const float *patches,
    const uint8_t *bg_mask,
    int64_t n_patches,
    int h,
    int w,
    int bg_count,
    double *out_std,
    int32_t *out_py,
    int32_t *out_px
) {
    int64_t hw = (int64_t)h * (int64_t)w;
    int nt = polish_num_threads(16);
    double inv_bg = (bg_count > 0) ? (1.0 / (double)bg_count) : (1.0 / (double)hw);

    #pragma omp parallel for num_threads(nt) schedule(static) if(n_patches >= 64)
    for (int64_t b = 0; b < n_patches; ++b) {
        const float *p = patches + b * hw;
        double s1 = 0.0;
        double s2 = 0.0;
        float best_v = p[0];
        int64_t best_i = 0;
        if (bg_count > 0) {
            for (int64_t i = 0; i < hw; ++i) {
                float v = p[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
                if (bg_mask[i]) {
                    double dv = (double)v;
                    s1 += dv;
                    s2 += dv * dv;
                }
            }
        } else {
            for (int64_t i = 0; i < hw; ++i) {
                float v = p[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
                double dv = (double)v;
                s1 += dv;
                s2 += dv * dv;
            }
        }
        double mean = s1 * inv_bg;
        double var = s2 * inv_bg - mean * mean;
        out_std[b] = (var > 0.0) ? sqrt(var) : 0.0;
        out_py[b] = (int32_t)(best_i / w);
        out_px[b] = (int32_t)(best_i % w);
    }
}

/* Pass 2: normalize patches by scale and extract quadratic subpixel peaks. */
void normalize_and_subpixel_c(
    const float *patches,
    const float *scale,
    const int32_t *py_arr,
    const int32_t *px_arr,
    int64_t n_patches,
    int h,
    int w,
    float *out_normed,
    double *out_dx,
    double *out_dy,
    double *out_snr
) {
    int64_t hw = (int64_t)h * (int64_t)w;
    int cy = h / 2;
    int cx = w / 2;
    int nt = polish_num_threads(16);

    #pragma omp parallel for num_threads(nt) schedule(static) if(n_patches >= 64)
    for (int64_t b = 0; b < n_patches; ++b) {
        const float *src = patches + b * hw;
        float *dst = out_normed + b * hw;
        float inv_s = 1.0f / scale[b];
        for (int64_t i = 0; i < hw; ++i) {
            dst[i] = src[i] * inv_s;
        }
        int py = py_arr[b];
        int px = px_arr[b];
        double v0 = (double)dst[(int64_t)py * w + px];
        int pym = (py > 0) ? (py - 1) : 0;
        int pyp = (py < h - 1) ? (py + 1) : (h - 1);
        int pxm = (px > 0) ? (px - 1) : 0;
        int pxp = (px < w - 1) ? (px + 1) : (w - 1);
        double vym = (double)dst[(int64_t)pym * w + px];
        double vyp = (double)dst[(int64_t)pyp * w + px];
        double vxm = (double)dst[(int64_t)py * w + pxm];
        double vxp = (double)dst[(int64_t)py * w + pxp];
        double dy_den = vym - 2.0 * v0 + vyp;
        double dx_den = vxm - 2.0 * v0 + vxp;
        double sub_y = (py > 0 && py < h - 1 && fabs(dy_den) > 1e-12) ? (0.5 * (vym - vyp) / dy_den) : 0.0;
        double sub_x = (px > 0 && px < w - 1 && fabs(dx_den) > 1e-12) ? (0.5 * (vxm - vxp) / dx_den) : 0.0;
        if (sub_y < -0.5) sub_y = -0.5;
        if (sub_y > 0.5) sub_y = 0.5;
        if (sub_x < -0.5) sub_x = -0.5;
        if (sub_x > 0.5) sub_x = 0.5;
        out_dx[b] = (double)(px - cx) + sub_x;
        out_dy[b] = (double)(py - cy) + sub_y;
        out_snr[b] = v0;
    }
}

/* Fused bilinear interpolation + central-difference gradient + O(P*F) temporal stencils. */
double gp_bilinear_and_temporal_c(
    const float *normed,
    const double *xy,
    int n_part,
    int n_frames,
    int h,
    int w,
    double lam_acc,
    double *out_grad,
    double *out_mg_vel_x,
    double *out_mg_vel_y,
    double *out_acc_loss
) {
    int64_t hw = (int64_t)h * (int64_t)w;
    double cx = (double)(w / 2);
    double cy = (double)(h / 2);
    double xlim = (double)(w - 2) - 1e-6;
    double ylim = (double)(h - 2) - 1e-6;
    int nt = polish_num_threads(16);

    double data_loss = 0.0;
    double acc_loss = 0.0;

    #pragma omp parallel for num_threads(nt) reduction(+:data_loss,acc_loss) schedule(static) if(n_part >= 16)
    for (int p = 0; p < n_part; ++p) {
        const double *xyp = xy + (int64_t)p * n_frames * 2;
        double *gp = out_grad + (int64_t)p * n_frames * 2;
        double *mvx = out_mg_vel_x + (int64_t)p * n_frames;
        double *mvy = out_mg_vel_y + (int64_t)p * n_frames;

        for (int f = 0; f < n_frames; ++f) {
            double xf = xyp[2 * f + 0] + cx;
            double yf = xyp[2 * f + 1] + cy;
            if (xf < 1.0) xf = 1.0; else if (xf > xlim) xf = xlim;
            if (yf < 1.0) yf = 1.0; else if (yf > ylim) yf = ylim;
            int x0 = (int)floor(xf);
            int y0 = (int)floor(yf);
            if (x0 < 1) x0 = 1; else if (x0 > w - 3) x0 = w - 3;
            if (y0 < 1) y0 = 1; else if (y0 > h - 3) y0 = h - 3;
            double wx = xf - (double)x0;
            double wy = yf - (double)y0;
            double omx = 1.0 - wx;
            double omy = 1.0 - wy;

            const float *patch = normed + ((int64_t)p * n_frames + f) * hw;
            int64_t base = (int64_t)y0 * w + x0;
            double v00 = (double)patch[base];
            double v01 = (double)patch[base + 1];
            double v10 = (double)patch[base + w];
            double v11 = (double)patch[base + w + 1];

            double val = omy * (omx * v00 + wx * v01) + wy * (omx * v10 + wx * v11);
            data_loss -= val;

            double gx00 = 0.5 * (v01 - (double)patch[base - 1]);
            double gx01 = 0.5 * ((double)patch[base + 2] - v00);
            double gx10 = 0.5 * (v11 - (double)patch[base + w - 1]);
            double gx11 = 0.5 * ((double)patch[base + w + 2] - v10);
            double dv_dx = omy * (omx * gx00 + wx * gx01) + wy * (omx * gx10 + wx * gx11);

            double gy00 = 0.5 * (v10 - (double)patch[base - w]);
            double gy01 = 0.5 * (v11 - (double)patch[base - w + 1]);
            double gy10 = 0.5 * ((double)patch[base + 2 * w] - v00);
            double gy11 = 0.5 * ((double)patch[base + 2 * w + 1] - v01);
            double dv_dy = omy * (omx * gy00 + wx * gy01) + wy * (omx * gy10 + wx * gy11);

            gp[2 * f + 0] = -dv_dx;
            gp[2 * f + 1] = -dv_dy;
            mvx[f] = 0.0;
            mvy[f] = 0.0;
        }

        /* Velocity operator D1^T D1 (exact) */
        for (int f = 0; f < n_frames - 1; ++f) {
            double dx = xyp[2 * (f + 1) + 0] - xyp[2 * f + 0];
            double dy = xyp[2 * (f + 1) + 1] - xyp[2 * f + 1];
            mvx[f] -= dx;
            mvx[f + 1] += dx;
            mvy[f] -= dy;
            mvy[f + 1] += dy;
        }

        /* Acceleration operator D2^T D2 (exact) */
        for (int f = 0; f < n_frames - 2; ++f) {
            double ax = xyp[2 * f + 0] - 2.0 * xyp[2 * (f + 1) + 0] + xyp[2 * (f + 2) + 0];
            double ay = xyp[2 * f + 1] - 2.0 * xyp[2 * (f + 1) + 1] + xyp[2 * (f + 2) + 1];
            acc_loss += 0.5 * lam_acc * (ax * ax + ay * ay);
            double lax = lam_acc * ax;
            double lay = lam_acc * ay;
            gp[2 * f + 0] += lax;
            gp[2 * (f + 1) + 0] -= 2.0 * lax;
            gp[2 * (f + 2) + 0] += lax;
            gp[2 * f + 1] += lay;
            gp[2 * (f + 1) + 1] -= 2.0 * lay;
            gp[2 * (f + 2) + 1] += lay;
        }
    }
    *out_acc_loss = acc_loss;
    return data_loss;
}

/* Fused single-pass host accumulation for CTF odd + even + aniso-mag modes. */
void ctf_post_modes_accum_c(
    const float *obs_ri,     /* (P, H, W_h, 2) float32 */
    const float *ref_ri,     /* (P, H, W_h, 2) float32 */
    const float *sg_all,     /* (P, K_valid) float32 */
    const float *cg_all,     /* (P, K_valid) float32 or NULL */
    const int32_t *mask_y,   /* (K_valid,) */
    const int32_t *mask_x,   /* (K_valid,) */
    const uint8_t *aniso_ok, /* (K_valid,) 1 if interior, 0 otherwise */
    int n_part,
    int h,
    int w_h,
    int k_valid,
    float inv_2dk,
    int do_odd,
    int do_even,
    int do_aniso,
    double *odd_re,
    double *odd_im,
    double *h00,
    double *h01,
    double *h11,
    double *g0r,
    double *g0i,
    double *g1r,
    double *g1i,
    double *axx,
    double *axy,
    double *ayy,
    double *bx_r,
    double *bx_i,
    double *bx_ref,
    double *by_r,
    double *by_i,
    double *by_ref
) {
    int64_t plane_f = (int64_t)h * (int64_t)w_h * 2;
    int64_t row_f = (int64_t)w_h * 2;
    int nt = polish_num_threads(16);

    /* Parallelize over frequency index k so zero atomic/thread-local reduction is needed. */
    #pragma omp parallel for num_threads(nt) schedule(static) if(k_valid >= 256)
    for (int k = 0; k < k_valid; ++k) {
        int y = mask_y[k];
        int x = mask_x[k];
        int64_t off = ((int64_t)y * w_h + x) * 2;
        int is_aniso = do_aniso && aniso_ok[k];

        double s_ore = 0.0, s_oim = 0.0;
        double s_h00 = 0.0, s_h01 = 0.0, s_h11 = 0.0;
        double s_g0r = 0.0, s_g0i = 0.0, s_g1r = 0.0, s_g1i = 0.0;
        double s_axx = 0.0, s_axy = 0.0, s_ayy = 0.0;
        double s_bxr = 0.0, s_bxi = 0.0, s_bxref = 0.0;
        double s_byr = 0.0, s_byi = 0.0, s_byref = 0.0;

        for (int p = 0; p < n_part; ++p) {
            const float *op = obs_ri + (int64_t)p * plane_f + off;
            const float *rp = ref_ri + (int64_t)p * plane_f + off;
            double or_ = (double)op[0];
            double oi_ = (double)op[1];
            double rr_ = (double)rp[0];
            double ri_ = (double)rp[1];
            double sg = (double)sg_all[(int64_t)p * k_valid + k];
            double ctf = -sg;

            if (do_odd || do_even) {
                double pr = or_ * rr_ + oi_ * ri_;
                double pi = oi_ * rr_ - or_ * ri_;
                if (do_odd) {
                    s_ore += ctf * pr;
                    s_oim += ctf * pi;
                }
                if (do_even) {
                    double cg = (double)cg_all[(int64_t)p * k_valid + k];
                    double v2 = rr_ * rr_ + ri_ * ri_;
                    s_h00 += v2 * sg * sg;
                    s_h01 += v2 * sg * cg;
                    s_h11 += v2 * cg * cg;
                    s_g0r -= pr * sg;
                    s_g0i -= pi * sg;
                    s_g1r -= pr * cg;
                    s_g1i -= pi * cg;
                }
            }
            if (is_aniso) {
                double dxr = ((double)rp[2] - (double)rp[-2]) * (double)inv_2dk;
                double dxi = ((double)rp[3] - (double)rp[-1]) * (double)inv_2dk;
                double dyr = ((double)rp[row_f] - (double)rp[-row_f]) * (double)inv_2dk;
                double dyi = ((double)rp[row_f + 1] - (double)rp[-row_f + 1]) * (double)inv_2dk;
                double ctf2 = ctf * ctf;
                s_axx += ctf2 * (dxr * dxr + dxi * dxi);
                s_axy += ctf2 * (dxr * dyr + dxi * dyi);
                s_ayy += ctf2 * (dyr * dyr + dyi * dyi);
                s_bxr += ctf * (or_ * dxr + oi_ * dxi);
                s_bxi += ctf * (oi_ * dxr - or_ * dxi);
                s_bxref += ctf2 * (rr_ * dxr + ri_ * dxi);
                s_byr += ctf * (or_ * dyr + oi_ * dyi);
                s_byi += ctf * (oi_ * dyr - or_ * dyi);
                s_byref += ctf2 * (rr_ * dyr + ri_ * dyi);
            }
        }
        if (do_odd) {
            odd_re[k] = s_ore;
            odd_im[k] = s_oim;
        }
        if (do_even) {
            h00[k] = s_h00;
            h01[k] = s_h01;
            h11[k] = s_h11;
            g0r[k] = s_g0r;
            g0i[k] = s_g0i;
            g1r[k] = s_g1r;
            g1i[k] = s_g1i;
        }
        if (is_aniso) {
            axx[k] = s_axx;
            axy[k] = s_axy;
            ayy[k] = s_ayy;
            bx_r[k] = s_bxr;
            bx_i[k] = s_bxi;
            bx_ref[k] = s_bxref;
            by_r[k] = s_byr;
            by_i[k] = s_byi;
            by_ref[k] = s_byref;
        }
    }
}

/* Fast OpenMP RNE float32 -> bfloat16 (uint16_t) conversion for PCIe H2D halving. */
void f32_to_bf16_rne_c(const float *src, uint16_t *dst, int64_t n) {
    int nt = polish_num_threads(16);
    #pragma omp parallel for num_threads(nt) schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        union { float f; uint32_t u; } x;
        x.f = src[i];
        uint32_t lsb = (x.u >> 16) & 1u;
        dst[i] = (uint16_t)((x.u + 0x7FFFu + lsb) >> 16);
    }
}

/* Fast OpenMP velocity spatial precision matmul + loss + grad update:
 * k_mv_x = k_inv @ mg_vel_x, k_mv_y = k_inv @ mg_vel_y
 * vel_loss = 0.5 * lam_vel * sum(xy_x * k_mv_x + xy_y * k_mv_y)
 * grad_buf[:, :, 0] += lam_vel * k_mv_x; grad_buf[:, :, 1] += lam_vel * k_mv_y
 */
double gp_vel_grad_c(
    const double *k_inv,
    const double *mg_vel_x,
    const double *mg_vel_y,
    const double *xy,
    int n_part,
    int n_frames,
    double lam_vel,
    double *grad_buf
) {
    int nt = polish_num_threads(16);
    double vel_dot = 0.0;

    #pragma omp parallel for num_threads(nt) reduction(+:vel_dot) schedule(static) if(n_part >= 32)
    for (int p = 0; p < n_part; ++p) {
        const double *krow = k_inv + (int64_t)p * n_part;
        const double *xyp = xy + (int64_t)p * n_frames * 2;
        double *gp = grad_buf + (int64_t)p * n_frames * 2;
        double acc_x[256];
        double acc_y[256];
        if (n_frames <= 256) {
            for (int f = 0; f < n_frames; ++f) {
                acc_x[f] = 0.0;
                acc_y[f] = 0.0;
            }
            for (int q = 0; q < n_part; ++q) {
                double w = krow[q];
                const double *mxq = mg_vel_x + (int64_t)q * n_frames;
                const double *myq = mg_vel_y + (int64_t)q * n_frames;
                for (int f = 0; f < n_frames; ++f) {
                    acc_x[f] += w * mxq[f];
                    acc_y[f] += w * myq[f];
                }
            }
            for (int f = 0; f < n_frames; ++f) {
                vel_dot += xyp[2 * f + 0] * acc_x[f] + xyp[2 * f + 1] * acc_y[f];
                gp[2 * f + 0] += lam_vel * acc_x[f];
                gp[2 * f + 1] += lam_vel * acc_y[f];
            }
        } else {
            for (int f = 0; f < n_frames; ++f) {
                double sx = 0.0;
                double sy = 0.0;
                for (int q = 0; q < n_part; ++q) {
                    double w = krow[q];
                    sx += w * mg_vel_x[(int64_t)q * n_frames + f];
                    sy += w * mg_vel_y[(int64_t)q * n_frames + f];
                }
                vel_dot += xyp[2 * f + 0] * sx + xyp[2 * f + 1] * sy;
                gp[2 * f + 0] += lam_vel * sx;
                gp[2 * f + 1] += lam_vel * sy;
            }
        }
    }
    return 0.5 * lam_vel * vel_dot;
}

/* Fast OpenMP defocus search trig tables (K_full, G) in float32. */
void ctf_defocus_trig_tables_c(
    const double *alpha_f,
    const float *mask_flat,
    const double *dz_grid,
    int64_t k_full,
    int g_steps,
    float *out_c1,
    float *out_s1,
    float *out_c2,
    float *out_s2
) {
    int nt = polish_num_threads(16);
    #pragma omp parallel for num_threads(nt) schedule(static) if(k_full >= 1024)
    for (int64_t k = 0; k < k_full; ++k) {
        double m = (double)mask_flat[k];
        int64_t base = k * g_steps;
        if (m == 0.0) {
            for (int g = 0; g < g_steps; ++g) {
                out_c1[base + g] = 0.0f;
                out_s1[base + g] = 0.0f;
                out_c2[base + g] = 0.0f;
                out_s2[base + g] = 0.0f;
            }
            continue;
        }
        double a = alpha_f[k];
        for (int g = 0; g < g_steps; ++g) {
            double phi = a * dz_grid[g];
            double c = cos(phi);
            double s = sin(phi);
            out_c1[base + g] = (float)(2.0 * c * m);
            out_s1[base + g] = (float)(2.0 * s * m);
            out_c2[base + g] = (float)(-0.5 * (c * c - s * s) * m);
            out_s2[base + g] = (float)(0.5 * (2.0 * s * c) * m);
        }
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
    so = os.path.join(cache, f"polish_fast_host_{h}.so")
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
        lib.patch_stats_and_argmax_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.patch_stats_and_argmax_c.restype = None

        lib.normalize_and_subpixel_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.normalize_and_subpixel_c.restype = None

        lib.gp_bilinear_and_temporal_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.gp_bilinear_and_temporal_c.restype = ctypes.c_double

        lib.ctf_post_modes_accum_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.ctf_post_modes_accum_c.restype = None
        lib.f32_to_bf16_rne_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.f32_to_bf16_rne_c.restype = None
        lib.gp_vel_grad_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_void_p,
        ]
        lib.gp_vel_grad_c.restype = ctypes.c_double
        lib.ctf_defocus_trig_tables_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.ctf_defocus_trig_tables_c.restype = None
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def normalize_and_peak_patches_fast(
    patches: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fused patch background normalization + quadratic subpixel peak extraction."""
    lib = _load_lib()
    if lib is None or patches.dtype != np.float32 or not patches.flags["C_CONTIGUOUS"]:
        return None
    n_part, n_frames, h, w = patches.shape
    n_b = n_part * n_frames
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    bg_mask = (((yy - cy) ** 2 + (xx - cx) ** 2) > 64).astype(np.uint8)
    bg_count = int(np.count_nonzero(bg_mask))

    noise_std = np.empty(n_b, dtype=np.float64)
    py_arr = np.empty(n_b, dtype=np.int32)
    px_arr = np.empty(n_b, dtype=np.int32)
    lib.patch_stats_and_argmax_c(
        patches.ctypes.data,
        bg_mask.ctypes.data,
        ctypes.c_int64(n_b),
        int(h),
        int(w),
        int(bg_count),
        noise_std.ctypes.data,
        py_arr.ctypes.data,
        px_arr.ctypes.data,
    )
    pos = noise_std[noise_std > 0]
    median_std = float(np.median(pos)) if pos.size else 1.0
    scale = np.maximum(noise_std, 0.1 * median_std).astype(np.float32)

    normed = np.empty((n_part, n_frames, h, w), dtype=np.float32)
    dx_raw = np.empty(n_b, dtype=np.float64)
    dy_raw = np.empty(n_b, dtype=np.float64)
    peak_snr = np.empty(n_b, dtype=np.float64)
    lib.normalize_and_subpixel_c(
        patches.ctypes.data,
        scale.ctypes.data,
        py_arr.ctypes.data,
        px_arr.ctypes.data,
        ctypes.c_int64(n_b),
        int(h),
        int(w),
        normed.ctypes.data,
        dx_raw.ctypes.data,
        dy_raw.ctypes.data,
        peak_snr.ctypes.data,
    )
    return normed, dx_raw, dy_raw, peak_snr


def gp_bilinear_and_temporal_fast(
    normed: np.ndarray,
    xy: np.ndarray,
    lam_acc: float,
    grad_buf: np.ndarray,
    mg_vel_x: np.ndarray,
    mg_vel_y: np.ndarray,
) -> tuple[float, float] | None:
    """Compute bilinear data loss/grad + temporal velocity/acceleration stencils in C/OpenMP."""
    lib = _load_lib()
    if lib is None or normed.dtype != np.float32 or not normed.flags["C_CONTIGUOUS"]:
        return None
    if xy.dtype != np.float64 or not xy.flags["C_CONTIGUOUS"]:
        return None
    n_part, n_frames, h, w = normed.shape
    acc_loss = ctypes.c_double(0.0)
    data_loss = lib.gp_bilinear_and_temporal_c(
        normed.ctypes.data,
        xy.ctypes.data,
        int(n_part),
        int(n_frames),
        int(h),
        int(w),
        float(lam_acc),
        grad_buf.ctypes.data,
        mg_vel_x.ctypes.data,
        mg_vel_y.ctypes.data,
        ctypes.byref(acc_loss),
    )
    return float(data_loss), float(acc_loss.value)


def ctf_post_modes_accum_fast(
    obs_c64: np.ndarray,
    ref_c64: np.ndarray,
    sg_f32: np.ndarray,
    cg_f32: np.ndarray | None,
    mask_y: np.ndarray,
    mask_x: np.ndarray,
    aniso_ok: np.ndarray,
    inv_2dk: float,
    *,
    do_odd: bool,
    do_even: bool,
    do_aniso: bool,
) -> dict[str, np.ndarray] | None:
    """Fused single-pass host accumulation for odd, even, and aniso-mag CTF modes."""
    lib = _load_lib()
    if lib is None:
        return None
    if obs_c64.dtype != np.complex64 or ref_c64.dtype != np.complex64:
        return None
    if not obs_c64.flags["C_CONTIGUOUS"] or not ref_c64.flags["C_CONTIGUOUS"]:
        return None
    if sg_f32.dtype != np.float32 or not sg_f32.flags["C_CONTIGUOUS"]:
        return None
    if do_even and (cg_f32 is None or cg_f32.dtype != np.float32 or not cg_f32.flags["C_CONTIGUOUS"]):
        return None

    n_part, h, w_h = obs_c64.shape
    k_valid = int(mask_y.size)
    my = np.ascontiguousarray(mask_y, dtype=np.int32)
    mx = np.ascontiguousarray(mask_x, dtype=np.int32)
    aok = np.ascontiguousarray(aniso_ok, dtype=np.uint8)

    z = lambda flag: np.zeros(k_valid, dtype=np.float64) if flag else np.empty(0, dtype=np.float64)
    odd_re, odd_im = z(do_odd), z(do_odd)
    h00, h01, h11 = z(do_even), z(do_even), z(do_even)
    g0r, g0i, g1r, g1i = z(do_even), z(do_even), z(do_even), z(do_even)
    axx, axy, ayy = z(do_aniso), z(do_aniso), z(do_aniso)
    bx_r, bx_i, bx_ref = z(do_aniso), z(do_aniso), z(do_aniso)
    by_r, by_i, by_ref = z(do_aniso), z(do_aniso), z(do_aniso)

    lib.ctf_post_modes_accum_c(
        obs_c64.ctypes.data,
        ref_c64.ctypes.data,
        sg_f32.ctypes.data,
        cg_f32.ctypes.data if (do_even and cg_f32 is not None) else 0,
        my.ctypes.data,
        mx.ctypes.data,
        aok.ctypes.data,
        int(n_part),
        int(h),
        int(w_h),
        int(k_valid),
        float(inv_2dk),
        1 if do_odd else 0,
        1 if do_even else 0,
        1 if do_aniso else 0,
        odd_re.ctypes.data if do_odd else 0,
        odd_im.ctypes.data if do_odd else 0,
        h00.ctypes.data if do_even else 0,
        h01.ctypes.data if do_even else 0,
        h11.ctypes.data if do_even else 0,
        g0r.ctypes.data if do_even else 0,
        g0i.ctypes.data if do_even else 0,
        g1r.ctypes.data if do_even else 0,
        g1i.ctypes.data if do_even else 0,
        axx.ctypes.data if do_aniso else 0,
        axy.ctypes.data if do_aniso else 0,
        ayy.ctypes.data if do_aniso else 0,
        bx_r.ctypes.data if do_aniso else 0,
        bx_i.ctypes.data if do_aniso else 0,
        bx_ref.ctypes.data if do_aniso else 0,
        by_r.ctypes.data if do_aniso else 0,
        by_i.ctypes.data if do_aniso else 0,
        by_ref.ctypes.data if do_aniso else 0,
    )
    return {
        "odd_re": odd_re,
        "odd_im": odd_im,
        "h00": h00,
        "h01": h01,
        "h11": h11,
        "g0r": g0r,
        "g0i": g0i,
        "g1r": g1r,
        "g1i": g1i,
        "axx": axx,
        "axy": axy,
        "ayy": ayy,
        "bx_r": bx_r,
        "bx_i": bx_i,
        "bx_ref": bx_ref,
        "by_r": by_r,
        "by_i": by_i,
        "by_ref": by_ref,
    }


def f32_to_bf16_u16_fast(arr: np.ndarray) -> np.ndarray | None:
    """Convert contiguous float32 array to uint16 bfloat16 bits via OpenMP RNE."""
    lib = _load_lib()
    if lib is None or arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        return None
    out = np.empty(arr.shape, dtype=np.uint16)
    lib.f32_to_bf16_rne_c(arr.ctypes.data, out.ctypes.data, ctypes.c_int64(arr.size))
    return out


def f32_to_bf16_u16_into(arr: np.ndarray, out: np.ndarray) -> bool:
    """Convert contiguous float32 array into a pre-allocated uint16 buffer via OpenMP RNE."""
    lib = _load_lib()
    if lib is None or arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        return False
    if out.dtype != np.uint16 or not out.flags["C_CONTIGUOUS"] or out.size != arr.size:
        return False
    lib.f32_to_bf16_rne_c(arr.ctypes.data, out.ctypes.data, ctypes.c_int64(arr.size))
    return True


def gp_vel_grad_fast(
    k_inv: np.ndarray,
    mg_vel_x: np.ndarray,
    mg_vel_y: np.ndarray,
    xy: np.ndarray,
    lam_vel: float,
    grad_buf: np.ndarray,
) -> float | None:
    """Fused OpenMP k_inv @ mg_vel + vel_loss + grad_buf update."""
    lib = _load_lib()
    if lib is None:
        return None
    if not (
        k_inv.dtype == np.float64 and k_inv.flags["C_CONTIGUOUS"]
        and mg_vel_x.dtype == np.float64 and mg_vel_x.flags["C_CONTIGUOUS"]
        and mg_vel_y.dtype == np.float64 and mg_vel_y.flags["C_CONTIGUOUS"]
        and xy.dtype == np.float64 and xy.flags["C_CONTIGUOUS"]
        and grad_buf.dtype == np.float64 and grad_buf.flags["C_CONTIGUOUS"]
    ):
        return None
    n_part, n_frames = mg_vel_x.shape
    return float(
        lib.gp_vel_grad_c(
            k_inv.ctypes.data,
            mg_vel_x.ctypes.data,
            mg_vel_y.ctypes.data,
            xy.ctypes.data,
            int(n_part),
            int(n_frames),
            float(lam_vel),
            grad_buf.ctypes.data,
        )
    )


def ctf_defocus_trig_tables_fast(
    alpha_f: np.ndarray,
    mask_flat: np.ndarray,
    dz_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Build (c1, s1, c2, s2) float32 defocus search tables in OpenMP C."""
    lib = _load_lib()
    if lib is None:
        return None
    af = np.ascontiguousarray(alpha_f, dtype=np.float64)
    mf = np.ascontiguousarray(mask_flat, dtype=np.float32)
    dz = np.ascontiguousarray(dz_grid, dtype=np.float64)
    k_full = int(af.size)
    g_steps = int(dz.size)
    c1 = np.empty((k_full, g_steps), dtype=np.float32)
    s1 = np.empty((k_full, g_steps), dtype=np.float32)
    c2 = np.empty((k_full, g_steps), dtype=np.float32)
    s2 = np.empty((k_full, g_steps), dtype=np.float32)
    lib.ctf_defocus_trig_tables_c(
        af.ctypes.data,
        mf.ctypes.data,
        dz.ctypes.data,
        ctypes.c_int64(k_full),
        int(g_steps),
        c1.ctypes.data,
        s1.ctypes.data,
        c2.ctypes.data,
        s2.ctypes.data,
    )
    return c1, s1, c2, s2
