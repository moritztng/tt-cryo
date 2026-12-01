"""Small compiled C helpers for bit-exact host array packing in resident.py.

Compiled once on demand into ~/.cache/tt-relion/ with an atomic rename so concurrent device
servers share one .so without racing. Falls back to pure numpy if no C compiler is available.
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
#include <string.h>

void direct_operands_c(const float *xr, const float *xi, const float *w,
                       const int32_t *pix, const int32_t *dst_flat,
                       float *out, int N, int P, int n_pix, int stride) {
    memset(out, 0, (size_t)N * (size_t)stride * sizeof(float));
    if (pix == NULL) {
        for (int i = 0; i < N; i++) {
            const float *rx = xr + (size_t)i * P;
            const float *ix = xi + (size_t)i * P;
            const float *wx = w  + (size_t)i * P;
            float *o = out + (size_t)i * stride;
            for (int j = 0; j < n_pix; j++) {
                double g = sqrt((double)wx[j]);
                int d = dst_flat[j];
                o[d]      = (float)g;
                o[d + 32] = (float)(g * (double)rx[j]);
                o[d + 64] = (float)(g * (double)ix[j]);
            }
        }
    } else {
        for (int i = 0; i < N; i++) {
            const float *rx = xr + (size_t)i * P;
            const float *ix = xi + (size_t)i * P;
            const float *wx = w  + (size_t)i * P;
            float *o = out + (size_t)i * stride;
            for (int j = 0; j < n_pix; j++) {
                int p = pix[j];
                double g = sqrt((double)wx[p]);
                int d = dst_flat[j];
                o[d]      = (float)g;
                o[d + 32] = (float)(g * (double)rx[p]);
                o[d + 64] = (float)(g * (double)ix[p]);
            }
        }
    }
}

void direct_operands_rm_c(const float *xr, const float *xi, const float *w,
                          const int32_t *pix, const int32_t *dst_rm,
                          const int32_t *pad_rm, int n_pad_pix,
                          float *out, int N, int N_pad, int P, int n_pix, int NC) {
    const size_t pstride = (size_t)NC * 3072;
    if (pix == NULL) {
        for (int i = 0; i < N; i++) {
            const float *rx = xr + (size_t)i * P;
            const float *ix = xi + (size_t)i * P;
            const float *wx = w  + (size_t)i * P;
            float *o = out + (size_t)i * pstride;
            for (int c = 0; c < NC; c++) {
                int j0 = c * 1024;
                int rem = P - j0;
                int cnt = rem > 1024 ? 1024 : (rem > 0 ? rem : 0);
                float *og  = o + (size_t)c * 3072;
                float *or_ = og + 1024;
                float *oi_ = og + 2048;
                for (int l = 0; l < cnt; l++) {
                    double g = sqrt((double)wx[j0 + l]);
                    og[l]  = (float)g;
                    or_[l] = (float)(g * (double)rx[j0 + l]);
                    oi_[l] = (float)(g * (double)ix[j0 + l]);
                }
                if (cnt < 1024) {
                    size_t z = (size_t)(1024 - cnt) * sizeof(float);
                    memset(og  + cnt, 0, z);
                    memset(or_ + cnt, 0, z);
                    memset(oi_ + cnt, 0, z);
                }
            }
        }
        if (N_pad > N) {
            memset(out + (size_t)N * pstride, 0, (size_t)(N_pad - N) * pstride * sizeof(float));
        }
    } else {
        if (pad_rm == NULL) {
            memset(out, 0, (size_t)N_pad * pstride * sizeof(float));
        }
        for (int i = 0; i < N; i++) {
            const float *rx = xr + (size_t)i * P;
            const float *ix = xi + (size_t)i * P;
            const float *wx = w  + (size_t)i * P;
            float *o = out + (size_t)i * pstride;
            for (int j = 0; j < n_pix; j++) {
                int p = pix[j];
                double g = sqrt((double)wx[p]);
                int d = dst_rm[j];
                o[d]        = (float)g;
                o[d + 1024] = (float)(g * (double)rx[p]);
                o[d + 2048] = (float)(g * (double)ix[p]);
            }
            if (pad_rm != NULL) {
                for (int j = 0; j < n_pad_pix; j++) {
                    int d = pad_rm[j];
                    o[d]        = 0.0f;
                    o[d + 1024] = 0.0f;
                    o[d + 2048] = 0.0f;
                }
            }
        }
        if (pad_rm != NULL && N_pad > N) {
            memset(out + (size_t)N * pstride, 0, (size_t)(N_pad - N) * pstride * sizeof(float));
        }
    }
}

int unpack_shells_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                    const int64_t *nt, int n_img, int sp, int S, int s0,
                    double *v_out, float *d2_out, const int64_t *d2_off,
                    double *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const size_t sp2 = (size_t)sp * 2;
    size_t o_global = 0;
    double *rp_seq = rows_out;
    float *dp_seq = d2_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        double *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : NULL) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            double *rp = rp_part ? rp_part + (o * nii + s0) * S : rp_seq;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp2;
                if (p32[sp2 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                const uint64_t *p64 = (const uint64_t *)p32;
                if (need_val) {
                    uint64_t tot = 0;
                    for (int s = 0; s < sp; s++) tot += p64[s];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    for (int s = 0; s < S; s++) rp[s] = (double)p64[s] * scale;
                    rp += S;
                }
            }
            if (!rp_part && rp_seq) rp_seq = rp;
        }
        if (dp_seq != NULL && d2_off == NULL) dp_seq += (size_t)nti * (size_t)oi;
    }
    return 0;
}

int unpack_shells_f32_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *ni,
                        const int64_t *nt, int n_img, int sp, int S, int s0,
                        double *v_out, float *d2_out, const int64_t *d2_off,
                        double *rows_out, const int64_t *row_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const size_t sp1 = (size_t)sp;
    size_t o_global = 0;
    float *dp_seq = d2_out;
    double *rp_seq = rows_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nii = ni[i];
        const int64_t nti = nt ? nt[i] : 0;
        int64_t k_row = nii - s0;
        if (k_row > n_img) k_row = n_img;
        if (k_row < 0) k_row = 0;
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_out ? (d2_off ? d2_out + d2_off[i] : dp_seq) : NULL;
        double *rp_part = rows_out ? (row_off ? rows_out + row_off[i] : NULL) : NULL;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            double *rp = rp_part ? rp_part + (o * nii + s0) * S : rp_seq;
            int64_t k_lim = k_row > k_d2 ? k_row : k_d2;
            if (v_out != NULL) k_lim = n_img;
            for (int t = 0; t < k_lim; t++) {
                const uint32_t *p32 = u32 + (o_global * (size_t)n_img + (size_t)t) * sp1;
                if (p32[sp1 - 1] != 0) return -1;
                const int need_val = (v_out != NULL) || (dp != NULL && t < k_d2);
                const int need_row = (rp != NULL && t < k_row);
                if (!need_val && !need_row) continue;
                if (need_val) {
                    uint64_t tot = ((uint64_t)p32[sp1 - 2] << 32) | (uint64_t)p32[sp1 - 3];
                    double val = (double)tot * scale;
                    if (v_out != NULL) v_out[o_global * (size_t)n_img + (size_t)t] = val;
                    if (dp != NULL && t < k_d2) dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)val;
                }
                if (need_row) {
                    const float *pf = (const float *)p32;
                    for (int s = 0; s < S; s++) rp[s] = (double)pf[s];
                    rp += S;
                }
            }
            if (!rp_part && rp_seq) rp_seq = rp;
        }
        if (dp_seq != NULL && d2_off == NULL) dp_seq += (size_t)nti * (size_t)oi;
    }
    return 0;
}

int unpack_fold_c(const uint32_t *u32, int n_part, const int64_t *on, const int64_t *nt,
                  int NG, int T, int s0, float *d2_out, const int64_t *d2_off) {
    const double scale = 9.094947017729282e-13;  /* 2^-40 exact */
    const int64_t n_img = (int64_t)NG * (int64_t)T;
    size_t o_global = 0;
    float *dp_seq = d2_out;
    for (int i = 0; i < n_part; i++) {
        const int64_t oi = on[i];
        const int64_t nti = nt[i];
        int64_t k_d2 = nti - s0;
        if (k_d2 > n_img) k_d2 = n_img;
        if (k_d2 < 0) k_d2 = 0;
        float *dp = d2_off ? d2_out + d2_off[i] : dp_seq;
        for (int64_t o = 0; o < oi; o++, o_global++) {
            const uint32_t *base = u32 + o_global * (size_t)NG * 64;
            for (int g = 0; g < NG; g++) {
                if (base[(size_t)g * 64 + 63] != 0) return -1;
            }
            for (int64_t t = 0; t < k_d2; t++) {
                int g = (int)(t / T);
                int lt = (int)(t - (int64_t)g * T);
                const uint32_t *p = base + (size_t)g * 64;
                uint64_t val = ((uint64_t)p[2 * lt + 1] << 32) | (uint64_t)p[2 * lt];
                dp[(size_t)(s0 + t) * (size_t)oi + (size_t)o] = (float)((double)val * scale);
            }
        }
        if (d2_off == NULL) dp_seq += (size_t)nti * (size_t)oi;
    }
    return 0;
}

int64_t cand_unpack_raw_c(const uint32_t *o, int stride, const int64_t *cnt,
                          int nslots, int64_t *idx_out, float *val_out) {
    int64_t pos = 0;
    for (int j = 0; j < nslots; j++) {
        int64_t c = cnt[j];
        if (c <= 0) continue;
        const uint32_t *row = o + (size_t)j * (size_t)stride;
        for (int64_t k = 0; k < c; k++) {
            idx_out[pos] = (int64_t)row[2 * k];
            uint32_t vb = row[2 * k + 1];
            float vf;
            memcpy(&vf, &vb, sizeof(float));
            val_out[pos] = vf;
            pos++;
        }
    }
    return pos;
}

int64_t cand_unpack_chunk_c(const uint32_t *o, int stride, const int64_t *cnt,
                            int nslots, uint32_t O, int32_t o0, const int64_t *row_of,
                            int32_t *rr_out, int32_t *oo_out, float *vv_out) {
    int64_t pos = 0;
    for (int j = 0; j < nslots; j++) {
        int64_t c = cnt[j];
        if (c <= 0) continue;
        const uint32_t *row = o + (size_t)j * (size_t)stride;
        for (int64_t k = 0; k < c; k++) {
            uint32_t idx = row[2 * k];
            uint32_t r_ = idx / O;
            uint32_t c_ = idx - r_ * O;
            rr_out[pos] = (int32_t)row_of[r_];
            oo_out[pos] = (int32_t)c_ + o0;
            uint32_t vb = row[2 * k + 1];
            float vf;
            memcpy(&vf, &vb, sizeof(float));
            vv_out[pos] = vf;
            pos++;
        }
    }
    return pos;
}

static void _sort_row_oo(int32_t *oo, float *dl, int64_t n) {
    if (n <= 32) {
        for (int64_t i = 1; i < n; i++) {
            int32_t ko = oo[i];
            float kd = dl[i];
            int64_t j = i - 1;
            while (j >= 0 && oo[j] > ko) {
                oo[j + 1] = oo[j];
                dl[j + 1] = dl[j];
                j--;
            }
            oo[j + 1] = ko;
            dl[j + 1] = kd;
        }
        return;
    }
    /* Heap sort in-place: O(n log n) worst-case, zero malloc */
    for (int64_t start = n / 2 - 1; start >= 0; start--) {
        int64_t root = start;
        while (2 * root + 1 < n) {
            int64_t ch = 2 * root + 1;
            if (ch + 1 < n && oo[ch] < oo[ch + 1]) ch++;
            if (oo[root] < oo[ch]) {
                int32_t to = oo[root]; oo[root] = oo[ch]; oo[ch] = to;
                float td = dl[root]; dl[root] = dl[ch]; dl[ch] = td;
                root = ch;
            } else break;
        }
    }
    for (int64_t end = n - 1; end > 0; end--) {
        int32_t to = oo[0]; oo[0] = oo[end]; oo[end] = to;
        float td = dl[0]; dl[0] = dl[end]; dl[end] = td;
        int64_t root = 0;
        while (2 * root + 1 < end) {
            int64_t ch = 2 * root + 1;
            if (ch + 1 < end && oo[ch] < oo[ch + 1]) ch++;
            if (oo[root] < oo[ch]) {
                to = oo[root]; oo[root] = oo[ch]; oo[ch] = to;
                td = dl[root]; dl[root] = dl[ch]; dl[ch] = td;
                root = ch;
            } else break;
        }
    }
}

int64_t window_cut_c(int n_chunks, const uintptr_t *rr_ptrs, const uintptr_t *oo_ptrs,
                     const uintptr_t *vv_ptrs, const int64_t *lens,
                     const double *plt, double window, const int64_t *pn,
                     int N, int R,
                     int32_t *out_r, int32_t *out_o, float *out_dl, double *best_out) {
    for (int i = 0; i < N; i++) best_out[i] = INFINITY;
    for (int ch = 0; ch < n_chunks; ch++) {
        const int32_t *rr = (const int32_t *)rr_ptrs[ch];
        const float *vv = (const float *)vv_ptrs[ch];
        int64_t len = lens[ch];
        for (int64_t i = 0; i < len; i++) {
            int32_t r = rr[i];
            if (r < 0 || r >= R) return -1;
            double v = 2.0 * (double)vv[i] + plt[r];
            int64_t p = pn[r];
            if (v < best_out[p]) best_out[p] = v;
        }
    }
    for (int i = 0; i < N; i++) {
        if (!isfinite(best_out[i])) return -2;
    }
    int64_t *row_cnt = (int64_t *)calloc((size_t)R, sizeof(int64_t));
    int64_t *row_off = (int64_t *)malloc((size_t)(R + 1) * sizeof(int64_t));
    int32_t *last_o = (int32_t *)malloc((size_t)R * sizeof(int32_t));
    uint8_t *unsorted = (uint8_t *)calloc((size_t)R, sizeof(uint8_t));
    if (!row_cnt || !row_off || !last_o || !unsorted) {
        free(row_cnt); free(row_off); free(last_o); free(unsorted);
        return -3;
    }
    for (int r = 0; r < R; r++) last_o[r] = -1;
    int any_unsorted = 0;
    for (int ch = 0; ch < n_chunks; ch++) {
        const int32_t *rr = (const int32_t *)rr_ptrs[ch];
        const int32_t *oo = (const int32_t *)oo_ptrs[ch];
        const float *vv = (const float *)vv_ptrs[ch];
        int64_t len = lens[ch];
        for (int64_t i = 0; i < len; i++) {
            int32_t r = rr[i];
            double dl = (2.0 * (double)vv[i] + plt[r]) - best_out[pn[r]];
            if (dl < window) {
                row_cnt[r]++;
                int32_t o = oo[i];
                if (o < last_o[r]) { unsorted[r] = 1; any_unsorted = 1; }
                last_o[r] = o;
            }
        }
    }
    int64_t total = 0;
    for (int r = 0; r < R; r++) {
        row_off[r] = total;
        total += row_cnt[r];
        row_cnt[r] = row_off[r];  /* reuse as write cursor */
    }
    row_off[R] = total;
    for (int ch = 0; ch < n_chunks; ch++) {
        const int32_t *rr = (const int32_t *)rr_ptrs[ch];
        const int32_t *oo = (const int32_t *)oo_ptrs[ch];
        const float *vv = (const float *)vv_ptrs[ch];
        int64_t len = lens[ch];
        for (int64_t i = 0; i < len; i++) {
            int32_t r = rr[i];
            double dl = (2.0 * (double)vv[i] + plt[r]) - best_out[pn[r]];
            if (dl < window) {
                int64_t pos = row_cnt[r]++;
                out_r[pos] = r;
                out_o[pos] = oo[i];
                out_dl[pos] = (float)dl;
            }
        }
    }
    if (any_unsorted) {
        for (int r = 0; r < R; r++) {
            if (unsorted[r]) {
                int64_t a = row_off[r], b = row_off[r + 1];
                if (b - a > 1) _sort_row_oo(out_o + a, out_dl + a, b - a);
            }
        }
    }
    free(row_cnt); free(row_off); free(last_o); free(unsorted);
    return total;
}
"""

_LIB = None
_TRIED = False


def _load_lib():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("TT_RELION_FAST_OPS", "1") in ("0", ""):
        return None
    h = hashlib.sha256(_C_SRC.encode()).hexdigest()[:12]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "tt-relion")
    so = os.path.join(cache, f"fast_ops_{h}.so")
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
                        ["cc", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC", tmp_c, "-lm", "-o", tmp_so],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except subprocess.CalledProcessError:
                    subprocess.check_call(
                        ["cc", "-O3", "-ffp-contract=off", "-shared", "-fPIC", tmp_c, "-lm", "-o", tmp_so],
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
        lib.direct_operands_c.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
        lib.direct_operands_c.restype = None
        lib.direct_operands_rm_c.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p] + [ctypes.c_int] * 5
        lib.direct_operands_rm_c.restype = None
        lib.unpack_shells_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.unpack_shells_c.restype = ctypes.c_int
        lib.unpack_shells_f32_c.argtypes = lib.unpack_shells_c.argtypes
        lib.unpack_shells_f32_c.restype = ctypes.c_int
        lib.unpack_fold_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.unpack_fold_c.restype = ctypes.c_int
        lib.cand_unpack_raw_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.cand_unpack_raw_c.restype = ctypes.c_int64
        lib.cand_unpack_chunk_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.cand_unpack_chunk_c.restype = ctypes.c_int64
        lib.window_cut_c.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.window_cut_c.restype = ctypes.c_int64
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


_r, _c = np.divmod(np.arange(1024).reshape(32, 32), 32)
_FACE = ((_r // 16) * 2 + _c // 16) * 256 + (_r % 16) * 16 + _c % 16
_INV_FACE = np.empty(1024, dtype=np.int32)
_INV_FACE[_FACE.ravel()] = np.arange(1024, dtype=np.int32)


def slot_to_dst_flat(slot: np.ndarray) -> np.ndarray:
    """Flat index in [NC, 32, 96] (channel 0) for each slot = ch*1024 + lane."""
    s = np.asarray(slot, dtype=np.int32)
    pos = _INV_FACE[s & 1023]
    return (((s >> 10) * 32 + (pos >> 5)) * 96 + (pos & 31)).astype(np.int32)


def direct_operands_fast(xr, xi, w, NC, dst_flat, pix=None):
    """Bit-exact [N, NC, 32, 96] fp32 (g, g*xr, g*xi) in tile face layout, or None if C helper unavailable."""
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    N, P = xr_c.shape
    out = np.empty((N, NC, 32, 96), dtype=np.float32)
    pix_ptr = None if pix is None else pix.ctypes.data
    lib.direct_operands_c(
        xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data,
        pix_ptr, dst_flat.ctypes.data, out.ctypes.data,
        N, P, len(dst_flat), NC * 32 * 96,
    )
    return out


def slot_to_dst_rm(slot: np.ndarray) -> np.ndarray:
    """Flat index in [NC, 3, 1024] (channel 0) for each slot = ch*1024 + lane (linear tile-face order)."""
    s = np.asarray(slot, dtype=np.int32)
    return ((s >> 10) * 3072 + (s & 1023)).astype(np.int32)


def direct_operands_rm_fast(xr, xi, w, NC, dst_rm=None, pix=None, n_pad=0, pad_rm=None, out=None):
    """Bit-exact [N_pad, NC, 3, 1024] fp32 (g, g*xr, g*xi) in linear tile-face order for ROW_MAJOR upload."""
    lib = _load_lib()
    if lib is None:
        return None
    xr_c = np.ascontiguousarray(xr, dtype=np.float32)
    xi_c = np.ascontiguousarray(xi, dtype=np.float32)
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    N, P = xr_c.shape
    N_pad = max(N, int(n_pad))
    need = N_pad * NC * 3072
    if out is not None and out.dtype == np.float32 and out.flags.c_contiguous and out.size >= need:
        out_arr = out.ravel()[:need].reshape(N_pad, NC, 3, 1024)
    else:
        out_arr = np.empty((N_pad, NC, 3, 1024), dtype=np.float32)
    pix_ptr = None if pix is None else pix.ctypes.data
    dst_ptr = None if dst_rm is None else dst_rm.ctypes.data
    pad_ptr = None if pad_rm is None else pad_rm.ctypes.data
    n_pad_pix = 0 if pad_rm is None else len(pad_rm)
    n_pix = 0 if dst_rm is None else len(dst_rm)
    lib.direct_operands_rm_c(
        xr_c.ctypes.data, xi_c.ctypes.data, w_c.ctypes.data,
        pix_ptr, dst_ptr, pad_ptr, n_pad_pix, out_arr.ctypes.data,
        N, N_pad, P, n_pix, NC,
    )
    return out_arr


def unpack_shells_fast(u32, on, ni, n_img, sp, S, rows_out=None, nt=None, d2_out=None,
                       s0=0, d2_off=None, row_off=None, f32=False):
    """Unpack writer FOLD=2 (or FOLD=3 when f32=True) uint32 -> v [sum(on), n_img] (or True if d2_out filled).

    Supports multi-shot (s0 >= 0, per-particle d2_off / row_off) so direct shm writes work even when
    ni.max() > NG * T or len(sel) < N. Returns None if C helper unavailable.
    """
    lib = _load_lib()
    if lib is None:
        return None
    u_c = np.ascontiguousarray(u32, dtype=np.uint32)
    on_c = np.ascontiguousarray(on, dtype=np.int64)
    ni_c = np.ascontiguousarray(ni, dtype=np.int64)
    nt_c = None if nt is None else np.ascontiguousarray(nt, dtype=np.int64)
    do_c = None if d2_off is None else np.ascontiguousarray(d2_off, dtype=np.int64)
    ro_c = None if row_off is None else np.ascontiguousarray(row_off, dtype=np.int64)
    tot_o = int(on_c.sum())
    v = None if (d2_out is not None and nt_c is not None) else np.empty((tot_o, n_img), dtype=np.float64)
    v_ptr = 0 if v is None else v.ctypes.data
    d_ptr = 0 if (d2_out is None or nt_c is None) else d2_out.ctypes.data
    do_ptr = 0 if (do_c is None or d_ptr == 0) else do_c.ctypes.data
    nt_ptr = 0 if nt_c is None else nt_c.ctypes.data
    r_ptr = 0 if rows_out is None else rows_out.ctypes.data
    ro_ptr = 0 if (ro_c is None or r_ptr == 0) else ro_c.ctypes.data
    fn = lib.unpack_shells_f32_c if f32 else lib.unpack_shells_c
    rc = fn(
        u_c.ctypes.data, len(on_c), on_c.ctypes.data, ni_c.ctypes.data,
        nt_ptr, int(n_img), int(sp), int(S), int(s0),
        v_ptr, d_ptr, do_ptr, r_ptr, ro_ptr,
    )
    assert rc == 0, "a lane sum outside the range of the chip's fold"
    return True if v is None else v


def unpack_fold_fast(u32, on, nt, NG, T, d2_out, s0=0, d2_off=None):
    """Unpack writer FOLD=1 uint32 [sum(on), NG, 64] directly into transposed [nt_i, on_i] float32 d2_out."""
    lib = _load_lib()
    if lib is None:
        return False
    u_c = np.ascontiguousarray(u32, dtype=np.uint32)
    on_c = np.ascontiguousarray(on, dtype=np.int64)
    nt_c = np.ascontiguousarray(nt, dtype=np.int64)
    do_c = None if d2_off is None else np.ascontiguousarray(d2_off, dtype=np.int64)
    do_ptr = 0 if do_c is None else do_c.ctypes.data
    rc = lib.unpack_fold_c(
        u_c.ctypes.data, len(on_c), on_c.ctypes.data, nt_c.ctypes.data,
        int(NG), int(T), int(s0), d2_out.ctypes.data, do_ptr,
    )
    assert rc == 0, "a lane sum outside the range of the chip's fold"
    return True


def cand_unpack_raw_fast(o, cnt):
    """Unpack cand_compact OUT [nslots, stride] uint32 using cnt [nslots] int64 -> (idx int64, val float32)."""
    lib = _load_lib()
    if lib is None:
        return None
    o_c = np.ascontiguousarray(o.view(np.uint32))
    cnt_c = np.ascontiguousarray(cnt, dtype=np.int64)
    total = int(cnt_c.sum())
    idx = np.empty(total, dtype=np.int64)
    val = np.empty(total, dtype=np.float32)
    if total > 0:
        lib.cand_unpack_raw_c(
            o_c.ctypes.data, int(o_c.shape[1]), cnt_c.ctypes.data, int(len(cnt_c)),
            idx.ctypes.data, val.ctypes.data,
        )
    return idx, val


def cand_unpack_chunk_fast(o, cnt, O, o0, row_of):
    """Unpack cand_compact OUT directly into (rr int32, oo int32, vv float32) without int64 idx or divmod."""
    lib = _load_lib()
    if lib is None:
        return None
    o_c = np.ascontiguousarray(o.view(np.uint32))
    cnt_c = np.ascontiguousarray(cnt, dtype=np.int64)
    row_c = np.ascontiguousarray(row_of, dtype=np.int64)
    total = int(cnt_c.sum())
    rr = np.empty(total, dtype=np.int32)
    oo = np.empty(total, dtype=np.int32)
    vv = np.empty(total, dtype=np.float32)
    if total > 0:
        lib.cand_unpack_chunk_c(
            o_c.ctypes.data, int(o_c.shape[1]), cnt_c.ctypes.data, int(len(cnt_c)),
            int(O), int(o0), row_c.ctypes.data,
            rr.ctypes.data, oo.ctypes.data, vv.ctypes.data,
        )
    return rr, oo, vv


def cand_window_cut_fast(rr_list, oo_list, vv_list, plt, window, pn, N):
    """Bit-exact C candidate window cut + O(M+R) counting sort by (r, o); returns None if C unavailable."""
    lib = _load_lib()
    if lib is None or not rr_list:
        return None
    rr_arrs = [np.ascontiguousarray(a, dtype=np.int32) for a in rr_list]
    oo_arrs = [np.ascontiguousarray(a, dtype=np.int32) for a in oo_list]
    vv_arrs = [np.ascontiguousarray(a, dtype=np.float32) for a in vv_list]
    plt_c = np.ascontiguousarray(plt, dtype=np.float64)
    pn_c = np.ascontiguousarray(pn, dtype=np.int64)
    n_ch = len(rr_arrs)
    rr_ptrs = np.array([a.ctypes.data for a in rr_arrs], dtype=np.uintp)
    oo_ptrs = np.array([a.ctypes.data for a in oo_arrs], dtype=np.uintp)
    vv_ptrs = np.array([a.ctypes.data for a in vv_arrs], dtype=np.uintp)
    lens = np.array([len(a) for a in rr_arrs], dtype=np.int64)
    total_in = int(lens.sum())
    out_r = np.empty(total_in, dtype=np.int32)
    out_o = np.empty(total_in, dtype=np.int32)
    out_dl = np.empty(total_in, dtype=np.float32)
    best = np.empty(int(N), dtype=np.float64)
    k = lib.window_cut_c(
        n_ch, rr_ptrs.ctypes.data, oo_ptrs.ctypes.data, vv_ptrs.ctypes.data, lens.ctypes.data,
        plt_c.ctypes.data, float(window), pn_c.ctypes.data, int(N), len(pn_c),
        out_r.ctypes.data, out_o.ctypes.data, out_dl.ctypes.data, best.ctypes.data,
    )
    if k == -1:
        raise AssertionError("negative row index in candidate window cut")
    if k == -2:
        raise AssertionError("a particle's window missed its own best sample")
    if k < 0:
        return None
    return out_r[:k], out_o[:k], out_dl[:k], best

