"""Native Thermo Fisher Falcon 4 / 4i EER (Electron Event Representation) reader.

Decodes Classic TIFF (v42) and BigTIFF (v43) EER files (compression codes 65000,
65001, and 65002) into grouped float32 movie stacks with optional fused gain
correction. Uses a small pthread-parallel C helper compiled once on demand into
``~/.cache/tt-microscopy/`` (with atomic rename) and falls back to pure Python
if no C compiler is available.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .mrc import read_mrc

EER_COMPRESSION_8BIT = 65000
EER_COMPRESSION_7BIT = 65001
EER_COMPRESSION_VARBIT = 65002
_EER_COMPRESSIONS = frozenset(
    (EER_COMPRESSION_8BIT, EER_COMPRESSION_7BIT, EER_COMPRESSION_VARBIT)
)

# TIFF field type -> (struct format char, byte size)
_TIFF_TYPES: dict[int, tuple[str, int]] = {
    1: ("B", 1),   # BYTE
    2: ("c", 1),   # ASCII
    3: ("H", 2),   # SHORT
    4: ("I", 4),   # LONG
    5: ("II", 8),  # RATIONAL
    6: ("b", 1),   # SBYTE
    7: ("B", 1),   # UNDEFINED
    8: ("h", 2),   # SSHORT
    9: ("i", 4),   # SLONG
    10: ("ii", 8), # SRATIONAL
    11: ("f", 4),  # FLOAT
    12: ("d", 8),  # DOUBLE
    16: ("Q", 8),  # LONG8 (BigTIFF)
    17: ("q", 8),  # SLONG8 (BigTIFF)
    18: ("Q", 8),  # IFD8 (BigTIFF)
}


@dataclass(frozen=True)
class EerHeader:
    """Metadata parsed from a Thermo Fisher EER TIFF/BigTIFF container."""

    width: int
    height: int
    n_raw_frames: int
    compression: int
    rle_bits: int
    horz_sub_bits: int
    vert_sub_bits: int
    eer_grouping: int = 1
    n_grouped_frames: int = 0


@dataclass(frozen=True)
class _EerFrameDesc:
    width: int
    height: int
    compression: int
    rle_bits: int
    horz_sub_bits: int
    vert_sub_bits: int
    strip_offsets: tuple[int, ...]
    strip_lengths: tuple[int, ...]


def _read_tag_ints(
    buf: memoryview,
    endian: str,
    dtype_id: int,
    count: int,
    val_off_bytes: bytes,
    inline_max: int,
) -> tuple[int, ...]:
    if dtype_id not in _TIFF_TYPES or count <= 0:
        return ()
    fmt_ch, elem_size = _TIFF_TYPES[dtype_id]
    if fmt_ch in ("c", "f", "d", "II", "ii"):
        return ()
    total_bytes = count * elem_size
    if total_bytes <= inline_max:
        src = val_off_bytes
        offset = 0
    else:
        off_fmt = f"{endian}Q" if inline_max == 8 else f"{endian}I"
        offset = struct.unpack(off_fmt, val_off_bytes)[0]
        src = buf
    return struct.unpack_from(f"{endian}{count}{fmt_ch}", src, offset)


def _parse_tiff_ifds(buf: memoryview) -> list[dict[int, tuple[int, ...]]]:
    """Parse all IFDs from a Classic TIFF or BigTIFF buffer."""
    if len(buf) < 8:
        raise ValueError("File too small to be a TIFF/EER container")
    byte_order = bytes(buf[0:2])
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        raise ValueError(f"Invalid TIFF byte order marker: {byte_order!r}")

    version = struct.unpack_from(f"{endian}H", buf, 2)[0]
    if version == 42:
        bigtiff = False
        ifd_offset = struct.unpack_from(f"{endian}I", buf, 4)[0]
    elif version == 43:
        bigtiff = True
        offset_size = struct.unpack_from(f"{endian}H", buf, 4)[0]
        if offset_size != 8:
            raise ValueError(f"Unsupported BigTIFF offset size: {offset_size}")
        ifd_offset = struct.unpack_from(f"{endian}Q", buf, 8)[0]
    else:
        raise ValueError(f"Unsupported TIFF version: {version}")

    ifds: list[dict[int, tuple[int, ...]]] = []
    seen: set[int] = set()
    wanted_tags = {256, 257, 258, 259, 273, 277, 278, 279, 339, 65007, 65008, 65009}

    while ifd_offset != 0:
        if ifd_offset in seen or ifd_offset >= len(buf):
            break
        seen.add(ifd_offset)
        tags: dict[int, tuple[int, ...]] = {}
        if not bigtiff:
            n_entries = struct.unpack_from(f"{endian}H", buf, ifd_offset)[0]
            pos = ifd_offset + 2
            for _ in range(n_entries):
                tag, dtype_id, count = struct.unpack_from(f"{endian}HHI", buf, pos)
                if tag in wanted_tags:
                    val_bytes = bytes(buf[pos + 8 : pos + 12])
                    tags[tag] = _read_tag_ints(buf, endian, dtype_id, count, val_bytes, 4)
                pos += 12
            ifd_offset = struct.unpack_from(f"{endian}I", buf, pos)[0]
        else:
            n_entries = struct.unpack_from(f"{endian}Q", buf, ifd_offset)[0]
            pos = ifd_offset + 8
            for _ in range(n_entries):
                tag, dtype_id, count = struct.unpack_from(f"{endian}HHQ", buf, pos)
                if tag in wanted_tags:
                    val_bytes = bytes(buf[pos + 12 : pos + 20])
                    tags[tag] = _read_tag_ints(buf, endian, dtype_id, count, val_bytes, 8)
                pos += 20
            ifd_offset = struct.unpack_from(f"{endian}Q", buf, pos)[0]
        ifds.append(tags)

    return ifds


def _extract_eer_frames(buf: memoryview) -> list[_EerFrameDesc]:
    ifds = _parse_tiff_ifds(buf)
    frames: list[_EerFrameDesc] = []
    for tags in ifds:
        comp = tags.get(259, (1,))[0]
        if comp not in _EER_COMPRESSIONS:
            continue
        w = tags.get(256, (0,))[0]
        h = tags.get(257, (0,))[0]
        offs = tags.get(273, ())
        lens = tags.get(279, ())
        if w <= 0 or h <= 0 or not offs or len(offs) != len(lens):
            continue
        if comp == EER_COMPRESSION_8BIT:
            rle_bits, h_sub, v_sub = 8, 2, 2
        elif comp == EER_COMPRESSION_7BIT:
            rle_bits, h_sub, v_sub = 7, 2, 2
        else:
            rle_bits = tags.get(65007, (7,))[0]
            h_sub = tags.get(65008, (2,))[0]
            v_sub = tags.get(65009, (2,))[0]
        frames.append(
            _EerFrameDesc(
                width=w,
                height=h,
                compression=comp,
                rle_bits=rle_bits,
                horz_sub_bits=h_sub,
                vert_sub_bits=v_sub,
                strip_offsets=offs,
                strip_lengths=lens,
            )
        )
    if not frames:
        raise ValueError("No EER electron-event frames found in TIFF container")
    return frames


def read_eer_header(path: str | Path) -> EerHeader:
    """Read EER container metadata without decoding pixel events."""
    raw = Path(path).read_bytes()
    frames = _extract_eer_frames(memoryview(raw))
    f0 = frames[0]
    return EerHeader(
        width=f0.width,
        height=f0.height,
        n_raw_frames=len(frames),
        compression=f0.compression,
        rle_bits=f0.rle_bits,
        horz_sub_bits=f0.horz_sub_bits,
        vert_sub_bits=f0.vert_sub_bits,
        eer_grouping=1,
        n_grouped_frames=len(frames),
    )


def _read_uncompressed_tiff_2d(path: str | Path) -> np.ndarray:
    """Read an uncompressed 2D TIFF/gain file (float32, uint16, or int16)."""
    raw = Path(path).read_bytes()
    buf = memoryview(raw)
    endian = "<" if bytes(buf[0:2]) == b"II" else ">"
    ifds = _parse_tiff_ifds(buf)
    if not ifds:
        raise ValueError(f"No IFDs in TIFF gain file: {path}")
    tags = ifds[0]
    comp = tags.get(259, (1,))[0]
    if comp != 1:
        raise ValueError(f"Compressed TIFF gain file (compression={comp}) not supported: {path}")
    w = tags[256][0]
    h = tags[257][0]
    bps = tags.get(258, (32,))[0]
    sample_fmt = tags.get(339, (3 if bps == 32 else 1,))[0]
    offs = tags[273]
    lens = tags[279]

    if sample_fmt == 3 and bps == 32:
        dt = np.dtype(f"{endian}f4")
    elif sample_fmt == 3 and bps == 64:
        dt = np.dtype(f"{endian}f8")
    elif sample_fmt == 1 and bps == 16:
        dt = np.dtype(f"{endian}u2")
    elif sample_fmt == 2 and bps == 16:
        dt = np.dtype(f"{endian}i2")
    elif sample_fmt == 1 and bps == 32:
        dt = np.dtype(f"{endian}u4")
    else:
        raise ValueError(f"Unsupported TIFF gain format bps={bps} sample_fmt={sample_fmt} in {path}")

    if len(offs) == 1:
        payload = buf[offs[0] : offs[0] + lens[0]]
    else:
        payload = b"".join(bytes(buf[o : o + n]) for o, n in zip(offs, lens))
    arr = np.frombuffer(payload, dtype=dt, count=h * w).reshape((h, w))
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_gain_ref(
    gain_path: str | Path,
    *,
    target_shape: tuple[int, int] | None = None,
    invert: bool = False,
    normalize: bool = True,
) -> np.ndarray:
    """Load an MRC or TIFF/``.gain`` reference image as contiguous float32.

    If ``target_shape`` is an exact integer factor smaller than the gain image
    (e.g. an 8192x8192 Falcon 4 super-res gain reference applied to 4096x4096
    physical pixels), it is block-averaged down to ``target_shape`` (propagating
    any zero-masked defective pixels).
    If ``invert=True`` (Thermo Fisher Falcon 4 EER convention), returns the
    inverted gain multiplier (normalized to median 1.0 when ``normalize=True``)
    and masks defective pixels (``gain <= 0`` or ``< 0.05 * median``) to ``0``.
    """
    gp = Path(gain_path)
    suf = gp.suffix.lower()
    if suf in (".mrc", ".mrcs"):
        arr, _ = read_mrc(gp)
        if arr.ndim == 3:
            arr = arr[0]
        gain = np.ascontiguousarray(arr, dtype=np.float32)
    elif suf in (".gain", ".tif", ".tiff"):
        gain = _read_uncompressed_tiff_2d(gp)
    else:
        # Try MRC first, fall back to TIFF
        try:
            arr, _ = read_mrc(gp)
            gain = np.ascontiguousarray(arr[0] if arr.ndim == 3 else arr, dtype=np.float32)
        except Exception:
            gain = _read_uncompressed_tiff_2d(gp)

    if target_shape is not None and gain.shape != target_shape:
        th, tw = target_shape
        gh, gw = gain.shape
        if gh % th == 0 and gw % tw == 0:
            fy, fx = gh // th, gw // tw
            blocks = gain.reshape(th, fy, tw, fx)
            zero_mask = (blocks <= 0.0).any(axis=(1, 3))
            gain = blocks.mean(axis=(1, 3), dtype=np.float32)
            if invert:
                gain[zero_mask] = 0.0
        else:
            raise ValueError(
                f"Gain reference shape {gain.shape} is incompatible with target {target_shape}"
            )

    if invert:
        out = np.zeros_like(gain, dtype=np.float32)
        pos = gain > 0.0
        if np.any(pos):
            med = float(np.median(gain[pos]))
            valid = gain >= (0.05 * med)
            scale = med if normalize else 1.0
            out[valid] = scale / gain[valid]
        return np.ascontiguousarray(out, dtype=np.float32)
    return np.ascontiguousarray(gain, dtype=np.float32)


# ---------------------------------------------------------------------------
# Compiled pthread C decoder (with pure-Python fallback)
# ---------------------------------------------------------------------------

_C_SRC = r"""
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *buf;
    size_t buf_len;
    const uint64_t *strip_offsets;
    const uint64_t *strip_lengths;
    const int32_t *frame_strip_start;
    int n_groups;
    int eer_grouping;
    size_t n_pix;
    int rle_bits;
    int sub_bits;
    const float *gain_mult;
    float *out;
    int tid;
    int n_threads;
} eer_worker_arg_t;

static inline void decode_one_raw_frame(
    const uint8_t *data,
    size_t len,
    size_t n_pix,
    int rle_bits,
    int sub_bits,
    float *out_g
) {
    const uint32_t max_rle = (1u << rle_bits) - 1u;
    const uint32_t rle_mask = max_rle;
    const int total_bits = rle_bits + sub_bits;
    size_t pos = 0;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const uint8_t *p = data;
    const uint8_t *end = data + len;

    while (pos < n_pix) {
        if (bitcnt < total_bits) {
            if (p + 4 <= end) {
                uint32_t word;
                memcpy(&word, p, 4);
                bitbuf |= ((uint64_t)word) << bitcnt;
                p += 4;
                bitcnt += 32;
            } else {
                while (p < end && bitcnt <= 56) {
                    bitbuf |= ((uint64_t)(*p++)) << bitcnt;
                    bitcnt += 8;
                }
                if (bitcnt < rle_bits) {
                    break;
                }
            }
        }
        uint32_t rle = (uint32_t)(bitbuf & rle_mask);
        if (rle == max_rle) {
            bitbuf >>= rle_bits;
            bitcnt -= rle_bits;
            pos += (size_t)max_rle;
        } else {
            if (bitcnt < total_bits) {
                break;
            }
            bitbuf >>= total_bits;
            bitcnt -= total_bits;
            pos += (size_t)rle;
            if (pos < n_pix) {
                out_g[pos] += 1.0f;
            }
            pos += 1;
        }
    }
}

static void *eer_worker_fn(void *vp) {
    eer_worker_arg_t *a = (eer_worker_arg_t *)vp;
    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;

    for (int g = a->tid; g < a->n_groups; g += a->n_threads) {
        float *out_g = a->out + (size_t)g * a->n_pix;
        memset(out_g, 0, a->n_pix * sizeof(float));

        int f_start = g * a->eer_grouping;
        int f_end = f_start + a->eer_grouping;
        for (int f = f_start; f < f_end; f++) {
            int s0 = a->frame_strip_start[f];
            int s1 = a->frame_strip_start[f + 1];
            int n_strips = s1 - s0;
            if (n_strips <= 0) {
                continue;
            }
            if (n_strips == 1) {
                uint64_t off = a->strip_offsets[s0];
                uint64_t len = a->strip_lengths[s0];
                if (off + len <= a->buf_len) {
                    decode_one_raw_frame(
                        a->buf + off, (size_t)len, a->n_pix,
                        a->rle_bits, a->sub_bits, out_g
                    );
                }
            } else {
                size_t tot = 0;
                for (int s = s0; s < s1; s++) {
                    tot += (size_t)a->strip_lengths[s];
                }
                if (tot > scratch_cap) {
                    uint8_t *nb = (uint8_t *)realloc(scratch, tot);
                    if (!nb) {
                        free(scratch);
                        return NULL;
                    }
                    scratch = nb;
                    scratch_cap = tot;
                }
                size_t cur = 0;
                for (int s = s0; s < s1; s++) {
                    uint64_t off = a->strip_offsets[s];
                    uint64_t len = a->strip_lengths[s];
                    if (off + len <= a->buf_len) {
                        memcpy(scratch + cur, a->buf + off, (size_t)len);
                        cur += (size_t)len;
                    }
                }
                decode_one_raw_frame(
                    scratch, cur, a->n_pix,
                    a->rle_bits, a->sub_bits, out_g
                );
            }
        }

        if (a->gain_mult != NULL) {
            const float *gm = a->gain_mult;
            size_t n = a->n_pix;
            for (size_t i = 0; i < n; i++) {
                out_g[i] *= gm[i];
            }
        }
    }

    free(scratch);
    return NULL;
}

int decode_eer_groups_c(
    const uint8_t *buf,
    size_t buf_len,
    const uint64_t *strip_offsets,
    const uint64_t *strip_lengths,
    const int32_t *frame_strip_start,
    int n_groups,
    int eer_grouping,
    int width,
    int height,
    int rle_bits,
    int sub_bits,
    const float *gain_mult,
    float *out,
    int n_threads
) {
    if (n_groups <= 0 || eer_grouping <= 0 || width <= 0 || height <= 0) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_groups) n_threads = n_groups;
    if (n_threads > 32) n_threads = 32;

    size_t n_pix = (size_t)width * (size_t)height;
    eer_worker_arg_t args[32];
    pthread_t tids[32];

    for (int t = 0; t < n_threads; t++) {
        args[t].buf = buf;
        args[t].buf_len = buf_len;
        args[t].strip_offsets = strip_offsets;
        args[t].strip_lengths = strip_lengths;
        args[t].frame_strip_start = frame_strip_start;
        args[t].n_groups = n_groups;
        args[t].eer_grouping = eer_grouping;
        args[t].n_pix = n_pix;
        args[t].rle_bits = rle_bits;
        args[t].sub_bits = sub_bits;
        args[t].gain_mult = gain_mult;
        args[t].out = out;
        args[t].tid = t;
        args[t].n_threads = n_threads;
    }

    if (n_threads == 1) {
        eer_worker_fn(&args[0]);
        return 0;
    }

    for (int t = 1; t < n_threads; t++) {
        pthread_create(&tids[t], NULL, eer_worker_fn, &args[t]);
    }
    eer_worker_fn(&args[0]);
    for (int t = 1; t < n_threads; t++) {
        pthread_join(tids[t], NULL);
    }
    return 0;
}
"""

_LIB_LOADED = False
_LIB: ctypes.CDLL | None = None


def _get_c_lib() -> ctypes.CDLL | None:
    global _LIB_LOADED, _LIB
    if _LIB_LOADED:
        return _LIB
    _LIB_LOADED = True
    if os.environ.get("TT_MICROSCOPY_EER_NO_C", "0") == "1":
        return None
    cache_dir = Path(os.path.expanduser("~/.cache/tt-microscopy"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(_C_SRC.encode("utf-8")).hexdigest()[:16]
    so_path = cache_dir / f"eer_decode_{digest}.so"
    if not so_path.is_file():
        fd, c_tmp = tempfile.mkstemp(prefix="eer_", suffix=".c", dir=str(cache_dir))
        so_tmp = f"{so_path}.{os.getpid()}.tmp"
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(_C_SRC)
            cmd = [
                os.environ.get("CC", "gcc"),
                "-O3",
                "-shared",
                "-fPIC",
                "-pthread",
                c_tmp,
                "-o",
                so_tmp,
            ]
            rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if rc.returncode != 0:
                return None
            os.replace(so_tmp, so_path)
        except OSError:
            return None
        finally:
            for p in (c_tmp, so_tmp):
                try:
                    if os.path.exists(p):
                        os.unlink(p)
                except OSError:
                    pass
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.decode_eer_groups_c.argtypes = [
            ctypes.c_void_p,  # buf
            ctypes.c_size_t,  # buf_len
            ctypes.c_void_p,  # strip_offsets
            ctypes.c_void_p,  # strip_lengths
            ctypes.c_void_p,  # frame_strip_start
            ctypes.c_int,     # n_groups
            ctypes.c_int,     # eer_grouping
            ctypes.c_int,     # width
            ctypes.c_int,     # height
            ctypes.c_int,     # rle_bits
            ctypes.c_int,     # sub_bits
            ctypes.c_void_p,  # gain_mult
            ctypes.c_void_p,  # out
            ctypes.c_int,     # n_threads
        ]
        lib.decode_eer_groups_c.restype = ctypes.c_int
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def _decode_eer_python(
    raw: bytes,
    frames: list[_EerFrameDesc],
    n_groups: int,
    eer_grouping: int,
    width: int,
    height: int,
    rle_bits: int,
    sub_bits: int,
    gain_mult: np.ndarray | None,
) -> np.ndarray:
    """Pure-Python reference EER decoder (fallback when no C compiler exists)."""
    n_pix = width * height
    max_rle = (1 << rle_bits) - 1
    rle_mask = max_rle
    total_bits = rle_bits + sub_bits
    out = np.zeros((n_groups, n_pix), dtype=np.float32)

    for g in range(n_groups):
        out_g = out[g]
        for f_idx in range(g * eer_grouping, (g + 1) * eer_grouping):
            fd = frames[f_idx]
            if len(fd.strip_offsets) == 1:
                o0 = fd.strip_offsets[0]
                data = raw[o0 : o0 + fd.strip_lengths[0]]
            else:
                data = b"".join(raw[o : o + n] for o, n in zip(fd.strip_offsets, fd.strip_lengths))
            pos = 0
            bitbuf = 0
            bitcnt = 0
            idx = 0
            n_bytes = len(data)
            while pos < n_pix:
                while bitcnt < total_bits and idx < n_bytes:
                    bitbuf |= data[idx] << bitcnt
                    bitcnt += 8
                    idx += 1
                if bitcnt < rle_bits:
                    break
                rle = bitbuf & rle_mask
                if rle == max_rle:
                    bitbuf >>= rle_bits
                    bitcnt -= rle_bits
                    pos += max_rle
                else:
                    if bitcnt < total_bits:
                        break
                    bitbuf >>= total_bits
                    bitcnt -= total_bits
                    pos += rle
                    if pos < n_pix:
                        out_g[pos] += 1.0
                    pos += 1
        if gain_mult is not None:
            out_g *= gain_mult.ravel()
    return out.reshape((n_groups, height, width))


def read_eer(
    path: str | Path,
    *,
    eer_grouping: int | None = None,
    gain_ref: np.ndarray | None = None,
    invert_gain: bool = True,
    threads: int = 4,
    timings: dict[str, float] | None = None,
) -> tuple[np.ndarray, EerHeader]:
    """Read and decode a Thermo Fisher ``.eer`` movie into ``(T, H, W)`` float32.

    Parameters
    ----------
    path:
        Path to the ``.eer`` file.
    eer_grouping:
        Number of raw EER frames summed per output dose fraction. When ``None``,
        auto-groups movies with >80 raw frames to ~40 fractions (``n_raw // 40``),
        otherwise ``1``. Trailing partial fractions are dropped (RELION convention).
    gain_ref:
        Optional 2D gain reference array. If ``invert_gain=True`` (default for
        Falcon 4 EER), pixels are divided by ``gain_ref`` (zeroing defective
        pixels where ``gain_ref <= 0``); if ``invert_gain=False``, ``gain_ref``
        is used directly as a pre-inverted multiplier.
    threads:
        CPU worker threads for the C decoder (default 4).
    timings:
        Optional dict populated with ``disk_read_s`` and ``decode_gain_s``.
    """
    t_io0 = time.perf_counter()
    raw = Path(path).read_bytes()
    t_io1 = time.perf_counter()

    frames = _extract_eer_frames(memoryview(raw))
    f0 = frames[0]
    w, h = f0.width, f0.height
    n_raw = len(frames)

    if eer_grouping is None:
        grouping = max(1, n_raw // 40) if n_raw > 80 else 1
    else:
        grouping = max(1, int(eer_grouping))
    n_groups = max(1, n_raw // grouping)
    if n_raw < grouping:
        grouping = n_raw

    gain_mult: np.ndarray | None = None
    if gain_ref is not None:
        g = np.asarray(gain_ref, dtype=np.float32)
        if g.ndim == 3:
            g = g[0]
        if g.shape != (h, w):
            gh, gw = g.shape
            if gh % h == 0 and gw % w == 0:
                g = g.reshape(h, gh // h, w, gw // w).mean(axis=(1, 3), dtype=np.float32)
            else:
                raise ValueError(f"Gain shape {g.shape} incompatible with EER frame {(h, w)}")
        if invert_gain:
            gain_mult = np.zeros((h, w), dtype=np.float32)
            pos = g > 0.0
            if np.any(pos):
                med = float(np.median(g[pos]))
                valid = g >= (0.05 * med)
                gain_mult[valid] = np.float32(med) / g[valid]
        else:
            gain_mult = np.ascontiguousarray(g, dtype=np.float32)

    sub_bits = f0.horz_sub_bits + f0.vert_sub_bits
    lib = _get_c_lib()
    if lib is not None:
        n_used = n_groups * grouping
        frame_strip_start = np.empty(n_used + 1, dtype=np.int32)
        offs_list: list[int] = []
        lens_list: list[int] = []
        cur = 0
        for i in range(n_used):
            frame_strip_start[i] = cur
            fd = frames[i]
            offs_list.extend(fd.strip_offsets)
            lens_list.extend(fd.strip_lengths)
            cur += len(fd.strip_offsets)
        frame_strip_start[n_used] = cur

        strip_offsets = np.asarray(offs_list, dtype=np.uint64)
        strip_lengths = np.asarray(lens_list, dtype=np.uint64)
        raw_arr = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty((n_groups, h, w), dtype=np.float32)

        rc = lib.decode_eer_groups_c(
            raw_arr.ctypes.data,
            len(raw),
            strip_offsets.ctypes.data,
            strip_lengths.ctypes.data,
            frame_strip_start.ctypes.data,
            n_groups,
            grouping,
            w,
            h,
            f0.rle_bits,
            sub_bits,
            gain_mult.ctypes.data if gain_mult is not None else 0,
            out.ctypes.data,
            max(1, int(threads)),
        )
        if rc != 0:
            raise RuntimeError(f"Native C EER decoder returned error {rc}")
    else:
        out = _decode_eer_python(
            raw, frames, n_groups, grouping, w, h, f0.rle_bits, sub_bits, gain_mult
        )

    t_dec1 = time.perf_counter()
    if timings is not None:
        timings["disk_read_s"] = t_io1 - t_io0
        timings["decode_gain_s"] = t_dec1 - t_io1

    hdr = EerHeader(
        width=w,
        height=h,
        n_raw_frames=n_raw,
        compression=f0.compression,
        rle_bits=f0.rle_bits,
        horz_sub_bits=f0.horz_sub_bits,
        vert_sub_bits=f0.vert_sub_bits,
        eer_grouping=grouping,
        n_grouped_frames=n_groups,
    )
    return out, hdr


def write_synthetic_eer(
    path: str | Path,
    counts: np.ndarray,
    *,
    compression: int = EER_COMPRESSION_7BIT,
    bigtiff: bool = False,
) -> Path:
    """Encode a 3D integer electron-count movie ``(T, H, W)`` as a valid EER file.

    Useful for deterministic unit testing of the EER decoder without external
    datasets. Each non-zero pixel emits ``count`` electron events (one per pixel
    visit; values > 1 are clamped to 1 per raw frame, matching physical EER).
    """
    arr = np.asarray(counts)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (T, H, W) array, got {arr.shape}")
    t, h, w = arr.shape
    if compression == EER_COMPRESSION_7BIT:
        rle_bits, sub_bits = 7, 4
    elif compression == EER_COMPRESSION_8BIT:
        rle_bits, sub_bits = 8, 4
    else:
        raise ValueError(f"Unsupported compression for synthetic EER: {compression}")
    max_rle = (1 << rle_bits) - 1

    # Encode each frame's RLE bitstream
    frame_blobs: list[bytes] = []
    for fi in range(t):
        flat = np.flatnonzero(arr[fi].ravel() > 0)
        buf = bytearray()
        bitbuf = 0
        bitcnt = 0
        prev = 0
        for pos in flat.tolist():
            gap = pos - prev
            while gap >= max_rle:
                bitbuf |= max_rle << bitcnt
                bitcnt += rle_bits
                while bitcnt >= 8:
                    buf.append(bitbuf & 0xFF)
                    bitbuf >>= 8
                    bitcnt -= 8
                gap -= max_rle
            # Emit gap (rle_bits) + subpixel 0 (sub_bits)
            bitbuf |= gap << bitcnt
            bitcnt += rle_bits + sub_bits
            while bitcnt >= 8:
                buf.append(bitbuf & 0xFF)
                bitbuf >>= 8
                bitcnt -= 8
            prev = pos + 1
        # Trailing skip to end of frame
        rem = (h * w) - prev
        while rem > 0:
            step = min(rem, max_rle)
            bitbuf |= max_rle << bitcnt
            bitcnt += rle_bits
            while bitcnt >= 8:
                buf.append(bitbuf & 0xFF)
                bitbuf >>= 8
                bitcnt -= 8
            rem -= step
        if bitcnt > 0:
            buf.append(bitbuf & 0xFF)
        frame_blobs.append(bytes(buf))

    out = bytearray()
    if not bigtiff:
        # Classic TIFF header: II, 42, first IFD offset
        out.extend(struct.pack("<2sHI", b"II", 42, 8))
        # Layout: IFDs first, then strip blobs
        n_tags = 5  # 256, 257, 259, 273, 279
        ifd_size = 2 + n_tags * 12 + 4
        blob_offset = 8 + t * ifd_size
        offsets = []
        for b in frame_blobs:
            offsets.append(blob_offset)
            blob_offset += len(b)
        for fi in range(t):
            next_ifd = (8 + (fi + 1) * ifd_size) if fi + 1 < t else 0
            out.extend(struct.pack("<H", n_tags))
            out.extend(struct.pack("<HHII", 256, 4, 1, w))
            out.extend(struct.pack("<HHII", 257, 4, 1, h))
            out.extend(struct.pack("<HHII", 259, 3, 1, compression))
            out.extend(struct.pack("<HHII", 273, 4, 1, offsets[fi]))
            out.extend(struct.pack("<HHII", 279, 4, 1, len(frame_blobs[fi])))
            out.extend(struct.pack("<I", next_ifd))
        for b in frame_blobs:
            out.extend(b)
    else:
        # BigTIFF header: II, 43, offset_size=8, 0, first IFD offset=16
        out.extend(struct.pack("<2sHHHQ", b"II", 43, 8, 0, 16))
        n_tags = 5
        ifd_size = 8 + n_tags * 20 + 8
        blob_offset = 16 + t * ifd_size
        offsets = []
        for b in frame_blobs:
            offsets.append(blob_offset)
            blob_offset += len(b)
        for fi in range(t):
            next_ifd = (16 + (fi + 1) * ifd_size) if fi + 1 < t else 0
            out.extend(struct.pack("<Q", n_tags))
            out.extend(struct.pack("<HHQQ", 256, 4, 1, w))
            out.extend(struct.pack("<HHQQ", 257, 4, 1, h))
            out.extend(struct.pack("<HHQQ", 259, 3, 1, compression))
            out.extend(struct.pack("<HHQQ", 273, 16, 1, offsets[fi]))
            out.extend(struct.pack("<HHQQ", 279, 16, 1, len(frame_blobs[fi])))
            out.extend(struct.pack("<Q", next_ifd))
        for b in frame_blobs:
            out.extend(b)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(out))
    return p
