"""Native Thermo Fisher Falcon 4 / 4i EER, TIFF movie, ``fmint.txt``, and gain reference I/O.

Decodes Classic TIFF (v42) and BigTIFF (v43) EER files (compression codes 65000,
65001, and 65002) with ``EerSampling`` 1x/2x, arbitrary ``fmint.txt`` variable
frame grouping (including MotionCor3 trailing-remainder folding), and fused gain
multiplication (supporting ``.gain``/``.mrc``/``.tif``/``.dm4``, ``--rot-gain``,
``--flip-gain``, and ``--defect-file``).

Uses a small pthread-parallel C helper compiled once on demand into
``~/.cache/tt-cryo/`` (with atomic rename) and falls back to pure Python if no
C compiler is available.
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
    eer_sampling: int = 1
    n_grouped_frames: int = 0
    frame_doses: tuple[float, ...] | None = None


@dataclass(frozen=True)
class FmIntPlan:
    """Integrated frame ranges and per-group doses parsed from ``fmint.txt``."""

    group_starts: tuple[int, ...]
    group_ends: tuple[int, ...]
    frame_doses: tuple[float, ...] | None
    n_raw_used: int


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
        src: memoryview | bytes = val_off_bytes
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
        eer_sampling=1,
        n_grouped_frames=len(frames),
    )


def parse_fmint(
    fmint_path: str | Path,
    n_raw_frames: int,
    *,
    fold_remainder: bool = True,
) -> FmIntPlan:
    """Parse a MotionCor3 ``fmint.txt`` frame-integration specification.

    Each non-comment line has 2 or 3 whitespace-separated values:
    ``<num_raw_frames> <group_size> [<dose_per_raw_frame>]``

    Matches UCSF MotionCor3's behavior: consecutive lines partition the raw EER
    frames into groups, and when ``fold_remainder=True`` any trailing partial
    remainder fewer than the final ``group_size`` (e.g. 5 leftover frames on
    434-frame EMPIAR-10424 movies with ``429 11 0.092166``) is folded into the
    last integrated frame with its dose scaled proportionally.
    """
    lines = Path(fmint_path).read_text(encoding="utf-8").splitlines()
    specs: list[tuple[int, int, float]] = []
    for raw_line in lines:
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Invalid fmint line (need >=2 columns): {raw_line!r}")
        n_sec = int(parts[0])
        grp = int(parts[1])
        dose_raw = float(parts[2]) if len(parts) >= 3 else 0.0
        if n_sec <= 0 or grp <= 0:
            raise ValueError(f"fmint counts must be positive: {raw_line!r}")
        specs.append((n_sec, grp, dose_raw))
    if not specs:
        raise ValueError(f"No valid frame-integration lines found in {fmint_path}")

    starts: list[int] = []
    ends: list[int] = []
    doses: list[float] = []
    has_dose = any(d > 0.0 for _, _, d in specs)
    cursor = 0
    last_grp = specs[-1][1]
    last_dose_raw = specs[-1][2]

    for n_sec, grp, dose_raw in specs:
        if cursor >= n_raw_frames:
            break
        sec_end = min(cursor + n_sec, n_raw_frames)
        while cursor + grp <= sec_end:
            starts.append(cursor)
            ends.append(cursor + grp)
            doses.append(float(grp) * dose_raw)
            cursor += grp
        rem_sec = sec_end - cursor
        if rem_sec > 0:
            if fold_remainder and starts:
                ends[-1] = sec_end
                doses[-1] += float(rem_sec) * dose_raw
            else:
                starts.append(cursor)
                ends.append(sec_end)
                doses.append(float(rem_sec) * dose_raw)
            cursor = sec_end

    # Handle trailing raw frames beyond the total count in fmint.txt
    rem_tail = n_raw_frames - cursor
    if rem_tail > 0 and fold_remainder and starts:
        if rem_tail < last_grp:
            ends[-1] = n_raw_frames
            doses[-1] += float(rem_tail) * last_dose_raw
        else:
            # Extra full groups beyond fmint count follow the last rule
            while cursor + last_grp <= n_raw_frames:
                starts.append(cursor)
                ends.append(cursor + last_grp)
                doses.append(float(last_grp) * last_dose_raw)
                cursor += last_grp
            rem2 = n_raw_frames - cursor
            if rem2 > 0:
                ends[-1] = n_raw_frames
                doses[-1] += float(rem2) * last_dose_raw

    if not starts:
        starts = [0]
        ends = [n_raw_frames]
        doses = [float(n_raw_frames) * last_dose_raw]

    return FmIntPlan(
        group_starts=tuple(starts),
        group_ends=tuple(ends),
        frame_doses=tuple(doses) if has_dose else None,
        n_raw_used=ends[-1],
    )


def _tiff_page_dtype(endian: str, bps: int, sample_fmt: int) -> np.dtype:
    if sample_fmt == 3 and bps == 32:
        return np.dtype(f"{endian}f4")
    if sample_fmt == 3 and bps == 64:
        return np.dtype(f"{endian}f8")
    if sample_fmt == 1 and bps == 8:
        return np.dtype(f"{endian}u1")
    if sample_fmt == 2 and bps == 8:
        return np.dtype(f"{endian}i1")
    if sample_fmt == 1 and bps == 16:
        return np.dtype(f"{endian}u2")
    if sample_fmt == 2 and bps == 16:
        return np.dtype(f"{endian}i2")
    if sample_fmt == 1 and bps == 32:
        return np.dtype(f"{endian}u4")
    if sample_fmt == 2 and bps == 32:
        return np.dtype(f"{endian}i4")
    raise ValueError(f"Unsupported TIFF sample format bps={bps}, sample_fmt={sample_fmt}")


def _read_uncompressed_tiff_pages(path: str | Path, *, max_pages: int | None = None) -> np.ndarray:
    """Read 1 or all pages from an uncompressed TIFF/BigTIFF file as float32."""
    raw = Path(path).read_bytes()
    buf = memoryview(raw)
    endian = "<" if bytes(buf[0:2]) == b"II" else ">"
    ifds = _parse_tiff_ifds(buf)
    if not ifds:
        raise ValueError(f"No IFDs in TIFF file: {path}")
    if max_pages is not None:
        ifds = ifds[:max_pages]

    pages: list[np.ndarray] = []
    for tags in ifds:
        comp = tags.get(259, (1,))[0]
        if comp != 1:
            raise NotImplementedError(f"Compressed TIFF (compression={comp}) requires tifffile fallback")
        w = tags[256][0]
        h = tags[257][0]
        bps = tags.get(258, (32,))[0]
        sample_fmt = tags.get(339, (3 if bps == 32 else 1,))[0]
        offs = tags[273]
        lens = tags[279]
        dt = _tiff_page_dtype(endian, bps, sample_fmt)
        if len(offs) == 1:
            payload: memoryview | bytes = buf[offs[0] : offs[0] + lens[0]]
        else:
            payload = b"".join(bytes(buf[o : o + n]) for o, n in zip(offs, lens))
        arr = np.frombuffer(payload, dtype=dt, count=h * w).reshape((h, w))
        pages.append(np.ascontiguousarray(arr, dtype=np.float32))

    if len(pages) == 1:
        return pages[0]
    return np.ascontiguousarray(np.stack(pages, axis=0), dtype=np.float32)


def read_tiff_movie(
    path: str | Path,
    *,
    timings: dict[str, float] | None = None,
) -> np.ndarray:
    """Read a multi-page ``.tif``/``.tiff`` cryo-EM movie into ``(T, H, W)`` float32.

    Uses the zero-dependency built-in reader for uncompressed TIFF/BigTIFF and
    falls back to ``tifffile`` if installed for compressed TIFF stacks (LZW,
    Deflate, PackBits).
    """
    t0 = time.perf_counter()
    try:
        arr = _read_uncompressed_tiff_pages(path)
    except NotImplementedError:
        try:
            import tifffile
        except ImportError as exc:
            raise RuntimeError(
                f"Compressed TIFF movie {path} requires `tifffile` (pip install tifffile imagecodecs)"
            ) from exc
        arr = np.ascontiguousarray(tifffile.imread(str(path)), dtype=np.float32)
    t1 = time.perf_counter()
    if timings is not None:
        timings["disk_read_s"] = t1 - t0
        timings["decode_gain_s"] = 0.0
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D TIFF movie in {path}, got shape {arr.shape}")
    return arr


def _read_dm4_2d(path: str | Path) -> np.ndarray:
    """Zero-dependency Gatan DM4 2D image reader for gain references (float32/uint16/int16/etc.)."""
    raw = Path(path).read_bytes()
    if len(raw) < 24:
        raise ValueError(f"File too small to be a DM4 gain file: {path}")
    version = struct.unpack_from(">I", raw, 0)[0]
    if version != 4:
        raise ValueError(f"Unsupported DM version {version} in {path}")
    try:
        import ncempy.io.dm as dm_io

        dm = dm_io.dmReader(str(path))
        arr = np.asarray(dm["data"], dtype=np.float32)
        return np.ascontiguousarray(arr[0] if arr.ndim == 3 else arr, dtype=np.float32)
    except Exception:
        pass

    le = struct.unpack_from(">I", raw, 12)[0] == 1
    endian = "<" if le else ">"
    dm_dtypes = {
        2: (endian + "i2", 2),
        3: (endian + "i4", 4),
        4: (endian + "u2", 2),
        5: (endian + "u4", 4),
        6: (endian + "f4", 4),
        7: (endian + "f8", 8),
        10: ("u1", 1),
        11: (endian + "i8", 8),
        12: (endian + "u8", 8),
    }

    # Walk DM4 tag tree to collect largest 2D ImageData (Dimensions + Data array)
    mv = memoryview(raw)
    candidates: list[tuple[int, int, np.ndarray]] = []

    def _read_tag_group(pos: int, end: int, cur_dims: list[int] | None = None) -> int:
        if pos + 10 > end:
            return end
        _sorted, _open, n_tags = struct.unpack_from(">BBQ", mv, pos)
        pos += 10
        local_dims: list[int] = []
        last_dims: list[int] = list(cur_dims) if cur_dims else []
        for _ in range(n_tags):
            if pos + 3 > end:
                break
            tag_type = mv[pos]
            name_len = struct.unpack_from(">H", mv, pos + 1)[0]
            pos += 3
            name = bytes(mv[pos : pos + name_len]).decode("latin-1", errors="ignore")
            pos += name_len
            if pos + 8 > end:
                break
            total_bytes = struct.unpack_from(">Q", mv, pos)[0]
            pos += 8
            body_end = min(pos + total_bytes, end)
            if tag_type == 20:  # group
                if name == "Dimensions":
                    sub_dims: list[int] = []
                    _parse_dims(pos, body_end, sub_dims)
                    last_dims = sub_dims
                else:
                    _read_tag_group(pos, body_end, last_dims)
            elif tag_type == 21:  # data entry
                if name == "Data" and pos + 12 <= body_end and bytes(mv[pos : pos + 4]) == b"%%%%":
                    n_info = struct.unpack_from(">Q", mv, pos + 4)[0]
                    info_off = pos + 12
                    if n_info == 3 and info_off + 24 <= body_end:
                        arr_code, elem_code, count = struct.unpack_from(">QQQ", mv, info_off)
                        if arr_code == 20 and elem_code in dm_dtypes and count > 0:
                            dt_str, itemsize = dm_dtypes[elem_code]
                            data_off = info_off + 24
                            nbytes = count * itemsize
                            if data_off + nbytes <= body_end:
                                flat = np.frombuffer(mv[data_off : data_off + nbytes], dtype=np.dtype(dt_str))
                                if len(last_dims) >= 2 and last_dims[0] * last_dims[1] == count:
                                    w_d, h_d = int(last_dims[0]), int(last_dims[1])
                                    candidates.append((count, elem_code, flat.reshape((h_d, w_d)).astype(np.float32)))
                                else:
                                    side = int(round(count ** 0.5))
                                    if side * side == count:
                                        candidates.append((count, elem_code, flat.reshape((side, side)).astype(np.float32)))
            pos = body_end
        return pos

    def _parse_dims(pos: int, end: int, out_dims: list[int]) -> None:
        if pos + 10 > end:
            return
        _s, _o, n_tags = struct.unpack_from(">BBQ", mv, pos)
        pos += 10
        for _ in range(n_tags):
            if pos + 3 > end:
                break
            tag_type = mv[pos]
            name_len = struct.unpack_from(">H", mv, pos + 1)[0]
            pos += 3 + name_len
            if pos + 8 > end:
                break
            total_bytes = struct.unpack_from(">Q", mv, pos)[0]
            pos += 8
            body_end = min(pos + total_bytes, end)
            if tag_type == 21 and pos + 20 <= body_end and bytes(mv[pos : pos + 4]) == b"%%%%":
                n_info = struct.unpack_from(">Q", mv, pos + 4)[0]
                if n_info == 1:
                    elem_code = struct.unpack_from(">Q", mv, pos + 12)[0]
                    val_off = pos + 20
                    if elem_code in dm_dtypes:
                        dt_str, itemsize = dm_dtypes[elem_code]
                        if val_off + itemsize <= body_end:
                            val = int(np.frombuffer(mv[val_off : val_off + itemsize], dtype=np.dtype(dt_str))[0])
                            out_dims.append(val)
            pos = body_end

    _read_tag_group(16, len(raw))
    if not candidates:
        raise ValueError(f"Could not parse 2D image from DM4 file {path}; convert to .mrc or .gain")
    candidates.sort(key=lambda item: item[0], reverse=True)
    return np.ascontiguousarray(candidates[0][2], dtype=np.float32)


def _apply_gain_orientation(
    gain: np.ndarray,
    *,
    rot_gain: int = 0,
    flip_gain: int = 0,
) -> np.ndarray:
    """Apply UCSF MotionCor3 / RELION ``RotGain`` and ``FlipGain`` transforms.

    Parameters
    ----------
    rot_gain:
        Counter-clockwise rotation applied to the gain image before flipping.
        Accepts either degrees (``0``, ``90``, ``180``, ``270``) or MotionCor3
        integer codes (``0``, ``1``, ``2``, ``3`` meaning ``k * 90`` deg CCW).
    flip_gain:
        Flip applied after rotation: ``0`` = none, ``1`` = upside-down
        (vertical flip, axis 0), ``2`` = left-right (horizontal flip, axis 1).
    """
    rg = int(rot_gain)
    if rg in (0, 1, 2, 3):
        k = rg
    elif rg % 90 == 0:
        k = (rg // 90) % 4
    else:
        raise ValueError(f"rot_gain must be 0/90/180/270 (or 0/1/2/3), got {rot_gain}")
    out = np.rot90(gain, k=k) if k else gain

    fg = int(flip_gain)
    if fg == 0:
        pass
    elif fg == 1:
        out = np.flip(out, axis=0)
    elif fg == 2:
        out = np.flip(out, axis=1)
    else:
        raise ValueError(f"flip_gain must be 0 (none), 1 (vertical/upside-down), or 2 (horizontal/left-right), got {flip_gain}")
    return np.ascontiguousarray(out, dtype=np.float32)


def _apply_defect_file(gain: np.ndarray, defect_file: str | Path) -> np.ndarray:
    """Zero defective pixels from a MotionCor3 defect text file (``x y w h``) or defect mask MRC/TIFF."""
    dp = Path(defect_file)
    h, w = gain.shape
    out = gain.copy()
    suf = dp.suffix.lower()
    if suf in (".mrc", ".mrcs", ".tif", ".tiff"):
        if suf in (".mrc", ".mrcs"):
            mask, _ = read_mrc(dp)
        else:
            mask = _read_uncompressed_tiff_pages(dp, max_pages=1)
        if mask.ndim == 3:
            mask = mask[0]
        if mask.shape != (h, w):
            mh, mw = mask.shape
            if mh % h == 0 and mw % w == 0:
                mask = (mask.reshape(h, mh // h, w, mw // w) > 0).any(axis=(1, 3))
            elif h % mh == 0 and w % mw == 0:
                mask = np.repeat(np.repeat(mask > 0, h // mh, axis=0), w // mw, axis=1)
            else:
                raise ValueError(f"Defect map shape {mask.shape} incompatible with gain {(h, w)}")
        out[mask > 0] = 0.0
        return out

    # MotionCor3 / SerialEM defect text format: each line "x y width height"
    for raw_line in dp.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            x0, y0, dw, dh = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        xs = max(0, x0)
        xe = min(w, x0 + max(1, dw))
        ys = max(0, y0)
        ye = min(h, y0 + max(1, dh))
        if xs < xe and ys < ye:
            out[ys:ye, xs:xe] = 0.0
    return out


def load_gain_ref(
    gain_path: str | Path,
    *,
    target_shape: tuple[int, int] | None = None,
    invert: bool = False,
    normalize: bool = False,
    rot_gain: int = 0,
    flip_gain: int = 0,
    defect_file: str | Path | None = None,
) -> np.ndarray:
    """Load an MRC, TIFF/``.gain``, or DM4 gain reference as contiguous float32.

    Supports ``rot_gain`` (0/90/180/270 or MotionCor3 0/1/2/3), ``flip_gain``
    (0=none, 1=vertical/upside-down, 2=horizontal/left-right), and optional
    ``defect_file`` masking.

    If ``target_shape`` is an exact integer multiple/divisor of the gain image
    (e.g. 8192x8192 super-res gain applied to 4096x4096 physical pixels, or
    4096x4096 gain upsampled to 8192x8192 for ``EerSampling=2``), it is rescaled
    cleanly while propagating zero-masked defects.

    If ``invert=True`` (MotionCor3 ``-InvGain 1`` / Falcon 4 EER convention),
    returns ``1 / gain`` (or ``median / gain`` when ``normalize=True``) and
    masks defective pixels (``gain <= 0`` or ``< 0.05 * median``) to ``0``.
    """
    gp = Path(gain_path)
    suf = gp.suffix.lower()
    if suf in (".mrc", ".mrcs"):
        arr, _ = read_mrc(gp)
        if arr.ndim == 3:
            arr = arr[0]
        gain = np.ascontiguousarray(arr, dtype=np.float32)
    elif suf in (".gain", ".tif", ".tiff"):
        try:
            gain = _read_uncompressed_tiff_pages(gp, max_pages=1)
        except NotImplementedError:
            import tifffile

            raw_g = np.asarray(tifffile.imread(str(gp)), dtype=np.float32)
            gain = np.ascontiguousarray(raw_g[0] if raw_g.ndim == 3 else raw_g, dtype=np.float32)
    elif suf == ".dm4":
        gain = _read_dm4_2d(gp)
    else:
        try:
            arr, _ = read_mrc(gp)
            gain = np.ascontiguousarray(arr[0] if arr.ndim == 3 else arr, dtype=np.float32)
        except Exception:
            gain = _read_uncompressed_tiff_pages(gp, max_pages=1)

    if rot_gain or flip_gain:
        gain = _apply_gain_orientation(gain, rot_gain=rot_gain, flip_gain=flip_gain)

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
        elif th % gh == 0 and tw % gw == 0:
            fy, fx = th // gh, tw // gw
            gain = np.repeat(np.repeat(gain, fy, axis=0), fx, axis=1)
        else:
            raise ValueError(
                f"Gain reference shape {gain.shape} is incompatible with target {target_shape}"
            )

    if defect_file is not None:
        gain = _apply_defect_file(gain, defect_file)

    if invert:
        out = np.zeros_like(gain, dtype=np.float32)
        pos = gain > 0.0
        if np.any(pos):
            med = float(np.median(gain[pos]))
            valid = gain >= (0.05 * med)
            scale = med if normalize else 1.0
            out[valid] = np.float32(scale) / gain[valid]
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
    const int32_t *group_starts;
    const int32_t *group_ends;
    int n_groups;
    int raw_width;
    int raw_height;
    int eer_sampling;
    int rle_bits;
    int h_sub_bits;
    int v_sub_bits;
    const float *gain_mult;
    float *out;
    uint16_t *out_bf16;
    float *out_ds2;
    int tid;
    int n_threads;
} eer_worker_arg_t;

static inline uint16_t eer_f32_to_bf16_rne(float v) {
    union { float f; uint32_t u; } x;
    x.f = v;
    uint32_t u = x.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static inline void decode_one_raw_frame_1x(
    const uint8_t * __restrict__ data,
    size_t len,
    size_t n_pix,
    int rle_bits,
    int sub_bits,
    const float * __restrict__ gm,
    float * __restrict__ out_g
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
        if (bitcnt < 32 && p + 4 <= end) {
            uint32_t word;
            memcpy(&word, p, 4);
            bitbuf |= ((uint64_t)word) << bitcnt;
            p += 4;
            bitcnt += 32;
        } else if (bitcnt < total_bits) {
            while (p < end && bitcnt <= 56) {
                bitbuf |= ((uint64_t)(*p++)) << bitcnt;
                bitcnt += 8;
            }
            if (bitcnt < rle_bits) {
                break;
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
                out_g[pos] += (gm != NULL ? gm[pos] : 1.0f);
            }
            pos += 1;
        }
    }
}

static inline void decode_one_raw_frame_2x(
    const uint8_t * __restrict__ data,
    size_t len,
    int raw_w,
    int raw_h,
    int rle_bits,
    int h_sub_bits,
    int v_sub_bits,
    const float * __restrict__ gm,
    float * __restrict__ out_g
) {
    const size_t n_pix = (size_t)raw_w * (size_t)raw_h;
    const size_t out_w = (size_t)raw_w * 2u;
    const uint32_t max_rle = (1u << rle_bits) - 1u;
    const uint32_t rle_mask = max_rle;
    const int sub_bits = h_sub_bits + v_sub_bits;
    const int total_bits = rle_bits + sub_bits;
    const uint32_t sub_mask = (1u << sub_bits) - 1u;
    const int sx_shift = (h_sub_bits > 0) ? (h_sub_bits - 1) : 0;
    const int sy_shift = h_sub_bits + ((v_sub_bits > 0) ? (v_sub_bits - 1) : 0);
    size_t pos = 0;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const uint8_t *p = data;
    const uint8_t *end = data + len;

    while (pos < n_pix) {
        if (bitcnt < 32 && p + 4 <= end) {
            uint32_t word;
            memcpy(&word, p, 4);
            bitbuf |= ((uint64_t)word) << bitcnt;
            p += 4;
            bitcnt += 32;
        } else if (bitcnt < total_bits) {
            while (p < end && bitcnt <= 56) {
                bitbuf |= ((uint64_t)(*p++)) << bitcnt;
                bitcnt += 8;
            }
            if (bitcnt < rle_bits) {
                break;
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
            uint32_t sub = (uint32_t)((bitbuf >> rle_bits) & sub_mask);
            bitbuf >>= total_bits;
            bitcnt -= total_bits;
            pos += (size_t)rle;
            if (pos < n_pix) {
                size_t y = pos / (size_t)raw_w;
                size_t x = pos - y * (size_t)raw_w;
                size_t sx = (h_sub_bits > 0) ? ((sub >> sx_shift) & 1u) : 0u;
                size_t sy = (v_sub_bits > 0) ? ((sub >> sy_shift) & 1u) : 0u;
                size_t oy = (y << 1) | sy;
                size_t ox = (x << 1) | sx;
                size_t idx = oy * out_w + ox;
                out_g[idx] += (gm != NULL ? gm[idx] : 1.0f);
            }
            pos += 1;
        }
    }
}

static inline float eer_bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } x;
    x.u = ((uint32_t)h) << 16;
    return x.f;
}

static inline void decode_one_raw_frame_1x_bf16(
    const uint8_t * __restrict__ data,
    size_t len,
    size_t n_pix,
    int out_w,
    int rle_bits,
    int sub_bits,
    const float * __restrict__ gm,
    uint16_t * __restrict__ out_bf_g,
    float * __restrict__ ds2_g
) {
    const uint32_t max_rle = (1u << rle_bits) - 1u;
    const uint32_t rle_mask = max_rle;
    const int total_bits = rle_bits + sub_bits;
    const size_t ds2_w = (size_t)(out_w >> 1);
    size_t pos = 0;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const uint8_t *p = data;
    const uint8_t *end = data + len;

    while (pos < n_pix) {
        if (bitcnt < 32 && p + 4 <= end) {
            uint32_t word;
            memcpy(&word, p, 4);
            bitbuf |= ((uint64_t)word) << bitcnt;
            p += 4;
            bitcnt += 32;
        } else if (bitcnt < total_bits) {
            while (p < end && bitcnt <= 56) {
                bitbuf |= ((uint64_t)(*p++)) << bitcnt;
                bitcnt += 8;
            }
            if (bitcnt < rle_bits) {
                break;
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
                float gv = (gm != NULL) ? gm[pos] : 1.0f;
                if (gv != 0.0f) {
                    uint16_t cur = out_bf_g[pos];
                    out_bf_g[pos] = (cur == 0u)
                        ? eer_f32_to_bf16_rne(gv)
                        : eer_f32_to_bf16_rne(eer_bf16_to_f32(cur) + gv);
                    if (ds2_g != NULL) {
                        size_t y = pos / (size_t)out_w;
                        size_t x = pos - y * (size_t)out_w;
                        ds2_g[(y >> 1) * ds2_w + (x >> 1)] += 0.25f * gv;
                    }
                }
            }
            pos += 1;
        }
    }
}

static inline void decode_one_raw_frame_2x_bf16(
    const uint8_t * __restrict__ data,
    size_t len,
    int raw_w,
    int raw_h,
    int rle_bits,
    int h_sub_bits,
    int v_sub_bits,
    const float * __restrict__ gm,
    uint16_t * __restrict__ out_bf_g,
    float * __restrict__ ds2_g
) {
    const size_t n_pix = (size_t)raw_w * (size_t)raw_h;
    const size_t out_w = (size_t)raw_w * 2u;
    const size_t ds2_w = (size_t)raw_w;
    const uint32_t max_rle = (1u << rle_bits) - 1u;
    const uint32_t rle_mask = max_rle;
    const int sub_bits = h_sub_bits + v_sub_bits;
    const int total_bits = rle_bits + sub_bits;
    const uint32_t sub_mask = (1u << sub_bits) - 1u;
    const int sx_shift = (h_sub_bits > 0) ? (h_sub_bits - 1) : 0;
    const int sy_shift = h_sub_bits + ((v_sub_bits > 0) ? (v_sub_bits - 1) : 0);
    size_t pos = 0;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    const uint8_t *p = data;
    const uint8_t *end = data + len;

    while (pos < n_pix) {
        if (bitcnt < 32 && p + 4 <= end) {
            uint32_t word;
            memcpy(&word, p, 4);
            bitbuf |= ((uint64_t)word) << bitcnt;
            p += 4;
            bitcnt += 32;
        } else if (bitcnt < total_bits) {
            while (p < end && bitcnt <= 56) {
                bitbuf |= ((uint64_t)(*p++)) << bitcnt;
                bitcnt += 8;
            }
            if (bitcnt < rle_bits) {
                break;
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
            uint32_t sub = (uint32_t)((bitbuf >> rle_bits) & sub_mask);
            bitbuf >>= total_bits;
            bitcnt -= total_bits;
            pos += (size_t)rle;
            if (pos < n_pix) {
                size_t y = pos / (size_t)raw_w;
                size_t x = pos - y * (size_t)raw_w;
                size_t sx = (h_sub_bits > 0) ? ((sub >> sx_shift) & 1u) : 0u;
                size_t sy = (v_sub_bits > 0) ? ((sub >> sy_shift) & 1u) : 0u;
                size_t oy = (y << 1) | sy;
                size_t ox = (x << 1) | sx;
                size_t idx = oy * out_w + ox;
                float gv = (gm != NULL) ? gm[idx] : 1.0f;
                if (gv != 0.0f) {
                    uint16_t cur = out_bf_g[idx];
                    out_bf_g[idx] = (cur == 0u)
                        ? eer_f32_to_bf16_rne(gv)
                        : eer_f32_to_bf16_rne(eer_bf16_to_f32(cur) + gv);
                    if (ds2_g != NULL) {
                        ds2_g[y * ds2_w + x] += 0.25f * gv;
                    }
                }
            }
            pos += 1;
        }
    }
}

static void *eer_worker_fn(void *vp) {
    eer_worker_arg_t *a = (eer_worker_arg_t *)vp;
    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;
    const int samp = a->eer_sampling;
    const int out_w = a->raw_width * samp;
    const int out_h = a->raw_height * samp;
    const size_t out_pix = (size_t)out_w * (size_t)out_h;
    const size_t raw_pix = (size_t)a->raw_width * (size_t)a->raw_height;
    const size_t ds2_pix = (size_t)(out_w >> 1) * (size_t)(out_h >> 1);
    const int sub_bits = a->h_sub_bits + a->v_sub_bits;
    const int use_bf16 = (a->out_bf16 != NULL);

    for (int g = a->tid; g < a->n_groups; g += a->n_threads) {
        float * __restrict__ out_g = use_bf16 ? NULL : (a->out + (size_t)g * out_pix);
        uint16_t * __restrict__ out_bf_g = use_bf16 ? (a->out_bf16 + (size_t)g * out_pix) : NULL;
        float * __restrict__ ds2_g = (a->out_ds2 != NULL) ? (a->out_ds2 + (size_t)g * ds2_pix) : NULL;
        if (use_bf16) {
            memset(out_bf_g, 0, out_pix * sizeof(uint16_t));
        } else {
            memset(out_g, 0, out_pix * sizeof(float));
        }
        if (ds2_g != NULL) {
            memset(ds2_g, 0, ds2_pix * sizeof(float));
        }

        int f_start = a->group_starts[g];
        int f_end = a->group_ends[g];
        for (int f = f_start; f < f_end; f++) {
            int s0 = a->frame_strip_start[f];
            int s1 = a->frame_strip_start[f + 1];
            int n_strips = s1 - s0;
            if (n_strips <= 0) {
                continue;
            }
            const uint8_t *frame_ptr = NULL;
            size_t frame_len = 0;
            if (n_strips == 1) {
                uint64_t off = a->strip_offsets[s0];
                uint64_t len = a->strip_lengths[s0];
                if (off + len <= a->buf_len) {
                    frame_ptr = a->buf + off;
                    frame_len = (size_t)len;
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
                frame_ptr = scratch;
                frame_len = cur;
            }
            if (frame_ptr != NULL && frame_len > 0) {
                if (use_bf16) {
                    if (samp == 1) {
                        decode_one_raw_frame_1x_bf16(
                            frame_ptr, frame_len, raw_pix, out_w,
                            a->rle_bits, sub_bits, a->gain_mult,
                            out_bf_g, ds2_g
                        );
                    } else {
                        decode_one_raw_frame_2x_bf16(
                            frame_ptr, frame_len, a->raw_width, a->raw_height,
                            a->rle_bits, a->h_sub_bits, a->v_sub_bits, a->gain_mult,
                            out_bf_g, ds2_g
                        );
                    }
                } else {
                    if (samp == 1) {
                        decode_one_raw_frame_1x(
                            frame_ptr, frame_len, raw_pix,
                            a->rle_bits, sub_bits, a->gain_mult, out_g
                        );
                    } else {
                        decode_one_raw_frame_2x(
                            frame_ptr, frame_len, a->raw_width, a->raw_height,
                            a->rle_bits, a->h_sub_bits, a->v_sub_bits, a->gain_mult, out_g
                        );
                    }
                }
            }
        }
    }

    free(scratch);
    return NULL;
}

int decode_eer_ranges_c(
    const uint8_t *buf,
    size_t buf_len,
    const uint64_t *strip_offsets,
    const uint64_t *strip_lengths,
    const int32_t *frame_strip_start,
    const int32_t *group_starts,
    const int32_t *group_ends,
    int n_groups,
    int raw_width,
    int raw_height,
    int eer_sampling,
    int rle_bits,
    int h_sub_bits,
    int v_sub_bits,
    const float *gain_mult,
    float *out,
    int n_threads
) {
    if (n_groups <= 0 || raw_width <= 0 || raw_height <= 0) {
        return -1;
    }
    if (eer_sampling != 1 && eer_sampling != 2) {
        return -2;
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_groups) n_threads = n_groups;
    if (n_threads > 32) n_threads = 32;

    eer_worker_arg_t args[32];
    pthread_t tids[32];

    for (int t = 0; t < n_threads; t++) {
        args[t].buf = buf;
        args[t].buf_len = buf_len;
        args[t].strip_offsets = strip_offsets;
        args[t].strip_lengths = strip_lengths;
        args[t].frame_strip_start = frame_strip_start;
        args[t].group_starts = group_starts;
        args[t].group_ends = group_ends;
        args[t].n_groups = n_groups;
        args[t].raw_width = raw_width;
        args[t].raw_height = raw_height;
        args[t].eer_sampling = eer_sampling;
        args[t].rle_bits = rle_bits;
        args[t].h_sub_bits = h_sub_bits;
        args[t].v_sub_bits = v_sub_bits;
        args[t].gain_mult = gain_mult;
        args[t].out = out;
        args[t].out_bf16 = NULL;
        args[t].out_ds2 = NULL;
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

int decode_eer_bf16_ds2_c(
    const uint8_t *buf,
    size_t buf_len,
    const uint64_t *strip_offsets,
    const uint64_t *strip_lengths,
    const int32_t *frame_strip_start,
    const int32_t *group_starts,
    const int32_t *group_ends,
    int n_groups,
    int raw_width,
    int raw_height,
    int eer_sampling,
    int rle_bits,
    int h_sub_bits,
    int v_sub_bits,
    const float *gain_mult,
    uint16_t *out_bf16,
    float *out_ds2,
    int n_threads
) {
    if (n_groups <= 0 || raw_width <= 0 || raw_height <= 0) {
        return -1;
    }
    if (eer_sampling != 1 && eer_sampling != 2) {
        return -2;
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_groups) n_threads = n_groups;
    if (n_threads > 32) n_threads = 32;

    eer_worker_arg_t args[32];
    pthread_t tids[32];

    for (int t = 0; t < n_threads; t++) {
        args[t].buf = buf;
        args[t].buf_len = buf_len;
        args[t].strip_offsets = strip_offsets;
        args[t].strip_lengths = strip_lengths;
        args[t].frame_strip_start = frame_strip_start;
        args[t].group_starts = group_starts;
        args[t].group_ends = group_ends;
        args[t].n_groups = n_groups;
        args[t].raw_width = raw_width;
        args[t].raw_height = raw_height;
        args[t].eer_sampling = eer_sampling;
        args[t].rle_bits = rle_bits;
        args[t].h_sub_bits = h_sub_bits;
        args[t].v_sub_bits = v_sub_bits;
        args[t].gain_mult = gain_mult;
        args[t].out = NULL;
        args[t].out_bf16 = out_bf16;
        args[t].out_ds2 = out_ds2;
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
    if os.environ.get("TT_CRYO_EER_NO_C", "0") == "1":
        return None
    cache_dir = Path(os.path.expanduser("~/.cache/tt-cryo"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(_C_SRC.encode("utf-8")).hexdigest()[:16]
    so_path = cache_dir / f"eer_decode_{digest}.so"
    if not so_path.is_file():
        fd, c_tmp = tempfile.mkstemp(prefix="eer_", suffix=".c", dir=str(cache_dir))
        so_tmp = c_tmp + ".so"
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(_C_SRC)
            cmd = [
                "gcc",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                "-pthread",
                c_tmp,
                "-o",
                so_tmp,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                return None
            os.replace(so_tmp, so_path)
        except Exception:
            try:
                os.unlink(so_tmp)
            except OSError:
                pass
            return None
        finally:
            try:
                os.unlink(c_tmp)
            except OSError:
                pass
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.decode_eer_ranges_c.argtypes = [
            ctypes.c_void_p,  # buf
            ctypes.c_size_t,  # buf_len
            ctypes.c_void_p,  # strip_offsets
            ctypes.c_void_p,  # strip_lengths
            ctypes.c_void_p,  # frame_strip_start
            ctypes.c_void_p,  # group_starts
            ctypes.c_void_p,  # group_ends
            ctypes.c_int,     # n_groups
            ctypes.c_int,     # raw_width
            ctypes.c_int,     # raw_height
            ctypes.c_int,     # eer_sampling
            ctypes.c_int,     # rle_bits
            ctypes.c_int,     # h_sub_bits
            ctypes.c_int,     # v_sub_bits
            ctypes.c_void_p,  # gain_mult
            ctypes.c_void_p,  # out
            ctypes.c_int,     # n_threads
        ]
        lib.decode_eer_ranges_c.restype = ctypes.c_int
        lib.decode_eer_bf16_ds2_c.argtypes = [
            ctypes.c_void_p,  # buf
            ctypes.c_size_t,  # buf_len
            ctypes.c_void_p,  # strip_offsets
            ctypes.c_void_p,  # strip_lengths
            ctypes.c_void_p,  # frame_strip_start
            ctypes.c_void_p,  # group_starts
            ctypes.c_void_p,  # group_ends
            ctypes.c_int,     # n_groups
            ctypes.c_int,     # raw_width
            ctypes.c_int,     # raw_height
            ctypes.c_int,     # eer_sampling
            ctypes.c_int,     # rle_bits
            ctypes.c_int,     # h_sub_bits
            ctypes.c_int,     # v_sub_bits
            ctypes.c_void_p,  # gain_mult
            ctypes.c_void_p,  # out_bf16
            ctypes.c_void_p,  # out_ds2
            ctypes.c_int,     # n_threads
        ]
        lib.decode_eer_bf16_ds2_c.restype = ctypes.c_int
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def _decode_eer_python(
    raw: bytes,
    frames: list[_EerFrameDesc],
    group_starts: tuple[int, ...],
    group_ends: tuple[int, ...],
    raw_width: int,
    raw_height: int,
    eer_sampling: int,
    rle_bits: int,
    h_sub_bits: int,
    v_sub_bits: int,
    gain_mult: np.ndarray | None,
) -> np.ndarray:
    """Pure-Python fallback decoder when gcc is unavailable."""
    n_groups = len(group_starts)
    out_w = raw_width * eer_sampling
    out_h = raw_height * eer_sampling
    out_pix = out_w * out_h
    raw_pix = raw_width * raw_height
    out = np.zeros((n_groups, out_pix), dtype=np.float32)
    max_rle = (1 << rle_bits) - 1
    sub_bits = h_sub_bits + v_sub_bits
    total_bits = rle_bits + sub_bits
    sub_mask = (1 << sub_bits) - 1
    sx_shift = max(0, h_sub_bits - 1)
    sy_shift = h_sub_bits + max(0, v_sub_bits - 1)

    for g in range(n_groups):
        out_g = out[g]
        for fi in range(group_starts[g], group_ends[g]):
            fd = frames[fi]
            if len(fd.strip_offsets) == 1:
                off = fd.strip_offsets[0]
                blob = raw[off : off + fd.strip_lengths[0]]
            else:
                blob = b"".join(
                    raw[o : o + n] for o, n in zip(fd.strip_offsets, fd.strip_lengths)
                )
            pos = 0
            bitbuf = 0
            bitcnt = 0
            idx = 0
            blen = len(blob)
            while pos < raw_pix:
                while bitcnt < total_bits and idx < blen:
                    bitbuf |= blob[idx] << bitcnt
                    bitcnt += 8
                    idx += 1
                if bitcnt < rle_bits:
                    break
                rle = bitbuf & max_rle
                if rle == max_rle:
                    bitbuf >>= rle_bits
                    bitcnt -= rle_bits
                    pos += max_rle
                else:
                    if bitcnt < total_bits:
                        break
                    sub = (bitbuf >> rle_bits) & sub_mask
                    bitbuf >>= total_bits
                    bitcnt -= total_bits
                    pos += rle
                    if pos < raw_pix:
                        if eer_sampling == 1:
                            out_g[pos] += 1.0
                        else:
                            y, x = divmod(pos, raw_width)
                            sx = ((sub >> sx_shift) & 1) if h_sub_bits > 0 else 0
                            sy = ((sub >> sy_shift) & 1) if v_sub_bits > 0 else 0
                            out_g[((y << 1) | sy) * out_w + ((x << 1) | sx)] += 1.0
                    pos += 1
        if gain_mult is not None:
            out_g *= gain_mult.ravel()
    return out.reshape((n_groups, out_h, out_w))


def read_eer(
    path: str | Path,
    *,
    eer_grouping: int | None = None,
    eer_sampling: int = 1,
    fmint_path: str | Path | None = None,
    fold_remainder: bool = True,
    gain_ref: np.ndarray | None = None,
    invert_gain: bool = True,
    normalize_gain: bool = False,
    threads: int = 4,
    timings: dict[str, float] | None = None,
) -> tuple[np.ndarray, EerHeader]:
    """Read and decode a Thermo Fisher ``.eer`` movie into ``(T, H, W)`` float32.

    Parameters
    ----------
    path:
        Path to the ``.eer`` file.
    eer_grouping:
        Number of raw EER frames summed per output dose fraction (ignored when
        ``fmint_path`` is provided). When ``None``, auto-groups movies with >80
        raw frames to ~40 fractions (``n_raw // 40``), otherwise ``1``.
    eer_sampling:
        Super-resolution factor: ``1`` (physical 4096x4096, default) or ``2``
        (2x super-resolution 8192x8192 using EER subpixel bits).
    fmint_path:
        Optional MotionCor3 ``fmint.txt`` file specifying variable frame grouping
        and per-raw-frame dose.
    fold_remainder:
        When ``True`` (MotionCor3 default), any trailing `< group_size` raw
        frames are folded into the final integrated fraction rather than dropped.
    gain_ref:
        Optional 2D gain reference array. If ``invert_gain=True`` (Falcon 4
        convention), multiplies by ``1 / gain_ref`` (zeroing ``gain_ref <= 0``);
        if ``invert_gain=False``, uses ``gain_ref`` directly as a pre-inverted
        multiplier.
    threads:
        CPU worker threads for the C pthread decoder (default 4).
    timings:
        Optional dict populated with ``disk_read_s`` and ``decode_gain_s``.
    """
    samp = int(eer_sampling)
    if samp not in (1, 2):
        raise ValueError(f"eer_sampling must be 1 or 2, got {eer_sampling}")

    t_io0 = time.perf_counter()
    raw = Path(path).read_bytes()
    t_io1 = time.perf_counter()

    frames = _extract_eer_frames(memoryview(raw))
    f0 = frames[0]
    raw_w, raw_h = f0.width, f0.height
    out_w, out_h = raw_w * samp, raw_h * samp
    n_raw = len(frames)

    frame_doses: tuple[float, ...] | None = None
    if fmint_path is not None:
        plan = parse_fmint(fmint_path, n_raw, fold_remainder=fold_remainder)
        group_starts = plan.group_starts
        group_ends = plan.group_ends
        frame_doses = plan.frame_doses
        grouping = group_ends[0] - group_starts[0]
        n_groups = len(group_starts)
    else:
        if eer_grouping is None:
            grouping = max(1, n_raw // 40) if n_raw > 80 else 1
        else:
            grouping = max(1, int(eer_grouping))
        if n_raw < grouping:
            grouping = n_raw
        n_groups = max(1, n_raw // grouping)
        starts_l = [g * grouping for g in range(n_groups)]
        ends_l = [(g + 1) * grouping for g in range(n_groups)]
        if fold_remainder and ends_l[-1] < n_raw:
            ends_l[-1] = n_raw
        group_starts = tuple(starts_l)
        group_ends = tuple(ends_l)

    gain_mult: np.ndarray | None = None
    if gain_ref is not None:
        g = np.asarray(gain_ref, dtype=np.float32)
        if g.ndim == 3:
            g = g[0]
        if g.shape != (out_h, out_w):
            gh, gw = g.shape
            if gh % out_h == 0 and gw % out_w == 0:
                blocks = g.reshape(out_h, gh // out_h, out_w, gw // out_w)
                zmask = (blocks <= 0.0).any(axis=(1, 3))
                g = blocks.mean(axis=(1, 3), dtype=np.float32)
                if invert_gain:
                    g[zmask] = 0.0
            elif out_h % gh == 0 and out_w % gw == 0:
                g = np.repeat(np.repeat(g, out_h // gh, axis=0), out_w // gw, axis=1)
            else:
                raise ValueError(
                    f"Gain shape {g.shape} incompatible with EER frame {(out_h, out_w)}"
                )
        if invert_gain:
            gain_mult = np.zeros((out_h, out_w), dtype=np.float32)
            pos = g > 0.0
            if np.any(pos):
                med = float(np.median(g[pos]))
                valid = g >= (0.05 * med)
                scale = med if normalize_gain else 1.0
                gain_mult[valid] = np.float32(scale) / g[valid]
        else:
            gain_mult = np.ascontiguousarray(g, dtype=np.float32)

    n_used = max(group_ends)
    lib = _get_c_lib()
    if lib is not None:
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
        g_starts_arr = np.asarray(group_starts, dtype=np.int32)
        g_ends_arr = np.asarray(group_ends, dtype=np.int32)
        raw_arr = np.frombuffer(raw, dtype=np.uint8)
        out = np.empty((n_groups, out_h, out_w), dtype=np.float32)

        rc = lib.decode_eer_ranges_c(
            raw_arr.ctypes.data,
            len(raw),
            strip_offsets.ctypes.data,
            strip_lengths.ctypes.data,
            frame_strip_start.ctypes.data,
            g_starts_arr.ctypes.data,
            g_ends_arr.ctypes.data,
            n_groups,
            raw_w,
            raw_h,
            samp,
            f0.rle_bits,
            f0.horz_sub_bits,
            f0.vert_sub_bits,
            gain_mult.ctypes.data if gain_mult is not None else 0,
            out.ctypes.data,
            max(1, int(threads)),
        )
        if rc != 0:
            raise RuntimeError(f"Native C EER decoder returned error {rc}")
    else:
        out = _decode_eer_python(
            raw,
            frames,
            group_starts,
            group_ends,
            raw_w,
            raw_h,
            samp,
            f0.rle_bits,
            f0.horz_sub_bits,
            f0.vert_sub_bits,
            gain_mult,
        )

    t_dec1 = time.perf_counter()
    if timings is not None:
        timings["disk_read_s"] = t_io1 - t_io0
        timings["decode_gain_s"] = t_dec1 - t_io1

    hdr = EerHeader(
        width=out_w,
        height=out_h,
        n_raw_frames=n_raw,
        compression=f0.compression,
        rle_bits=f0.rle_bits,
        horz_sub_bits=f0.horz_sub_bits,
        vert_sub_bits=f0.vert_sub_bits,
        eer_grouping=grouping,
        eer_sampling=samp,
        n_grouped_frames=n_groups,
        frame_doses=frame_doses,
    )
    return out, hdr


def read_eer_bf16_ds2(
    path: str | Path,
    *,
    eer_grouping: int | None = None,
    eer_sampling: int = 1,
    fmint_path: str | Path | None = None,
    fold_remainder: bool = True,
    gain_ref: np.ndarray | None = None,
    invert_gain: bool = True,
    normalize_gain: bool = False,
    threads: int = 4,
    want_ds2: bool = True,
    out_bf16_buf: np.ndarray | None = None,
    out_ds2_buf: np.ndarray | None = None,
    timings: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, EerHeader]:
    """Fast-path EER decoder emitting BF16 (as uint16) + 2x2 downsampled float32.

    Decodes sparse electron events with on-the-fly gain multiplication, sparse
    hit-only float32->bfloat16 conversion, and simultaneous 2x2 box downsampling.
    Pass reusable ``out_bf16_buf`` / ``out_ds2_buf`` arrays to avoid per-movie
    OS page faults across multi-chip streaming workers.
    """
    samp = int(eer_sampling)
    if samp not in (1, 2):
        raise ValueError(f"eer_sampling must be 1 or 2, got {eer_sampling}")

    t_io0 = time.perf_counter()
    raw = Path(path).read_bytes()
    t_io1 = time.perf_counter()

    frames = _extract_eer_frames(memoryview(raw))
    f0 = frames[0]
    raw_w, raw_h = f0.width, f0.height
    out_w, out_h = raw_w * samp, raw_h * samp
    n_raw = len(frames)

    frame_doses: tuple[float, ...] | None = None
    if fmint_path is not None:
        plan = parse_fmint(fmint_path, n_raw, fold_remainder=fold_remainder)
        group_starts = plan.group_starts
        group_ends = plan.group_ends
        frame_doses = plan.frame_doses
        grouping = group_ends[0] - group_starts[0]
        n_groups = len(group_starts)
    else:
        if eer_grouping is None:
            grouping = max(1, n_raw // 40) if n_raw > 80 else 1
        else:
            grouping = max(1, int(eer_grouping))
        if n_raw < grouping:
            grouping = n_raw
        n_groups = max(1, n_raw // grouping)
        starts_l = [g * grouping for g in range(n_groups)]
        ends_l = [(g + 1) * grouping for g in range(n_groups)]
        if fold_remainder and ends_l[-1] < n_raw:
            ends_l[-1] = n_raw
        group_starts = tuple(starts_l)
        group_ends = tuple(ends_l)

    gain_mult: np.ndarray | None = None
    if gain_ref is not None:
        g = np.asarray(gain_ref, dtype=np.float32)
        if g.ndim == 3:
            g = g[0]
        if g.shape != (out_h, out_w):
            gh, gw = g.shape
            if gh % out_h == 0 and gw % out_w == 0:
                blocks = g.reshape(out_h, gh // out_h, out_w, gw // out_w)
                zmask = (blocks <= 0.0).any(axis=(1, 3))
                g = blocks.mean(axis=(1, 3), dtype=np.float32)
                if invert_gain:
                    g[zmask] = 0.0
            elif out_h % gh == 0 and out_w % gw == 0:
                g = np.repeat(np.repeat(g, out_h // gh, axis=0), out_w // gw, axis=1)
            else:
                raise ValueError(f"Gain shape {g.shape} incompatible with EER frame {(out_h, out_w)}")
        if invert_gain:
            gain_mult = np.zeros((out_h, out_w), dtype=np.float32)
            pos = g > 0.0
            if np.any(pos):
                med = float(np.median(g[pos]))
                valid = g >= (0.05 * med)
                scale = med if normalize_gain else 1.0
                gain_mult[valid] = np.float32(scale) / g[valid]
        else:
            gain_mult = np.ascontiguousarray(g, dtype=np.float32)

    ds2_h, ds2_w = out_h // 2, out_w // 2
    lib = _get_c_lib()
    if lib is not None and (out_h % 2 == 0) and (out_w % 2 == 0):
        n_used = max(group_ends)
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
        g_starts_arr = np.asarray(group_starts, dtype=np.int32)
        g_ends_arr = np.asarray(group_ends, dtype=np.int32)
        raw_arr = np.frombuffer(raw, dtype=np.uint8)

        if (
            out_bf16_buf is not None
            and out_bf16_buf.dtype == np.uint16
            and out_bf16_buf.shape == (n_groups, out_h, out_w)
            and out_bf16_buf.flags.c_contiguous
        ):
            out_bf16 = out_bf16_buf
        else:
            out_bf16 = np.empty((n_groups, out_h, out_w), dtype=np.uint16)

        out_ds2: np.ndarray | None
        if not want_ds2:
            out_ds2 = None
        elif (
            out_ds2_buf is not None
            and out_ds2_buf.dtype == np.float32
            and out_ds2_buf.shape == (n_groups, ds2_h, ds2_w)
            and out_ds2_buf.flags.c_contiguous
        ):
            out_ds2 = out_ds2_buf
        else:
            out_ds2 = np.empty((n_groups, ds2_h, ds2_w), dtype=np.float32)

        rc = lib.decode_eer_bf16_ds2_c(
            raw_arr.ctypes.data,
            len(raw),
            strip_offsets.ctypes.data,
            strip_lengths.ctypes.data,
            frame_strip_start.ctypes.data,
            g_starts_arr.ctypes.data,
            g_ends_arr.ctypes.data,
            n_groups,
            raw_w,
            raw_h,
            samp,
            f0.rle_bits,
            f0.horz_sub_bits,
            f0.vert_sub_bits,
            gain_mult.ctypes.data if gain_mult is not None else 0,
            out_bf16.ctypes.data,
            out_ds2.ctypes.data if out_ds2 is not None else 0,
            max(1, int(threads)),
        )
        if rc != 0:
            raise RuntimeError(f"Native C EER BF16 decoder returned error {rc}")
    else:
        f32_arr, hdr_fb = read_eer(
            path,
            eer_grouping=eer_grouping,
            eer_sampling=eer_sampling,
            fmint_path=fmint_path,
            fold_remainder=fold_remainder,
            gain_ref=gain_ref,
            invert_gain=invert_gain,
            normalize_gain=normalize_gain,
            threads=threads,
            timings=timings,
        )
        u32 = f32_arr.view(np.uint32)
        lsb = (u32 >> 16) & np.uint32(1)
        out_bf16 = np.ascontiguousarray(((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16))
        out_ds2 = np.ascontiguousarray(
            f32_arr.reshape(n_groups, ds2_h, 2, ds2_w, 2).mean(axis=(2, 4), dtype=np.float32)
        )
        return out_bf16, out_ds2, hdr_fb

    t_dec1 = time.perf_counter()
    if timings is not None:
        timings["disk_read_s"] = t_io1 - t_io0
        timings["decode_gain_s"] = t_dec1 - t_io1

    hdr = EerHeader(
        width=out_w,
        height=out_h,
        n_raw_frames=n_raw,
        compression=f0.compression,
        rle_bits=f0.rle_bits,
        horz_sub_bits=f0.horz_sub_bits,
        vert_sub_bits=f0.vert_sub_bits,
        eer_grouping=grouping,
        eer_sampling=samp,
        n_grouped_frames=n_groups,
        frame_doses=frame_doses,
    )
    return out_bf16, out_ds2, hdr


def write_synthetic_eer(
    path: str | Path,
    counts: np.ndarray,
    *,
    compression: int = EER_COMPRESSION_7BIT,
    bigtiff: bool = False,
    subpixel_code: int = 0,
) -> Path:
    """Encode a 3D integer electron-count movie ``(T, H, W)`` as a valid EER file.

    Useful for deterministic unit testing of the EER decoder without external
    datasets. Each non-zero pixel emits one electron event per raw frame with
    the given 4-bit ``subpixel_code`` (bits 0..1 = X subpixel, bits 2..3 = Y).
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
    sub_val = int(subpixel_code) & ((1 << sub_bits) - 1)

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
            bitbuf |= (gap | (sub_val << rle_bits)) << bitcnt
            bitcnt += rle_bits + sub_bits
            while bitcnt >= 8:
                buf.append(bitbuf & 0xFF)
                bitbuf >>= 8
                bitcnt -= 8
            prev = pos + 1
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
        out.extend(struct.pack("<2sHI", b"II", 42, 8))
        n_tags = 5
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

    out_path = Path(path)
    out_path.write_bytes(bytes(out))
    return out_path
