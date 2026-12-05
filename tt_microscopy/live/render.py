"""Pure-Python/NumPy PNG renderer for micrographs, 2D FFT power spectra, and 2D class galleries."""

from __future__ import annotations

import base64
import struct
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from tt_microscopy.io.mrc import read_mrc
from tt_microscopy.io.star import read_star

_PNG_CACHE_LOCK = threading.Lock()
_PNG_CACHE: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
_PNG_CACHE_MAX = 64


def _cache_get(key: tuple[Any, ...]) -> bytes | None:
    with _PNG_CACHE_LOCK:
        val = _PNG_CACHE.get(key)
        if val is not None:
            _PNG_CACHE.move_to_end(key)
        return val


def _cache_put(key: tuple[Any, ...], val: bytes) -> None:
    with _PNG_CACHE_LOCK:
        _PNG_CACHE[key] = val
        _PNG_CACHE.move_to_end(key)
        while len(_PNG_CACHE) > _PNG_CACHE_MAX:
            _PNG_CACHE.popitem(last=False)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _resize_nearest_or_area(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy area/block-averaging downsampler with nearest fallback (zero SciPy/Pillow)."""
    in_h, in_w = arr.shape
    if in_h == out_h and in_w == out_w:
        return arr

    # Block-average when shrinking by >= 2x to suppress high-frequency cryo-EM shot noise aliasing
    if in_h >= out_h * 2 and in_w >= out_w * 2:
        bh = in_h // out_h
        bw = in_w // out_w
        trimmed = arr[: bh * out_h, : bw * out_w]
        return trimmed.reshape(out_h, bh, out_w, bw).mean(axis=(1, 3)).astype(np.float32)

    y_idx = np.linspace(0, in_h - 1, out_h).astype(np.int64)
    x_idx = np.linspace(0, in_w - 1, out_w).astype(np.int64)
    return arr[np.ix_(y_idx, x_idx)]


def _fit_dimensions(in_h: int, in_w: int, target_size: int) -> tuple[int, int]:
    """Preserve aspect ratio while bounding the larger side to ``target_size``."""
    max_dim = max(in_h, in_w)
    if max_dim <= target_size:
        return in_h, in_w
    scale = float(target_size) / float(max_dim)
    return max(1, int(round(in_h * scale))), max(1, int(round(in_w * scale)))


def encode_grayscale_png(
    image: np.ndarray,
    *,
    target_size: int | None = None,
    preserve_aspect: bool = False,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> bytes:
    """Encode a 2D float/uint8 array into an 8-bit grayscale PNG byte string."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image array, got shape {arr.shape}")

    if target_size is not None and target_size > 0:
        if preserve_aspect:
            out_h, out_w = _fit_dimensions(arr.shape[0], arr.shape[1], target_size)
        else:
            out_h, out_w = target_size, target_size
        if arr.shape[0] != out_h or arr.shape[1] != out_w:
            arr = _resize_nearest_or_area(arr, out_h, out_w)

    finite = np.isfinite(arr)
    if not finite.any():
        u8 = np.zeros(arr.shape, dtype=np.uint8)
    else:
        vals = arr[finite]
        lo = float(np.percentile(vals, p_low))
        hi = float(np.percentile(vals, p_high))
        if hi <= lo + 1e-8:
            lo = float(vals.min())
            hi = float(vals.max())
        if hi <= lo + 1e-8:
            u8 = np.full(arr.shape, 128, dtype=np.uint8)
        else:
            scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
            scaled = np.where(finite, scaled, 0.0)
            u8 = (scaled * 255.0 + 0.5).astype(np.uint8)

    height, width = u8.shape
    raw_rows = b"".join(b"\x00" + u8[y].tobytes() for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )


def image_to_data_url(image: np.ndarray, *, target_size: int = 96) -> str:
    """Render a 2D image array to a ``data:image/png;base64,...`` string."""
    png = encode_grayscale_png(image, target_size=target_size)
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def render_mrcs_gallery(
    mrcs_path: str | Path,
    *,
    target_size: int = 96,
    max_classes: int = 100,
) -> list[str]:
    """Read a 2D class stack (``.mrcs`` or ``.mrc``) and return base64 PNG data URLs."""
    path = Path(mrcs_path)
    if not path.is_file():
        return []
    data, _ = read_mrc(path)
    if data.ndim == 2:
        stack = data[np.newaxis, :, :]
    else:
        stack = data
    urls: list[str] = []
    for idx in range(min(stack.shape[0], max_classes)):
        urls.append(image_to_data_url(stack[idx], target_size=target_size))
    return urls


def render_micrograph_png(
    path: str | Path,
    *,
    target_size: int = 512,
    p_low: float = 1.5,
    p_high: float = 98.5,
) -> bytes:
    """Render a cryo-EM micrograph MRC to a contrast-stretched, downsampled 8-bit PNG (LRU-cached)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Micrograph not found: {p}")
    st = p.stat()
    key = ("mic", str(p.resolve()), st.st_mtime_ns, int(target_size), float(p_low), float(p_high))
    cached = _cache_get(key)
    if cached is not None:
        return cached

    data, _ = read_mrc(p)
    img = data[0] if data.ndim == 3 else data
    png = encode_grayscale_png(
        img,
        target_size=target_size,
        preserve_aspect=True,
        p_low=p_low,
        p_high=p_high,
    )
    _cache_put(key, png)
    return png


def render_fft_power_spectrum_png(
    path: str | Path,
    *,
    target_size: int = 384,
) -> bytes:
    """Render a log-magnitude 2D FFT power spectrum PNG with DC suppression so Thon rings pop."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Micrograph not found: {p}")
    st = p.stat()
    key = ("fft", str(p.resolve()), st.st_mtime_ns, int(target_size))
    cached = _cache_get(key)
    if cached is not None:
        return cached

    data, _ = read_mrc(p)
    img = (data[0] if data.ndim == 3 else data).astype(np.float32, copy=False)
    h, w = img.shape
    box = min(1024, h, w)
    y0 = (h - box) // 2
    x0 = (w - box) // 2
    crop = img[y0 : y0 + box, x0 : x0 + box]
    crop = crop - float(np.mean(crop))

    win_y = np.hanning(box).astype(np.float32)[:, None]
    win_x = np.hanning(box).astype(np.float32)[None, :]
    fft2 = np.fft.fftshift(np.fft.fft2(crop * win_y * win_x))
    log_ps = np.log1p(np.abs(fft2).astype(np.float32) ** 2)

    # Suppress central DC spike so Thon rings carry full dynamic range
    cy, cx = box // 2, box // 2
    yy, xx = np.ogrid[:box, :box]
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    dc_r = max(3, box // 64)
    ring_mask = (r2 >= (dc_r + 1) ** 2) & (r2 <= (dc_r * 3) ** 2)
    fill_val = float(np.median(log_ps[ring_mask])) if ring_mask.any() else float(np.median(log_ps))
    log_ps[r2 <= dc_r * dc_r] = fill_val

    # Light 3x3 separable box smoothing suppresses FFT speckle so Thon rings read cleanly
    if box >= 16:
        sm = np.pad(log_ps, 1, mode="edge")
        sm = (sm[:-2, :] + sm[1:-1, :] + sm[2:, :]) / 3.0
        log_ps = ((sm[:, :-2] + sm[:, 1:-1] + sm[:, 2:]) / 3.0).astype(np.float32)

    png = encode_grayscale_png(
        log_ps,
        target_size=target_size,
        preserve_aspect=False,
        p_low=5.0,
        p_high=99.2,
    )
    _cache_put(key, png)
    return png


def _read_mrc_dims(path: str | Path) -> tuple[int, int] | None:
    """Read (width, height) from the first 8 bytes of an MRC2014 header without loading pixel data."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            hdr = fh.read(12)
        if len(hdr) < 8:
            return None
        nx, ny = struct.unpack("<ii", hdr[:8])
        if nx > 0 and ny > 0:
            return int(nx), int(ny)
    except OSError:
        pass
    return None


def read_pick_coords(
    coords_path: str | Path,
    *,
    img_width: int | None = None,
    img_height: int | None = None,
    micrograph_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read Topaz/RELION STAR pick coordinates as normalized ``[x_frac, y_frac, score]`` triples."""
    cp = Path(coords_path)
    if not cp.is_file():
        return {"width": img_width or 0, "height": img_height or 0, "picks": []}

    width = int(img_width) if img_width else 0
    height = int(img_height) if img_height else 0
    if (width <= 0 or height <= 0) and micrograph_path is not None:
        dims = _read_mrc_dims(micrograph_path)
        if dims is not None:
            width, height = dims

    blocks = read_star(cp)
    cblock = next((b for b in blocks.values() if b.rows), None)
    if cblock is None:
        return {"width": width, "height": height, "picks": []}

    raw_pts: list[tuple[float, float, float]] = []
    for row in cblock.rows:
        try:
            x = float(row.get("_rlnCoordinateX", 0.0))
            y = float(row.get("_rlnCoordinateY", 0.0))
            score = float(row.get("_rlnAutopickFigureOfMerit", 0.0))
        except (TypeError, ValueError):
            continue
        raw_pts.append((x, y, score))

    if width <= 0 or height <= 0:
        max_x = max((pt[0] for pt in raw_pts), default=1.0)
        max_y = max((pt[1] for pt in raw_pts), default=1.0)
        width = max(1, int(round(max_x + 1.0)))
        height = max(1, int(round(max_y + 1.0)))

    picks = [
        [
            round(max(0.0, min(1.0, x / float(width))), 5),
            round(max(0.0, min(1.0, y / float(height))), 5),
            round(score, 4),
        ]
        for x, y, score in raw_pts
    ]
    return {"width": width, "height": height, "picks": picks}
