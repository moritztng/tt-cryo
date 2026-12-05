"""Pure-Python/NumPy PNG renderer for 2D class average galleries (zero Pillow dependency)."""

from __future__ import annotations

import base64
import struct
import zlib
from pathlib import Path

import numpy as np

from tt_microscopy.io.mrc import read_mrc


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_grayscale_png(image: np.ndarray, *, target_size: int | None = None) -> bytes:
    """Encode a 2D float/uint8 array into an 8-bit grayscale PNG byte string."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image array, got shape {arr.shape}")

    if target_size is not None and target_size > 0 and (arr.shape[0] != target_size or arr.shape[1] != target_size):
        arr = _resize_nearest_or_area(arr, target_size, target_size)

    finite = np.isfinite(arr)
    if not finite.any():
        u8 = np.zeros(arr.shape, dtype=np.uint8)
    else:
        vals = arr[finite]
        lo = float(np.percentile(vals, 2.0))
        hi = float(np.percentile(vals, 98.0))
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


def _resize_nearest_or_area(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Simple NumPy resampling for thumbnails without SciPy or Pillow."""
    in_h, in_w = arr.shape
    y_idx = np.linspace(0, in_h - 1, out_h).astype(np.int64)
    x_idx = np.linspace(0, in_w - 1, out_w).astype(np.int64)
    return arr[np.ix_(y_idx, x_idx)]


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
