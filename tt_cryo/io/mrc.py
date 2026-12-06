"""Pure-Python/NumPy MRC2014 reader and writer for 2D images, stacks, and 3D volumes."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HEADER_SIZE = 1024

_MODE_TO_DTYPE: dict[int, np.dtype] = {
    0: np.dtype("<i1"),
    1: np.dtype("<i2"),
    2: np.dtype("<f4"),
    6: np.dtype("<u2"),
    12: np.dtype("<f2"),
}

_DTYPE_TO_MODE: dict[np.dtype, int] = {
    np.dtype("int8"): 0,
    np.dtype("int16"): 1,
    np.dtype("float32"): 2,
    np.dtype("uint16"): 6,
    np.dtype("float16"): 12,
}


@dataclass(frozen=True)
class MrcHeader:
    """Key metadata fields from the 1024-byte MRC2014 header."""

    nx: int
    ny: int
    nz: int
    mode: int
    voxel_size: tuple[float, float, float]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    nsymbt: int = 0


def read_mrc(path: str | Path) -> tuple[np.ndarray, MrcHeader]:
    """Read an MRC2014 file and return ``(data, header)``.

    Data shape is ``(ny, nx)`` when ``nz == 1`` and ``(nz, ny, nx)`` otherwise.
    """
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER_SIZE:
        raise ValueError(f"MRC file too small ({len(raw)} bytes): {path}")

    nx, ny, nz, mode = struct.unpack_from("<4i", raw, 0)
    if mode not in _MODE_TO_DTYPE:
        raise ValueError(f"Unsupported MRC mode {mode} in {path}")
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"Invalid MRC dimensions ({nx}, {ny}, {nz}) in {path}")

    mx, my, mz = struct.unpack_from("<3i", raw, 28)
    xlen, ylen, zlen = struct.unpack_from("<3f", raw, 40)
    nsymbt = struct.unpack_from("<i", raw, 92)[0]
    origin = struct.unpack_from("<3f", raw, 196)

    vx = xlen / mx if mx > 0 and xlen > 0 else 1.0
    vy = ylen / my if my > 0 and ylen > 0 else 1.0
    vz = zlen / mz if mz > 0 and zlen > 0 else 1.0

    header = MrcHeader(
        nx=nx,
        ny=ny,
        nz=nz,
        mode=mode,
        voxel_size=(vx, vy, vz),
        origin=origin,
        nsymbt=nsymbt,
    )

    dtype = _MODE_TO_DTYPE[mode]
    offset = _HEADER_SIZE + max(0, nsymbt)
    count = nx * ny * nz
    expected_bytes = count * dtype.itemsize
    if len(raw) < offset + expected_bytes:
        raise ValueError(
            f"Truncated MRC payload in {path}: need {offset + expected_bytes} bytes, got {len(raw)}"
        )

    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=offset).copy()
    if nz == 1:
        arr = arr.reshape((ny, nx))
    else:
        arr = arr.reshape((nz, ny, nx))
    return arr, header


def write_mrc(
    path: str | Path,
    data: np.ndarray,
    voxel_size: float | tuple[float, float, float] = 1.0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Write a 2D or 3D NumPy array to an MRC2014 file."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        nz = 1
        ny, nx = arr.shape
    elif arr.ndim == 3:
        nz, ny, nx = arr.shape
    else:
        raise ValueError(f"MRC expects a 2D or 3D array, got shape {arr.shape}")

    base_dtype = np.dtype(arr.dtype.name)
    if base_dtype not in _DTYPE_TO_MODE:
        arr = arr.astype(np.float32, copy=False)
        base_dtype = np.dtype("float32")
    mode = _DTYPE_TO_MODE[base_dtype]
    le_arr = np.ascontiguousarray(arr, dtype=_MODE_TO_DTYPE[mode])

    if isinstance(voxel_size, (int, float)):
        vx = vy = vz = float(voxel_size)
    else:
        vx, vy, vz = (float(v) for v in voxel_size)

    f64 = le_arr.astype(np.float64, copy=False)
    dmin = float(f64.min()) if f64.size else 0.0
    dmax = float(f64.max()) if f64.size else 0.0
    dmean = float(f64.mean()) if f64.size else 0.0
    rms = float(f64.std()) if f64.size else 0.0

    hdr = bytearray(_HEADER_SIZE)
    struct.pack_into("<10i", hdr, 0, nx, ny, nz, mode, 0, 0, 0, nx, ny, nz)
    struct.pack_into("<6f", hdr, 40, nx * vx, ny * vy, nz * vz, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)  # mapc, mapr, maps
    struct.pack_into("<3f", hdr, 76, dmin, dmax, dmean)
    struct.pack_into("<2i", hdr, 88, 1 if nz > 1 else 0, 0)  # ispg, nsymbt
    hdr[104:108] = b"MRC "  # exttyp
    struct.pack_into("<i", hdr, 108, 20140)  # nversion (MRC2014)
    struct.pack_into("<3f", hdr, 196, float(origin[0]), float(origin[1]), float(origin[2]))
    hdr[208:212] = b"MAP "
    hdr[212:216] = bytes([0x44, 0x44, 0x00, 0x00])  # little-endian IEEE machst
    struct.pack_into("<f", hdr, 216, rms)
    struct.pack_into("<i", hdr, 220, 0)  # nlabl

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(hdr)
        fh.write(le_arr.tobytes())
    return out_path
