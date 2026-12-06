"""Unit tests for native Thermo Fisher EER decoding, gain correction, and MotionCor3 EER flow."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from tt_microscopy.io.eer import (
    EER_COMPRESSION_7BIT,
    EER_COMPRESSION_8BIT,
    load_gain_ref,
    read_eer,
    read_eer_header,
    write_synthetic_eer,
)
from tt_microscopy.io.mrc import read_mrc, write_mrc
from tt_microscopy.preprocess.motioncorr import run_motioncorr


def _write_uncompressed_tiff_f32(path: Path, arr: np.ndarray) -> Path:
    h, w = arr.shape
    payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    n_tags = 8
    ifd_off = 8
    data_off = ifd_off + 2 + n_tags * 12 + 4
    out = bytearray()
    out.extend(struct.pack("<2sHI", b"II", 42, ifd_off))
    out.extend(struct.pack("<H", n_tags))
    out.extend(struct.pack("<HHII", 256, 4, 1, w))
    out.extend(struct.pack("<HHII", 257, 4, 1, h))
    out.extend(struct.pack("<HHII", 258, 3, 1, 32))
    out.extend(struct.pack("<HHII", 259, 3, 1, 1))
    out.extend(struct.pack("<HHII", 273, 4, 1, data_off))
    out.extend(struct.pack("<HHII", 278, 4, 1, h))
    out.extend(struct.pack("<HHII", 279, 4, 1, len(payload)))
    out.extend(struct.pack("<HHII", 339, 3, 1, 3))
    out.extend(struct.pack("<I", 0))
    out.extend(payload)
    path.write_bytes(bytes(out))
    return path


@pytest.mark.parametrize("compression", [EER_COMPRESSION_7BIT, EER_COMPRESSION_8BIT])
@pytest.mark.parametrize("bigtiff", [False, True])
def test_eer_decode_c_matches_python_and_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: int, bigtiff: bool
) -> None:
    rng = np.random.default_rng(123 + compression + int(bigtiff))
    # Sparse electron events matching real Falcon 4 occupancy (~2%)
    raw_counts = (rng.random((10, 64, 96)) < 0.02).astype(np.uint8)
    eer_path = tmp_path / f"sample_{compression}_{int(bigtiff)}.eer"
    write_synthetic_eer(eer_path, raw_counts, compression=compression, bigtiff=bigtiff)

    hdr = read_eer_header(eer_path)
    assert hdr.width == 96
    assert hdr.height == 64
    assert hdr.n_raw_frames == 10
    assert hdr.compression == compression

    # Decode with C accelerator (grouping=3 -> 3 groups, trailing frame 9 dropped)
    timings: dict[str, float] = {}
    out_c, hdr_c = read_eer(eer_path, eer_grouping=3, threads=2, timings=timings)
    assert hdr_c.n_grouped_frames == 3
    assert out_c.shape == (3, 64, 96)
    assert timings["disk_read_s"] >= 0.0
    assert timings["decode_gain_s"] >= 0.0

    expected = np.stack(
        [raw_counts[3 * g : 3 * (g + 1)].sum(axis=0, dtype=np.float32) for g in range(3)],
        axis=0,
    )
    np.testing.assert_array_equal(out_c, expected)

    # Pure-Python fallback must match bit-for-bit
    monkeypatch.setenv("TT_MICROSCOPY_EER_NO_C", "1")
    import tt_microscopy.io.eer as eer_mod

    monkeypatch.setattr(eer_mod, "_LIB_LOADED", False)
    monkeypatch.setattr(eer_mod, "_LIB", None)
    out_py, _ = read_eer(eer_path, eer_grouping=3, threads=1)
    np.testing.assert_array_equal(out_py, expected)


def test_gain_ref_downsample_and_invert(tmp_path: Path) -> None:
    # 2x super-res MRC gain with a defective 2x2 block of zeros and a partial-zero defect
    gain_2x = np.full((128, 128), 2.0, dtype=np.float32)
    gain_2x[0:2, 0:2] = 0.0
    gain_2x[2, 2] = 0.0  # single zero subpixel in 2x2 block should mask pixel (1, 1)
    gain_mrc = tmp_path / "gain_8k.mrc"
    write_mrc(gain_mrc, gain_2x)

    gm = load_gain_ref(gain_mrc, target_shape=(64, 64), invert=True, normalize=False)
    assert gm.shape == (64, 64)
    assert gm[0, 0] == 0.0
    assert gm[1, 1] == 0.0
    np.testing.assert_allclose(gm[2:, 2:], 0.5, rtol=1e-6)

    # Normalized inverted gain (default for Falcon 4 EER) has median 1.0
    gm_norm = load_gain_ref(gain_mrc, target_shape=(64, 64), invert=True)
    assert gm_norm[0, 0] == 0.0
    np.testing.assert_allclose(gm_norm[2:, 2:], 1.0, rtol=1e-6)

    # Uncompressed float32 .gain TIFF
    gain_tif = tmp_path / "falcon4.gain"
    _write_uncompressed_tiff_f32(gain_tif, np.full((64, 64), 4.0, dtype=np.float32))
    gm_tif = load_gain_ref(gain_tif, target_shape=(64, 64), invert=True, normalize=False)
    np.testing.assert_allclose(gm_tif, 0.25, rtol=1e-6)


def test_run_motioncorr_eer_directory_cpu_overlapped(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    movies_dir = tmp_path / "movies"
    movies_dir.mkdir()

    # Create 2 synthetic EER movies (12 raw frames, grouped by 3 -> 4 fractions)
    for idx in range(2):
        counts = (rng.random((12, 64, 64)) < 0.08).astype(np.uint8)
        write_synthetic_eer(movies_dir / f"m{idx}.mrc.eer", counts)

    gain_path = tmp_path / "gain.mrc"
    write_mrc(gain_path, np.full((128, 128), 1.5, dtype=np.float32))

    out_dir = tmp_path / "out"
    res = run_motioncorr(
        movies_dir,
        out_dir,
        backend="cpu",
        patch_x=1,
        patch_y=1,
        dose_per_frame=1.0,
        pixel_size_angstrom=1.0,
        gain_path=gain_path,
        eer_grouping=3,
        eer_threads=2,
    )
    assert res["status"] == "ok"
    assert res["movies_found"] == 2
    assert len(res["movies"]) == 2
    for rec in res["movies"]:
        assert rec["frames"] == 4
        assert rec["shape"] == [64, 64]
        assert Path(rec["sum_mrc"]).is_file()
        assert Path(rec["dose_weighted_mrc"]).is_file()
        st = rec["stage_timings_s"]
        assert set(st.keys()) == {"disk_read_s", "decode_gain_s", "compute_s", "mrc_write_s"}
        arr, _ = read_mrc(rec["dose_weighted_mrc"])
        assert arr.shape == (64, 64)
        assert np.all(np.isfinite(arr))
