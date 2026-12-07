"""Tests for native EER, TIFF, FmIntFile, gain reference (.mrc/.gain/.dm4), and defect I/O."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from tt_cryo.cli import main as cli_main
from tt_cryo.io.eer import (
    EerHeader,
    FmIntPlan,
    _decode_eer_python,
    _extract_eer_frames,
    _read_dm4_2d,
    load_gain_ref,
    parse_fmint,
    read_eer,
    read_eer_header,
    read_tiff_movie,
    write_synthetic_eer,
)
from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.preprocess.motioncorr import (
    _resolve_fm_ref,
    _smooth_shifts_mc3,
    dose_weight_filter,
)


def _write_uncompressed_tiff(path: Path, stack: np.ndarray) -> None:
    """Write a minimal multi-page uncompressed ClassicTIFF (float32 or uint16)."""
    arr = np.asarray(stack)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n_pages, h, w = arr.shape
    if arr.dtype == np.float32:
        bps, sf = 32, 3
    elif arr.dtype == np.uint16:
        bps, sf = 16, 1
    else:
        arr = arr.astype(np.float32)
        bps, sf = 32, 3

    out = bytearray(b"II*\x00" + struct.pack("<I", 8))
    for i in range(n_pages):
        raw = arr[i].tobytes()
        ifd_off = len(out)
        n_entries = 9
        data_off = ifd_off + 2 + n_entries * 12 + 4
        next_ifd = data_off + len(raw) if i + 1 < n_pages else 0
        entries = [
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 1, bps),
            (259, 3, 1, 1),
            (273, 4, 1, data_off),
            (277, 3, 1, 1),
            (278, 4, 1, h),
            (279, 4, 1, len(raw)),
            (339, 3, 1, sf),
        ]
        out.extend(struct.pack("<H", n_entries))
        for tag, dtype, count, val in entries:
            out.extend(struct.pack("<HHII", tag, dtype, count, val))
        out.extend(struct.pack("<I", next_ifd))
        out.extend(raw)
    path.write_bytes(bytes(out))


def _write_minimal_dm4(path: Path, img: np.ndarray) -> None:
    """Write a minimal valid big-endian DM4 file containing a 2D float32 image."""
    arr = np.asarray(img, dtype="<f4")
    h, w = arr.shape
    raw_bytes = arr.tobytes()

    def _tag_scalar(name: str, dm_type: int, val_bytes: bytes) -> bytes:
        nb = name.encode("ascii")
        body = b"%%%%" + struct.pack(">QQ", 1, dm_type) + val_bytes
        return struct.pack(">BH", 21, len(nb)) + nb + struct.pack(">Q", len(body)) + body

    def _tag_array(name: str, elem_type: int, count: int, payload: bytes) -> bytes:
        nb = name.encode("ascii")
        body = b"%%%%" + struct.pack(">QQQQ", 3, 20, elem_type, count) + payload
        return struct.pack(">BH", 21, len(nb)) + nb + struct.pack(">Q", len(body)) + body

    def _group(name: str, children: list[bytes]) -> bytes:
        nb = name.encode("ascii")
        inner = struct.pack(">BBQ", 0, 0, len(children)) + b"".join(children)
        return struct.pack(">BH", 20, len(nb)) + nb + struct.pack(">Q", len(inner)) + inner

    dims = _group("Dimensions", [_tag_scalar("", 3, struct.pack("<i", w)), _tag_scalar("", 3, struct.pack("<i", h))])
    data_tag = _tag_array("Data", 6, h * w, raw_bytes)
    img_data = _group("ImageData", [dims, data_tag])
    img_list = _group("ImageList", [_group("", [img_data])])
    root = struct.pack(">BBQ", 0, 0, 1) + img_list
    hdr = struct.pack(">IQI", 4, len(root) + 16, 1)
    path.write_bytes(hdr + root)


def test_eer_7bit_and_8bit_roundtrip_and_c_vs_python_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    counts = np.zeros((12, 256, 256), dtype=np.uint8)
    for fi in range(12):
        ys = rng.integers(0, 256, size=300)
        xs = rng.integers(0, 256, size=300)
        counts[fi, ys, xs] = 1
    expected_grouped = counts.reshape(4, 3, 256, 256).sum(axis=1).astype(np.float32)

    for comp, bigtiff in [(65000, False), (65001, True)]:
        eer_path = tmp_path / f"test_{comp}.eer"
        write_synthetic_eer(eer_path, counts, compression=comp, bigtiff=bigtiff, subpixel_code=0b1001)

        hdr = read_eer_header(eer_path)
        assert isinstance(hdr, EerHeader)
        assert hdr.n_raw_frames == 12
        assert hdr.width == 256 and hdr.height == 256
        assert hdr.compression == comp

        frames_c, _ = read_eer(eer_path, eer_grouping=3, eer_sampling=1, threads=2)
        assert frames_c.shape == (4, 256, 256)
        np.testing.assert_array_equal(frames_c, expected_grouped)

        # Verify pure-Python fallback produces identical output
        raw_bytes = eer_path.read_bytes()
        fdescs = _extract_eer_frames(memoryview(raw_bytes))
        frames_py = _decode_eer_python(
            raw_bytes,
            fdescs,
            (0, 3, 6, 9),
            (3, 6, 9, 12),
            256,
            256,
            1,
            fdescs[0].rle_bits,
            fdescs[0].horz_sub_bits,
            fdescs[0].vert_sub_bits,
            None,
        )
        np.testing.assert_array_equal(frames_c, frames_py)

        # Verify 2x super-resolution EER sampling (512x512)
        frames_2x, _ = read_eer(eer_path, eer_grouping=6, eer_sampling=2, threads=2)
        assert frames_2x.shape == (2, 512, 512)
        assert int(frames_2x.sum()) == int(counts.sum())


def test_parse_fmint_with_remainder_folding_and_multiline(tmp_path: Path) -> None:
    fmint = tmp_path / "fmint.txt"
    fmint.write_text("429 11 0.092166\n", encoding="utf-8")

    # EMPIAR-10424 case: 434 raw frames, 429/11 = 39 fractions + 5 trailing folded into fraction 39
    plan = parse_fmint(fmint, 434, fold_remainder=True)
    assert isinstance(plan, FmIntPlan)
    assert len(plan.group_starts) == 39
    assert (plan.group_starts[0], plan.group_ends[0]) == (0, 11)
    assert (plan.group_starts[-2], plan.group_ends[-2]) == (407, 418)
    assert (plan.group_starts[-1], plan.group_ends[-1]) == (418, 434)
    assert plan.frame_doses is not None and len(plan.frame_doses) == 39
    assert pytest.approx(plan.frame_doses[0], rel=1e-5) == 11 * 0.092166
    assert pytest.approx(plan.frame_doses[-1], rel=1e-5) == 16 * 0.092166

    # Multi-line FmIntFile
    fmint2 = tmp_path / "fmint_multi.txt"
    fmint2.write_text("# comment\n20 5 0.1\n30 10 0.1\n", encoding="utf-8")
    p2 = parse_fmint(fmint2, 50, fold_remainder=True)
    assert list(zip(p2.group_starts, p2.group_ends)) == [
        (0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 50)
    ]
    assert p2.frame_doses == pytest.approx([0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])


def test_gain_ref_formats_rot_flip_invert_defect_and_dm4(tmp_path: Path) -> None:
    base = np.arange(1, 1 + 64 * 64, dtype=np.float32).reshape(64, 64)
    base[5, 7] = 0.0  # dead pixel

    mrc_gain = tmp_path / "ref.mrc"
    write_mrc(mrc_gain, base)

    tif_gain = tmp_path / "ref.gain"
    _write_uncompressed_tiff(tif_gain, base)

    dm4_gain = tmp_path / "ref.dm4"
    _write_minimal_dm4(dm4_gain, base)

    defect_txt = tmp_path / "defects.txt"
    defect_txt.write_text("10 12 4 3\n", encoding="utf-8")

    # DM4 loader round-trip
    np.testing.assert_allclose(_read_dm4_2d(dm4_gain), base)

    # All 3 formats agree after rot90 + flip_ud + invert + defect mask
    g_mrc = load_gain_ref(mrc_gain, rot_gain=90, flip_gain=1, invert=True, defect_file=defect_txt)
    g_tif = load_gain_ref(tif_gain, rot_gain=1, flip_gain=1, invert=True, defect_file=defect_txt)
    g_dm4 = load_gain_ref(dm4_gain, rot_gain=90, flip_gain=1, invert=True, defect_file=defect_txt)
    np.testing.assert_allclose(g_mrc, g_tif, rtol=1e-6)
    np.testing.assert_allclose(g_mrc, g_dm4, rtol=1e-6)

    # Defect rectangle (x=10..14, y=12..15) must be zeroed
    assert np.all(g_mrc[12:15, 10:14] == 0.0)
    assert np.all(np.isfinite(g_mrc))

    # 8k -> 4k (64x64 -> 32x32) downsampling
    g_ds = load_gain_ref(mrc_gain, target_shape=(32, 32))
    assert g_ds.shape == (32, 32)


def test_tiff_movie_and_cli_eer_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(42)
    tif_stack = rng.normal(10.0, 1.0, size=(5, 64, 64)).astype(np.float32)
    tif_path = tmp_path / "movie.tif"
    _write_uncompressed_tiff(tif_path, tif_stack)
    loaded = read_tiff_movie(tif_path)
    np.testing.assert_allclose(loaded, tif_stack)

    # End-to-end CLI on small synthetic EER + fmint + gain
    counts = np.zeros((8, 128, 128), dtype=np.uint8)
    counts[:, 16:112:8, 16:112:8] = 1
    eer_path = tmp_path / "sample_movie.eer"
    write_synthetic_eer(eer_path, counts, compression=65000)
    fmint_path = tmp_path / "fmint.txt"
    fmint_path.write_text("8 2 0.5\n", encoding="utf-8")
    gain_path = tmp_path / "gain.mrc"
    write_mrc(gain_path, np.full((128, 128), 2.0, dtype=np.float32))
    out_dir = tmp_path / "out_eer"

    rc = cli_main(
        [
            "motioncorr",
            "--i",
            str(eer_path),
            "--o",
            str(out_dir),
            "--backend",
            "cpu",
            "--patch-x",
            "1",
            "--patch-y",
            "1",
            "--fmint",
            str(fmint_path),
            "--gain",
            str(gain_path),
            "--pixel-size",
            "1.0",
            "--fm-ref",
            "-1",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["movies_found"] == 1
    rec = payload["movies"][0]
    assert rec["frames"] == 4
    assert Path(rec["sum_mrc"]).exists()
    assert Path(rec["dose_weighted_mrc"]).exists()
    img, _ = read_mrc(rec["sum_mrc"])
    assert img.shape == (128, 128)
    # Gain was 2.0, inverted to 0.5, 8 raw frames with 1 count at active pixels -> 4.0 sum at active pixels
    assert pytest.approx(float(img.max()), abs=0.25) == 4.0


def test_mc3_smoothing_fmref_and_variable_frame_doses() -> None:
    raw = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(_smooth_shifts_mc3(raw), raw, atol=1e-12)

    assert _resolve_fm_ref(-1, 39, use_patches=False) is None
    assert _resolve_fm_ref(-1, 39, use_patches=True) == 19
    assert _resolve_fm_ref("middle", 39, use_patches=False) == 19
    assert _resolve_fm_ref(0, 39, use_patches=False) == 0

    w_var = dose_weight_filter(64, 64, 4, 1.0, 1.0, 300.0, frame_doses=[1.0, 1.0, 1.0, 2.0])
    assert w_var.shape == (4, 64, 33)
    w_uni = dose_weight_filter(64, 64, 4, 1.0, 1.0, 300.0)
    assert w_var[3, 16, 16] < w_uni[3, 16, 16]


def test_read_eer_bf16_ds2_parity_and_buffer_reuse(tmp_path: Path) -> None:
    """Direct-to-BF16 + 2x2 downsample EER C decoder matches float32 read_eer."""
    from tt_cryo.io.eer import read_eer_bf16_ds2

    rng = np.random.default_rng(77)
    counts = (rng.random((6, 64, 64)) < 0.08).astype(np.uint8)
    eer_p = write_synthetic_eer(tmp_path / "bf16_test.eer", counts)
    gain = rng.uniform(0.8, 1.2, size=(64, 64)).astype(np.float32)

    ref_f32, ref_hdr = read_eer(eer_p, eer_grouping=2, gain_ref=gain, invert_gain=False, threads=2)
    bf16_buf = np.empty((3, 64, 64), dtype=np.uint16)
    ds2_buf = np.empty((3, 32, 32), dtype=np.float32)
    out_bf16, out_ds2, hdr = read_eer_bf16_ds2(
        eer_p,
        eer_grouping=2,
        gain_ref=gain,
        invert_gain=False,
        threads=2,
        want_ds2=True,
        out_bf16_buf=bf16_buf,
        out_ds2_buf=ds2_buf,
    )
    assert out_bf16 is bf16_buf
    assert out_ds2 is ds2_buf
    assert hdr.n_grouped_frames == ref_hdr.n_grouped_frames == 3
    f32_from_bf16 = (out_bf16.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(f32_from_bf16, ref_f32, rtol=1e-2, atol=1e-3)
    ref_ds2 = ref_f32.reshape(3, 32, 2, 32, 2).mean(axis=(2, 4))
    np.testing.assert_allclose(out_ds2, ref_ds2, rtol=1e-5, atol=1e-6)

    # Also verify want_ds2=False returns None for ds2
    out_bf16_only, none_ds2, _ = read_eer_bf16_ds2(
        eer_p, eer_grouping=2, gain_ref=gain, invert_gain=False, threads=2, want_ds2=False
    )
    assert none_ds2 is None
    assert out_bf16_only.dtype == np.uint16


def test_fit_patch_polynomial_3d_rejects_outliers() -> None:
    """Robust 3D polynomial fit recovers smooth doming even with corrupted patches."""
    from tt_cryo.preprocess.motioncorr import fit_patch_polynomial_3d

    ys = np.linspace(400.0, 3696.0, 5)
    xs = np.linspace(400.0, 3696.0, 5)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    centers = np.stack([gx.ravel(), gy.ravel()], axis=1)
    n_frames = 20
    t_ref = 10
    tt = (np.arange(n_frames) - t_ref) / float(n_frames)
    nx = (centers[:, 0] - 2048.0) / 2048.0
    ny = (centers[:, 1] - 2048.0) / 2048.0

    # Smooth ground-truth residual field (quadratic in x,y, linear+quadratic in t)
    gt = np.zeros((25, n_frames, 2), dtype=np.float64)
    for t in range(n_frames):
        gt[:, t, 0] = tt[t] * (1.5 * nx - 0.8 * ny + 0.4 * nx * nx)
        gt[:, t, 1] = tt[t] * (-1.0 * nx + 1.2 * ny) + (tt[t] ** 2) * (0.5 * ny * ny)

    noisy = gt.copy()
    # Inject extreme shot-noise outlier patches
    noisy[0, 2, :] = [50.0, -40.0]
    noisy[12, 15, :] = [-35.0, 25.0]
    noisy[24, 0, :] = [80.0, 60.0]

    coeffs = fit_patch_polynomial_3d(centers, noisy, 4096, 4096, ref_frame=t_ref)
    assert coeffs.shape == (n_frames, 2, 6)
    d_xy = np.stack([np.ones_like(nx), nx, ny, nx * nx, nx * ny, ny * ny], axis=1)
    pred = np.stack([d_xy @ coeffs[t].T for t in range(n_frames)], axis=1)
    err = np.hypot(*(pred - gt).T)
    assert float(np.median(err)) < 0.05
    assert float(np.max(err)) < 0.35
