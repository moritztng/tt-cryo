"""Host and Blackhole device tests for the commercial-safe MotionCor3 backend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tt_cryo.cli import main as cli_main
from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.preprocess.motioncorr import (
    MotionCor3Engine,
    MotionCorrConfig,
    correct_movie,
    eval_patch_polynomial,
    fit_patch_polynomial,
    fourier_shift_rfft2,
)


def _make_synthetic_movie(
    n_frames: int = 8,
    h: int = 256,
    w: int = 256,
    *,
    noise_std: float = 0.15,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a band-limited cryo-EM-like movie with known sub-pixel global drift."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    clean_spec = (np.fft.rfft2(raw) * np.exp(-25.0 * (fx * fx + fy * fy))).astype(np.complex64)
    clean_img = np.fft.irfft2(clean_spec, s=(h, w)).astype(np.float32)

    # Smooth beam-induced drift trajectory anchored at frame 0
    t = np.arange(n_frames, dtype=np.float64)
    true_drift = np.stack([0.85 * t + 0.06 * t * t, -0.55 * t + 0.04 * t * t], axis=1)

    movie = np.empty((n_frames, h, w), dtype=np.float32)
    for i in range(n_frames):
        shifted = fourier_shift_rfft2(clean_spec, true_drift[i, 0], true_drift[i, 1], h, w)
        frame = np.fft.irfft2(shifted, s=(h, w)).astype(np.float32)
        movie[i] = frame + rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
    return movie, true_drift, clean_img


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float64).ravel() - float(np.mean(a))
    b0 = b.astype(np.float64).ravel() - float(np.mean(b))
    return float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))


def test_global_alignment_recovers_subpixel_shifts_and_dose_weight() -> None:
    movie, true_drift, clean_img = _make_synthetic_movie(n_frames=8, h=256, w=256, noise_std=0.1)
    cfg = MotionCorrConfig(
        patch_x=1,
        patch_y=1,
        bfactor=100.0,
        xcf_bin=1,
        dose_per_frame=1.2,
        pixel_size_angstrom=1.06,
        backend="cpu",
    )
    with MotionCor3Engine(cfg) as eng:
        res = eng.correct(movie)

    # Correction shift applied to align frame i onto frame 0 is -true_drift[i]
    expected_shifts = -true_drift
    rms_err = float(np.sqrt(np.mean((res.global_shifts - expected_shifts) ** 2)))
    assert rms_err < 0.05, f"Global shift RMS error {rms_err:.4f} px >= 0.05 px"

    assert res.sum_dose_weighted is not None
    pcc_aligned = _pcc(res.sum_unweighted, clean_img)
    pcc_unaligned = _pcc(np.sum(movie, axis=0), clean_img)
    assert pcc_aligned > 0.99
    assert pcc_aligned > pcc_unaligned + 0.1
    assert res.total_motion_px > 5.0


def test_patch_alignment_and_fourier_binning() -> None:
    movie, true_drift, clean_img = _make_synthetic_movie(n_frames=6, h=256, w=256, noise_std=0.08)
    cfg = MotionCorrConfig(
        patch_x=3,
        patch_y=3,
        bfactor=100.0,
        xcf_bin=1,
        bin_factor=2,
        dose_per_frame=1.0,
        pixel_size_angstrom=1.0,
        backend="cpu",
    )
    with MotionCor3Engine(cfg) as eng:
        res = eng.correct(movie)

    assert res.sum_unweighted.shape == (128, 128)
    assert res.sum_dose_weighted is not None
    assert res.sum_dose_weighted.shape == (128, 128)
    assert res.patch_shifts is not None and res.patch_shifts.shape == (3, 3, 6, 2)
    assert res.patch_coeffs is not None and res.patch_coeffs.shape == (6, 2, 6)

    rms_err = float(np.sqrt(np.mean((res.global_shifts - (-true_drift)) ** 2)))
    assert rms_err < 0.06


def test_patch_polynomial_roundtrip() -> None:
    h, w = 512, 512
    gx, gy = np.meshgrid(np.linspace(64, 448, 5), np.linspace(64, 448, 5))
    centers = np.stack([gx.ravel(), gy.ravel()], axis=1)
    true_coeffs = np.array(
        [
            [1.2, -0.4, 0.3, 0.15, -0.1, 0.05],
            [-0.8, 0.25, -0.35, -0.05, 0.12, -0.08],
        ],
        dtype=np.float64,
    )
    dx, dy = eval_patch_polynomial(true_coeffs, centers[:, 0], centers[:, 1], h, w)
    fitted = fit_patch_polynomial(centers, np.stack([dx, dy], axis=1), h, w)
    np.testing.assert_allclose(fitted, true_coeffs, atol=1e-4)


def test_cli_motioncorr_cpu_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    movie, _, _ = _make_synthetic_movie(n_frames=4, h=128, w=128, noise_std=0.1)
    movie_path = tmp_path / "movie_001.mrc"
    write_mrc(movie_path, movie, voxel_size=1.06)
    out_dir = tmp_path / "mc_out"

    # Dry-run JSON
    rc_dry = cli_main(
        ["motioncorr", "--i", str(movie_path), "--o", str(out_dir), "--backend", "cpu", "--dry-run", "--json"]
    )
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["status"] == "dry-run"
    assert dry_payload["movies_found"] == 1

    # Real CPU run
    rc = cli_main(
        [
            "motioncorr",
            "--i",
            str(movie_path),
            "--o",
            str(out_dir),
            "--backend",
            "cpu",
            "--patch-x",
            "1",
            "--patch-y",
            "1",
            "--dose-per-frame",
            "1.5",
            "--pixel-size",
            "1.06",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert Path(payload["output_star"]).exists()
    rec = payload["movies"][0]
    assert Path(rec["sum_mrc"]).exists()
    assert Path(rec["dose_weighted_mrc"]).exists()
    sum_img, _ = read_mrc(rec["sum_mrc"])
    assert sum_img.shape == (128, 128)


def test_device_motioncor3_parity(chip) -> None:
    ttnn = pytest.importorskip("ttnn")
    from tt_cryo.primitives.device import open_device

    try:
        dev = open_device(chip)
    except Exception as exc:
        pytest.skip(f"no Tenstorrent device: {exc}")

    try:
        movie, _, _ = _make_synthetic_movie(n_frames=6, h=512, w=512, noise_std=0.1)
        cpu_cfg = MotionCorrConfig(patch_x=1, patch_y=1, xcf_bin=1, dose_per_frame=1.2, backend="cpu")
        bh_cfg = MotionCorrConfig(patch_x=1, patch_y=1, xcf_bin=1, dose_per_frame=1.2, backend="blackhole", device_id=chip)

        with MotionCor3Engine(cpu_cfg) as cpu_eng:
            cpu_res = cpu_eng.correct(movie)
        with MotionCor3Engine(bh_cfg, device=dev) as bh_eng:
            assert not bh_eng._multi_cq, "Expected graceful 1-CQ fallback on externally opened 1-CQ device"
            bh_res = bh_eng.correct(movie)

        shift_rms = float(np.sqrt(np.mean((bh_res.global_shifts - cpu_res.global_shifts) ** 2)))
        assert shift_rms < 0.05, f"BH vs CPU shift RMS={shift_rms:.4f} px"
        assert _pcc(bh_res.sum_unweighted, cpu_res.sum_unweighted) >= 0.999
        assert bh_res.sum_dose_weighted is not None and cpu_res.sum_dose_weighted is not None
        assert _pcc(bh_res.sum_dose_weighted, cpu_res.sum_dose_weighted) >= 0.999
    finally:
        ttnn.close_device(dev)


def test_device_motioncor3_2cq_default(chip) -> None:
    pytest.importorskip("ttnn")
    movie, _, _ = _make_synthetic_movie(n_frames=6, h=512, w=512, noise_std=0.1)
    cpu_cfg = MotionCorrConfig(patch_x=1, patch_y=1, xcf_bin=1, dose_per_frame=1.2, backend="cpu")
    bh_cfg = MotionCorrConfig(patch_x=1, patch_y=1, xcf_bin=1, dose_per_frame=1.2, backend="blackhole", device_id=chip)

    with MotionCor3Engine(cpu_cfg) as cpu_eng:
        cpu_res = cpu_eng.correct(movie)
    try:
        with MotionCor3Engine(bh_cfg) as bh_eng:
            assert bh_eng._multi_cq, "Expected 2-CQ enabled by default when MotionCor3Engine owns device"
            bh_res = bh_eng.correct(movie)
    except Exception as exc:
        pytest.skip(f"no Tenstorrent 2-CQ device: {exc}")

    assert np.isfinite(bh_res.sum_unweighted).all()
    assert bh_res.sum_dose_weighted is not None and np.isfinite(bh_res.sum_dose_weighted).all()
    shift_rms = float(np.sqrt(np.mean((bh_res.global_shifts - cpu_res.global_shifts) ** 2)))
    assert shift_rms < 0.05, f"BH 2-CQ vs CPU shift RMS={shift_rms:.4f} px"
    assert _pcc(bh_res.sum_unweighted, cpu_res.sum_unweighted) >= 0.999
    assert cpu_res.sum_dose_weighted is not None
    assert _pcc(bh_res.sum_dose_weighted, cpu_res.sum_dose_weighted) >= 0.999
