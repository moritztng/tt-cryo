"""Unit, float64 parity, CLI, pipeline, and optional Blackhole device tests for Polish & CTF Refine."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from tt_cryo.cli import main as cli_main
from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.pipeline.runner import ALL_STAGES, STAGES, plan_pipeline
from tt_cryo.polish._common import (
    beam_tilt_to_odd_zernike,
    electron_wavelength_angstrom,
    eval_ctf_2d,
    odd_zernike_basis,
    odd_zernike_to_beam_tilt,
    padded_fft_box,
    rfft2_freq_grid,
)
from tt_cryo.polish.bayesian import (
    PolishConfig,
    polish_particles,
    polish_particles_from_arrays,
    train_polish_params,
)
from tt_cryo.polish.ctf_refine import (
    CtfRefineConfig,
    refine_ctf,
    refine_ctf_from_arrays,
)


def _make_polish_synth(n_part: int, n_frames: int, box: int, snr: float = 0.4, seed: int = 42):
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, box), np.linspace(-1, 1, box), indexing="ij")
    mask = np.exp(-4.0 * (xx * xx + yy * yy))
    ky = np.fft.fftfreq(box)[:, None]
    kx = np.fft.rfftfreq(box)[None, :]
    env = np.exp(-20.0 * (kx * kx + ky * ky))
    refs = np.empty((n_part, box, box), dtype=np.float64)
    for p in range(n_part):
        raw = rng.standard_normal((box, box)) * mask
        refs[p] = np.fft.irfft2(np.fft.rfft2(raw) * env, s=(box, box))
        refs[p] /= max(np.std(refs[p]), 1e-8)

    coords = rng.uniform(0, 4000, size=(n_part, 2))
    t = np.linspace(0, 1, n_frames)
    gdx = 2.8 * (1.0 - np.exp(-3.0 * t)) + 0.6 * t
    gdy = -1.9 * (1.0 - np.exp(-2.5 * t)) + 0.4 * np.sin(2.0 * t)
    true_traj = np.zeros((n_part, n_frames, 2), dtype=np.float64)
    for p in range(n_part):
        sx = (coords[p, 0] - 2000.0) / 4000.0
        sy = (coords[p, 1] - 2000.0) / 4000.0
        true_traj[p, :, 0] = gdx + 0.35 * sx * t
        true_traj[p, :, 1] = gdy + 0.25 * sy * t

    frames = np.empty((n_part, n_frames, box, box), dtype=np.float64)
    noise_sigma = 1.0 / math.sqrt(snr)
    for p in range(n_part):
        rf = np.fft.rfft2(refs[p])
        for f in range(n_frames):
            dx, dy = true_traj[p, f]
            phase = np.exp(-2j * math.pi * (kx * dx + ky * dy))
            frames[p, f] = np.fft.irfft2(rf * phase, s=(box, box)) + rng.standard_normal((box, box)) * noise_sigma
    return frames, refs, coords, true_traj


def test_physics_helpers():
    lam300 = electron_wavelength_angstrom(300.0)
    assert 0.0196 < lam300 < 0.0198
    assert padded_fft_box(128) == 128
    assert padded_fft_box(192) == 192
    assert padded_fft_box(256) == 256
    assert padded_fft_box(360) == 384

    odd = beam_tilt_to_odd_zernike(0.45, -0.32, voltage_kv=300.0, cs_mm=2.7, k_scale=0.5)
    bx, by = odd_zernike_to_beam_tilt(odd, voltage_kv=300.0, cs_mm=2.7, k_scale=0.5)
    assert math.isclose(bx, 0.45, abs_tol=1e-9)
    assert math.isclose(by, -0.32, abs_tol=1e-9)


def test_polish_cpu_trajectory_recovery_and_train(tmp_path: Path):
    frames, refs, coords, true_traj = _make_polish_synth(6, 20, 128, snr=0.45, seed=11)
    res = polish_particles_from_arrays(frames, refs, coords, config=PolishConfig(backend="cpu"))
    gt_err = float(np.sqrt(np.mean((res.trajectories_px - true_traj) ** 2)))
    assert gt_err < 0.15
    assert int(np.isnan(res.polished_particles).sum()) == 0
    assert res.polished_particles.shape == (6, 128, 128)
    assert res.bfactors.shape == (20,)

    tr = train_polish_params(
        frames,
        refs,
        coords,
        config=PolishConfig(backend="cpu"),
        out_dir=tmp_path / "train",
        max_evals=8,
    )
    assert tr.s_vel > 0 and tr.s_div > 0 and tr.s_acc > 0
    assert tr.params_file is not None and Path(tr.params_file).is_file()


def test_polish_star_end_to_end_cpu(tmp_path: Path):
    box, n_frames, n_part = 64, 10, 4
    frames, _, _, _ = _make_polish_synth(n_part, n_frames, box, snr=1.0, seed=5)
    # Assemble a synthetic movie containing the 4 particles
    mov = np.zeros((n_frames, 256, 256), dtype=np.float32)
    centers = [(64, 64), (192, 64), (64, 192), (192, 192)]
    for i, (cx, cy) in enumerate(centers):
        mov[:, cy - 32 : cy + 32, cx - 32 : cx + 32] = frames[i].astype(np.float32)
    mov_path = tmp_path / "mic001.mrcs"
    write_mrc(mov_path, mov, voxel_size=1.0)

    optics = StarBlock(
        name="optics",
        columns=["_rlnOpticsGroup", "_rlnImagePixelSize", "_rlnImageSize", "_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast"],
        rows=[{"_rlnOpticsGroup": 1, "_rlnImagePixelSize": 1.0, "_rlnImageSize": box, "_rlnVoltage": 300.0, "_rlnSphericalAberration": 2.7, "_rlnAmplitudeContrast": 0.1}],
    )
    particles = StarBlock(
        name="particles",
        columns=["_rlnImageName", "_rlnMicrographName", "_rlnCoordinateX", "_rlnCoordinateY", "_rlnOpticsGroup"],
        rows=[
            {"_rlnImageName": f"{i+1:06d}@in.mrcs", "_rlnMicrographName": mov_path.name, "_rlnCoordinateX": cx, "_rlnCoordinateY": cy, "_rlnOpticsGroup": 1}
            for i, (cx, cy) in enumerate(centers)
        ],
    )
    in_star = tmp_path / "particles.star"
    write_star(in_star, [optics, particles])

    out_dir = tmp_path / "polish_out"
    res = polish_particles(in_star, out_dir, movies_dir=tmp_path, config=PolishConfig(backend="cpu"))
    assert Path(res.shiny_star).is_file()
    assert Path(res.tracks_star).is_file()
    assert Path(res.bfactors_star).is_file()
    assert Path(res.mrcs_path).is_file()
    shiny = read_star(res.shiny_star)
    assert len(shiny["particles"].rows) == n_part
    stack, _ = read_mrc(res.mrcs_path)
    assert stack.shape == (n_part, box, box)


def test_ctf_refine_cpu_defocus_aberrations_aniso_mag():
    rng = np.random.default_rng(99)
    n_p, box, pix = 32, 128, 1.0
    kx, ky, k2 = rfft2_freq_grid(box, pix)
    k_scale = 0.5 / pix
    du0 = rng.uniform(10000.0, 20000.0, size=n_p)
    dv0 = du0 + rng.uniform(-400.0, 400.0, size=n_p)
    ang0 = rng.uniform(0.0, 180.0, size=n_p)
    true_dz = rng.uniform(-500.0, 500.0, size=n_p)

    ref_imgs = rng.standard_normal((n_p, box, box))
    ref_fft = np.fft.rfft2(ref_imgs)
    ctf_true = eval_ctf_2d(kx, ky, defocus_u=du0 + true_dz, defocus_v=dv0 + true_dz, defocus_angle_deg=ang0, voltage_kv=300.0, cs_mm=2.7, amp_contrast=0.1)
    obs_def = np.fft.irfft2(ref_fft * ctf_true, s=(box, box)) + 0.15 * rng.standard_normal((n_p, box, box))

    r_def = refine_ctf_from_arrays(obs_def, ref_imgs, du0, dv0, ang0, config=CtfRefineConfig(fit_defocus=True, backend="cpu"))
    assert float(np.sqrt(np.mean((r_def.defocus_shifts_a - true_dz) ** 2))) < 5.0

    # Odd + even aberrations
    true_bt = (0.40, -0.25)
    true_odd = beam_tilt_to_odd_zernike(true_bt[0], true_bt[1], voltage_kv=300.0, cs_mm=2.7, k_scale=k_scale)
    true_odd[2] = 0.20
    true_even = np.array([0.04, 0.10, -0.12, 0.08, 0.06, -0.05, 0.18, -0.07, 0.11], dtype=np.float64)
    odd_phase = np.tensordot(true_odd, odd_zernike_basis(kx, ky, k_scale), axes=([0], [0]))
    ctf_ab = eval_ctf_2d(kx, ky, defocus_u=du0, defocus_v=dv0, defocus_angle_deg=ang0, voltage_kv=300.0, cs_mm=2.7, amp_contrast=0.1, even_zernike=true_even, k_scale=k_scale)
    obs_ab = np.fft.irfft2(ref_fft * ctf_ab * np.exp(1j * odd_phase)[None, :, :], s=(box, box)) + 0.05 * rng.standard_normal((n_p, box, box))
    r_ab = refine_ctf_from_arrays(obs_ab, ref_imgs, du0, dv0, ang0, config=CtfRefineConfig(fit_defocus=False, fit_beamtilt=True, fit_aberrations=True, backend="cpu"))
    assert math.hypot(r_ab.beam_tilt_mrad[0] - true_bt[0], r_ab.beam_tilt_mrad[1] - true_bt[1]) < 0.01
    assert np.linalg.norm(r_ab.even_zernike - true_even) / np.linalg.norm(true_even) < 0.05

    # Anisotropic magnification
    env = np.exp(-25.0 * k2)
    ref_s = np.fft.irfft2(ref_fft * env[None, :, :], s=(box, box))
    ref_s_fft = np.fft.rfft2(ref_s)
    true_D = np.array([[0.015, 0.003], [-0.004, -0.012]], dtype=np.float64)
    dk = 1.0 / (box * pix)
    # The object sits at box // 2, so differentiate the spectrum with its origin moved there.
    centre = (-1.0) ** np.add.outer(np.arange(box), np.arange(box // 2 + 1))
    centred = ref_s_fft * centre
    dv_dkx = np.zeros_like(ref_s_fft)
    dv_dky = np.zeros_like(ref_s_fft)
    dv_dkx[:, :, 1:-1] = (centred[:, :, 2:] - centred[:, :, :-2]) / (2.0 * dk)
    dv_dky[:, 1:-1, :] = (centred[:, 2:, :] - centred[:, :-2, :]) / (2.0 * dk)
    dv_dkx *= centre
    dv_dky *= centre
    dkx = true_D[0, 0] * kx + true_D[0, 1] * ky
    dky = true_D[1, 0] * kx + true_D[1, 1] * ky
    ctf0 = eval_ctf_2d(kx, ky, defocus_u=du0, defocus_v=dv0, defocus_angle_deg=ang0, voltage_kv=300.0, cs_mm=2.7, amp_contrast=0.1)
    obs_mag = np.fft.irfft2(ctf0 * (ref_s_fft + dv_dkx * dkx[None, :, :] + dv_dky * dky[None, :, :]), s=(box, box))
    r_mag = refine_ctf_from_arrays(obs_mag, ref_s, du0, dv0, ang0, config=CtfRefineConfig(fit_defocus=False, fit_aniso_mag=True, backend="cpu"))
    assert float(np.max(np.abs(r_mag.mag_matrix - (np.eye(2) + true_D)))) * 100.0 < 0.05


def test_ctf_refine_star_end_to_end_cpu(tmp_path: Path):
    box, n_p = 64, 8
    rng = np.random.default_rng(7)
    vol = rng.standard_normal((box, box, box)).astype(np.float32)
    h1 = tmp_path / "half1.mrc"
    write_mrc(h1, vol, voxel_size=1.0)
    stack = rng.standard_normal((n_p, box, box)).astype(np.float32)
    mrcs = tmp_path / "particles.mrcs"
    write_mrc(mrcs, stack, voxel_size=1.0)

    optics = StarBlock(
        name="optics",
        columns=["_rlnOpticsGroup", "_rlnOpticsGroupName", "_rlnImagePixelSize", "_rlnImageSize", "_rlnVoltage", "_rlnSphericalAberration", "_rlnAmplitudeContrast"],
        rows=[{"_rlnOpticsGroup": 1, "_rlnOpticsGroupName": "opticsGroup1", "_rlnImagePixelSize": 1.0, "_rlnImageSize": box, "_rlnVoltage": 300.0, "_rlnSphericalAberration": 2.7, "_rlnAmplitudeContrast": 0.1}],
    )
    particles = StarBlock(
        name="particles",
        columns=["_rlnImageName", "_rlnAngleRot", "_rlnAngleTilt", "_rlnAnglePsi", "_rlnDefocusU", "_rlnDefocusV", "_rlnDefocusAngle", "_rlnRandomSubset", "_rlnOpticsGroup"],
        rows=[
            {"_rlnImageName": f"{i+1:06d}@{mrcs.name}", "_rlnAngleRot": 10.0 * i, "_rlnAngleTilt": 20.0, "_rlnAnglePsi": 0.0, "_rlnDefocusU": 15000.0, "_rlnDefocusV": 15200.0, "_rlnDefocusAngle": 30.0, "_rlnRandomSubset": (i % 2) + 1, "_rlnOpticsGroup": 1}
            for i in range(n_p)
        ],
    )
    in_star = tmp_path / "particles.star"
    write_star(in_star, [optics, particles])

    res = refine_ctf(
        in_star,
        tmp_path / "ctf_out",
        half1_map=h1,
        config=CtfRefineConfig(fit_defocus=True, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="cpu"),
    )
    out_star = Path(res.output_star)
    assert out_star.is_file()
    blocks = read_star(out_star)
    assert "_rlnBeamTiltX" in blocks["optics"].columns
    assert "_rlnOddZernike" in blocks["optics"].columns
    assert "_rlnEvenZernike" in blocks["optics"].columns
    assert "_rlnMagMat00" in blocks["optics"].columns
    assert len(blocks["particles"].rows) == n_p


def test_cli_and_pipeline_integration(capsys, tmp_path: Path):
    assert "ctf-refine" in STAGES
    assert "polish" in STAGES
    assert "ctf-refine" in ALL_STAGES and "polish" in ALL_STAGES

    rc1 = cli_main(["polish", "--i", "particles.star", "--o", str(tmp_path / "pol"), "--polish", "--chip", "2", "--dry-run", "--json"])
    assert rc1 == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["status"] == "dry-run"
    assert d1["stage"] == "polish"
    assert d1["mode"] == "polish"

    rc2 = cli_main(["ctf-refine", "--i", "particles.star", "--o", str(tmp_path / "ctf"), "--fit-defocus", "--fit-aberrations", "--fit-aniso-mag", "--dry-run", "--json"])
    assert rc2 == 0
    d2 = json.loads(capsys.readouterr().out)
    assert d2["status"] == "dry-run"
    assert d2["stage"] == "ctf-refine"
    assert d2["modes"]["fit_defocus"] is True
    assert d2["modes"]["fit_aberrations"] is True
    assert d2["modes"]["fit_aniso_mag"] is True

    plan = plan_pipeline("particles.star", tmp_path / "pipe", stages=["refine", "ctf-refine", "polish"], chip=2,
                         particle_diameter=120, ref="ref.mrc", movies_dir="movies")
    assert [s.stage for s in plan.steps] == ["refine", "ctf-refine", "polish"]
    assert plan.steps[1].expected_output.endswith("particles_ctf_refine.star")
    assert plan.steps[2].expected_output.endswith("shiny.star")




def test_polish_fast_host_matches_numpy_fallback(monkeypatch):
    from tt_cryo.polish._fast_host import f32_to_bf16_u16_fast
    from tt_cryo.polish.bayesian import estimate_trajectories_gp

    rng = np.random.default_rng(77)

    # 1. estimate_trajectories_gp (exercises normalize_and_peak_patches_fast + gp_bilinear_and_temporal_fast)
    n_part, n_frames, patch_hw = 12, 20, 25
    patches = (0.2 * rng.standard_normal((n_part, n_frames, patch_hw, patch_hw))).astype(np.float32)
    yy, xx = np.meshgrid(np.arange(patch_hw) - patch_hw // 2, np.arange(patch_hw) - patch_hw // 2, indexing="ij")
    for p_idx in range(n_part):
        for f_idx in range(n_frames):
            sx = 0.08 * f_idx - 0.5
            sy = -0.05 * f_idx + 0.3
            patches[p_idx, f_idx] += np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2)).astype(np.float32)
    coords = rng.uniform(0.0, 4000.0, size=(n_part, 2))

    traj_fast = estimate_trajectories_gp(patches, coords)
    monkeypatch.setenv("TT_CRYO_FAST_HOST", "0")
    traj_slow = estimate_trajectories_gp(patches, coords)
    monkeypatch.delenv("TT_CRYO_FAST_HOST", raising=False)
    assert np.allclose(traj_fast, traj_slow, atol=1e-5, rtol=1e-5)

    # 2. f32_to_bf16_u16_fast vs exact RNE numpy reference
    arr_f32 = rng.standard_normal(4096).astype(np.float32)
    u16_fast = f32_to_bf16_u16_fast(arr_f32)
    if u16_fast is not None:
        u32 = arr_f32.view(np.uint32)
        u16_ref = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        assert np.array_equal(u16_fast, u16_ref)

    # 3. ctf_post_modes_accum_fast vs pure-NumPy path (inputs_are_fft=True)
    n_p, box, pix = 8, 64, 1.0
    du0 = rng.uniform(10000.0, 18000.0, size=n_p)
    dv0 = du0 + 200.0
    ang0 = rng.uniform(0.0, 180.0, size=n_p)
    ref_fft = np.fft.rfft2(rng.standard_normal((n_p, box, box)))
    obs_fft = np.fft.rfft2(rng.standard_normal((n_p, box, box)))
    cfg = CtfRefineConfig(fit_defocus=False, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="cpu")
    r_fast = refine_ctf_from_arrays(obs_fft, ref_fft, du0, dv0, ang0, config=cfg, inputs_are_fft=True)
    monkeypatch.setenv("TT_CRYO_FAST_HOST", "0")
    r_slow = refine_ctf_from_arrays(obs_fft, ref_fft, du0, dv0, ang0, config=cfg, inputs_are_fft=True)
    monkeypatch.delenv("TT_CRYO_FAST_HOST", raising=False)
    assert np.allclose(r_fast.odd_zernike, r_slow.odd_zernike, atol=1e-10, rtol=1e-10)
    assert np.allclose(r_fast.even_zernike, r_slow.even_zernike, atol=1e-10, rtol=1e-10)
    assert np.allclose(r_fast.mag_matrix, r_slow.mag_matrix, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(
    os.environ.get("TT_CRYO_DEVICE_TESTS") != "1",
    reason="Set TT_CRYO_DEVICE_TESTS=1 to run Blackhole device parity tests",
)
def test_blackhole_device_polish_and_ctf_parity():
    import ttnn
    from tt_cryo.polish._common import open_device_2cq as open_device

    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    dev = open_device(chip)
    try:
        # Polish parity at box 128 and 256
        for box in (128, 256):
            frames, refs, coords, true_traj = _make_polish_synth(6, 20, box, snr=0.4, seed=box)
            r_cpu = polish_particles_from_arrays(frames, refs, coords, config=PolishConfig(backend="cpu"))
            r_tt = polish_particles_from_arrays(
                frames.astype(np.float32),
                refs.astype(np.float32),
                coords,
                config=PolishConfig(backend="tt", chip=chip),
                device=dev,
            )
            shift_rms = float(np.sqrt(np.mean((r_tt.trajectories_px - r_cpu.trajectories_px) ** 2)))
            gt_err = float(np.sqrt(np.mean((r_tt.trajectories_px - true_traj) ** 2)))
            pcc = float(np.corrcoef(r_tt.polished_particles.ravel().astype(np.float64), r_cpu.polished_particles.ravel().astype(np.float64))[0, 1])
            assert shift_rms < 0.05
            assert gt_err < 0.15
            assert pcc >= 0.999
            assert int(np.isnan(r_tt.polished_particles).sum()) == 0
            assert r_tt.aiclk_mhz is not None and r_tt.aiclk_mhz >= 1300

        # CTF refine parity at box 256
        rng = np.random.default_rng(123)
        n_p, box, pix = 160, 256, 1.0
        kx, ky, _ = rfft2_freq_grid(box, pix)
        du0 = rng.uniform(10000.0, 20000.0, size=n_p)
        dv0 = du0 + 250.0
        ang0 = rng.uniform(0.0, 180.0, size=n_p)
        true_dz = rng.uniform(-500.0, 500.0, size=n_p)
        ref_imgs = rng.standard_normal((n_p, box, box))
        ref_fft = np.fft.rfft2(ref_imgs)
        ctf_true = eval_ctf_2d(kx, ky, defocus_u=du0 + true_dz, defocus_v=dv0 + true_dz, defocus_angle_deg=ang0, voltage_kv=300.0, cs_mm=2.7, amp_contrast=0.1)
        obs_imgs = np.fft.irfft2(ref_fft * ctf_true, s=(box, box)) + 0.2 * rng.standard_normal((n_p, box, box))

        c_cpu = refine_ctf_from_arrays(obs_imgs, ref_imgs, du0, dv0, ang0, config=CtfRefineConfig(fit_defocus=True, backend="cpu"))
        c_tt = refine_ctf_from_arrays(
            obs_imgs.astype(np.float32),
            ref_imgs.astype(np.float32),
            du0,
            dv0,
            ang0,
            config=CtfRefineConfig(fit_defocus=True, backend="tt", chip=chip),
            device=dev,
        )
        assert float(np.sqrt(np.mean((c_tt.defocus_shifts_a - c_cpu.defocus_shifts_a) ** 2))) < 5.0
        assert int(np.isnan(c_tt.defocus_shifts_a).sum()) == 0
        assert c_tt.aiclk_mhz is not None and c_tt.aiclk_mhz >= 1300

        # All-4-modes CTF refine parity (odd/even Zernike + beamtilt + aniso mag)
        k_scale = 0.5 / pix
        true_odd = beam_tilt_to_odd_zernike(0.35, -0.20, voltage_kv=300.0, cs_mm=2.7, k_scale=k_scale)
        true_odd[2] = 0.15
        true_even = np.array([0.04, 0.08, -0.10, 0.06, 0.05, -0.04, 0.14, -0.06, 0.09], dtype=np.float64)
        odd_phase = np.tensordot(true_odd, odd_zernike_basis(kx, ky, k_scale), axes=([0], [0]))
        ctf_ab = eval_ctf_2d(kx, ky, defocus_u=du0, defocus_v=dv0, defocus_angle_deg=ang0, voltage_kv=300.0, cs_mm=2.7, amp_contrast=0.1, even_zernike=true_even, k_scale=k_scale)
        obs_ab = np.fft.irfft2(ref_fft * ctf_ab * np.exp(1j * odd_phase)[None, :, :], s=(box, box)) + 0.05 * rng.standard_normal((n_p, box, box))
        all4_cfg_cpu = CtfRefineConfig(fit_defocus=False, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="cpu")
        all4_cfg_tt = CtfRefineConfig(fit_defocus=False, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="tt", chip=chip)
        a_cpu = refine_ctf_from_arrays(obs_ab, ref_imgs, du0, dv0, ang0, config=all4_cfg_cpu)
        a_tt = refine_ctf_from_arrays(obs_ab.astype(np.float32), ref_imgs.astype(np.float32), du0, dv0, ang0, config=all4_cfg_tt, device=dev)
        assert math.hypot(a_tt.beam_tilt_mrad[0] - a_cpu.beam_tilt_mrad[0], a_tt.beam_tilt_mrad[1] - a_cpu.beam_tilt_mrad[1]) < 0.01
        assert float(np.linalg.norm(a_tt.odd_zernike - a_cpu.odd_zernike) / np.linalg.norm(a_cpu.odd_zernike)) < 0.01
        assert float(np.linalg.norm(a_tt.even_zernike - a_cpu.even_zernike) / np.linalg.norm(a_cpu.even_zernike)) < 0.01
        assert float(np.max(np.abs(a_tt.mag_matrix - a_cpu.mag_matrix))) * 100.0 < 0.05

        # The same aberrations under noise 20x stronger: the two backends still have to agree.
        noisy = np.fft.irfft2(ref_fft * ctf_ab * np.exp(1j * odd_phase)[None, :, :], s=(box, box)) + 1.0 * rng.standard_normal((n_p, box, box))
        n_cpu = refine_ctf_from_arrays(noisy, ref_imgs, du0, dv0, ang0, config=all4_cfg_cpu)
        n_tt = refine_ctf_from_arrays(noisy.astype(np.float32), ref_imgs.astype(np.float32), du0, dv0, ang0, config=all4_cfg_tt, device=dev)
        tilt = math.hypot(n_tt.beam_tilt_mrad[0] - n_cpu.beam_tilt_mrad[0], n_tt.beam_tilt_mrad[1] - n_cpu.beam_tilt_mrad[1])
        odd = float(np.linalg.norm(n_tt.odd_zernike - n_cpu.odd_zernike) / np.linalg.norm(n_cpu.odd_zernike))
        even = float(np.linalg.norm(n_tt.even_zernike - n_cpu.even_zernike) / np.linalg.norm(n_cpu.even_zernike))
        mag = float(np.max(np.abs(n_tt.mag_matrix - n_cpu.mag_matrix))) * 100.0
        print(f"noisy ctf parity: tilt {tilt:.2e} mrad, odd {odd * 100:.4f}%, even {even * 100:.4f}%, mag {mag:.2e}%, aiclk {n_tt.aiclk_mhz}")
        assert tilt < 0.01 and odd < 0.01 and even < 0.01 and mag < 0.05
    finally:
        ttnn.close_device(dev)
