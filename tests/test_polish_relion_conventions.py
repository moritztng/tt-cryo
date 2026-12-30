"""ctf-refine and polish read RELION's conventions, checked against data built independently of them."""

import json
import numpy as np
from scipy.ndimage import map_coordinates

from tt_cryo.polish._common import project_volume_central_slice, rfft2_freq_grid
from tt_cryo.io.mrc import write_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.pipeline.runner import plan_pipeline
from tt_cryo.polish.bayesian import PolishConfig, polish_particles, polish_particles_from_arrays
from tt_cryo.polish.ctf_refine import CtfRefineConfig, refine_ctf

N, APIX = 48, 3.0


def _relion_matrix(rot, tilt, psi):
    """Elements as written in RELION's Euler_angles2matrix."""
    a, b, g = np.deg2rad([rot, tilt, psi])
    ca, cb, cg, sa, sb, sg = np.cos(a), np.cos(b), np.cos(g), np.sin(a), np.sin(b), np.sin(g)
    cc, cs, sc, ss = cb * ca, cb * sa, sb * ca, sb * sa
    return np.array(
        [
            [cg * cc - sg * sa, cg * cs + sg * ca, -cg * sb],
            [-sg * cc - cg * sa, -sg * cs + cg * ca, sg * sb],
            [sc, ss, cb],
        ]
    )


def _volume():
    z, y, x = np.mgrid[-N // 2 : N // 2, -N // 2 : N // 2, -N // 2 : N // 2].astype(float)
    vol = np.zeros((N, N, N))
    for (cz, cy, cx), r in [((0, 0, 0), 5), ((8, 2, 0), 3), ((-3, 9, 4), 3), ((2, -4, 10), 2.5)]:
        vol += np.exp(-(((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / r**2))
    return vol


def test_ctf_refine_recovers_defocus_from_relion_convention_particles(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    vol = _volume()
    g = np.arange(-N // 2, N // 2, dtype=float)
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    f = np.fft.fftfreq(N, APIX)
    k2 = f[None, :] ** 2 + f[:, None] ** 2
    lam, cs, q0 = 0.019687, 2.7e7, 0.1
    stack, rows, truth = [], [], []
    for i in range(12):
        rot, tilt, psi = rng.uniform(-180, 180), rng.uniform(20, 160), rng.uniform(-180, 180)
        m = _relion_matrix(rot, tilt, psi)
        # image pixel (x, y) at depth d sits at M^T (x, y, d) in the volume
        px, py, pz = np.einsum("ij,j...->i...", m.T, np.stack([x, y, z])) + N // 2
        proj = map_coordinates(vol, [pz, py, px], order=3).sum(0)
        dz = rng.uniform(10000, 20000)
        chi = np.pi * lam * dz * k2 - np.pi / 2 * cs * lam**3 * k2**2
        img = np.fft.ifft2(np.fft.fft2(proj) * np.sin(chi + np.arcsin(q0))).real
        ox, oy = rng.uniform(-6, 6, 2)  # Angstrom; RELION shifts by +origin to centre
        ramp = f[None, :] * ox + f[:, None] * oy
        stack.append(np.fft.ifft2(np.fft.fft2(img) * np.exp(2j * np.pi * ramp)).real)
        truth.append(dz)
        rows.append(
            {
                "_rlnImageName": f"{i+1:06d}@Extract/job001/p.mrcs",
                "_rlnAngleRot": rot, "_rlnAngleTilt": tilt, "_rlnAnglePsi": psi,
                "_rlnOriginXAngst": ox, "_rlnOriginYAngst": oy,
                "_rlnDefocusU": dz + 300.0, "_rlnDefocusV": dz + 300.0, "_rlnDefocusAngle": 0.0,
                "_rlnRandomSubset": 1, "_rlnOpticsGroup": 1,
            }
        )
    (tmp_path / "Extract/job001").mkdir(parents=True)
    (tmp_path / "Refine3D/job002").mkdir(parents=True)
    write_mrc(tmp_path / "Extract/job001/p.mrcs", np.stack(stack).astype(np.float32), voxel_size=APIX)
    half = tmp_path / "Refine3D/job002/half1.mrc"
    write_mrc(half, vol.astype(np.float32), voxel_size=APIX)
    optics = {"_rlnOpticsGroup": 1, "_rlnImagePixelSize": APIX, "_rlnImageSize": N, "_rlnVoltage": 300.0,
              "_rlnSphericalAberration": 2.7, "_rlnAmplitudeContrast": q0}
    star = tmp_path / "Refine3D/job002/run_data.star"
    write_star(star, [StarBlock(name="optics", columns=list(optics), rows=[optics]),
                      StarBlock(name="particles", columns=list(rows[0]), rows=rows)])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # STAR paths are project-relative, not cwd-relative

    res = refine_ctf(star, tmp_path / "out", half1_map=half, config=CtfRefineConfig(backend="cpu"))
    got = np.array([float(r["_rlnDefocusU"]) for r in read_star(res.output_star)["particles"].rows])
    assert np.median(np.abs(got - np.array(truth))) < 100.0


def test_cpu_preset_runs_post_refinement_on_cpu(tmp_path):
    plan = plan_pipeline(str(tmp_path / "p.star"), str(tmp_path / "o"), stages=["ctf-refine", "polish"],
                         preset="cpu", movies_dir=str(tmp_path))
    assert all(s.device == "cpu" and s.command[-2:] == ["--backend", "cpu"] for s in plan.steps)


def test_polish_does_not_carry_old_origins_into_shiny_star(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mov = np.random.default_rng(0).standard_normal((4, 96, 96)).astype(np.float32)
    write_mrc("m.mrcs", mov, voxel_size=APIX)
    optics = {"_rlnOpticsGroup": 1, "_rlnImagePixelSize": APIX, "_rlnImageSize": N}
    row = {"_rlnImageName": "000001@x.mrcs", "_rlnMicrographName": "m.mrcs", "_rlnCoordinateX": 48,
           "_rlnCoordinateY": 48, "_rlnOriginXAngst": 2.5 * APIX, "_rlnOriginYAngst": -3.25 * APIX,
           "_rlnOpticsGroup": 1}
    write_star("p.star", [StarBlock(name="optics", columns=list(optics), rows=[optics]),
                          StarBlock(name="particles", columns=list(row), rows=[row])])
    res = polish_particles("p.star", "Polish/job001", config=PolishConfig(backend="cpu"))
    out = read_star(res.shiny_star)["particles"].rows[0]
    assert out["_rlnImageName"] == "000001@Polish/job001/shiny.mrcs"
    # patch centres are round(45.5) = 46 and round(51.25) = 51
    assert float(out["_rlnOriginXAngst"]) == 0.5 * APIX
    assert float(out["_rlnOriginYAngst"]) == -0.25 * APIX


def test_zernikes_written_for_relion_reproduce_the_fitted_phase():
    """Evaluate the written values the way RELION does (Zernike.cpp, TiltHelper::insertTilt)."""
    from tt_cryo.polish._common import (
        electron_wavelength_angstrom,
        even_zernike_basis,
        odd_zernike_basis,
        zernike_to_relion,
    )

    radial = {(0, 0): lambda r: r**0, (1, 1): lambda r: r, (0, 2): lambda r: 2 * r**2 - 1,
              (2, 2): lambda r: r**2, (1, 3): lambda r: 3 * r**3 - 2 * r, (3, 3): lambda r: r**3,
              (0, 4): lambda r: 6 * r**4 - 6 * r**2 + 1, (2, 4): lambda r: 4 * r**4 - 3 * r**2,
              (4, 4): lambda r: r**4}

    def phase(coeffs, orders, x, y):
        r, phi = np.hypot(x, y), np.arctan2(y, x)
        return sum(c * radial[abs(m), n](r) * (np.cos(m * phi) if m >= 0 else np.sin(-m * phi))
                   for c, (m, n) in zip(coeffs, orders))

    odd_mn = [(-1, 1), (1, 1), (-3, 3), (-1, 3), (1, 3), (3, 3)]
    even_mn = [(0, 0), (-2, 2), (0, 2), (2, 2), (-4, 4), (-2, 4), (0, 4), (2, 4), (4, 4)]
    rng = np.random.default_rng(0)
    odd, even = rng.normal(size=6), rng.normal(size=9)
    kx, ky = rng.uniform(-0.4, 0.4, (2, 200))
    k_scale = 0.5 / 1.1
    ro, re, (tx, ty) = zernike_to_relion(odd, even, voltage_kv=300.0, cs_mm=2.7, k_scale=k_scale)

    scale = 2.7 * 20000 * electron_wavelength_angstrom(300.0) ** 2 * np.pi
    z3x, z3y = -scale * tx / 3, -scale * ty / 3
    loaded = ro + np.array([2 * z3y, 2 * z3x, 0, z3y, z3x, 0])

    np.testing.assert_allclose(phase(loaded, odd_mn, kx, ky),
                               np.tensordot(odd, odd_zernike_basis(kx, ky, k_scale), 1), atol=1e-9)
    # RELION's gamma is -(chi + phi0), so its even phase is the negative of ours.
    np.testing.assert_allclose(phase(re, even_mn, kx, ky),
                               -np.tensordot(even, even_zernike_basis(kx, ky, k_scale), 1), atol=1e-9)


def test_defocus_only_keeps_earlier_aberrations_and_every_optics_group(tmp_path):
    box = 32
    rng = np.random.default_rng(1)
    write_mrc(tmp_path / "h.mrc", rng.normal(size=(box, box, box)).astype(np.float32), 1.5)
    write_mrc(tmp_path / "p.mrcs", rng.normal(size=(2, box, box)).astype(np.float32), 1.5)
    optics_cols = ["_rlnOpticsGroup", "_rlnImagePixelSize", "_rlnImageSize", "_rlnBeamTiltX"]
    optics = [dict(zip(optics_cols, (g, 1.5, box, 0.25))) for g in (1, 2)]
    cols = ["_rlnImageName", "_rlnDefocusU", "_rlnDefocusV", "_rlnOpticsGroup"]
    rows = [dict(zip(cols, (f"{i + 1}@p.mrcs", 15000.0, 15000.0, i + 1))) for i in range(2)]
    write_star(tmp_path / "in.star", [StarBlock(name="optics", columns=optics_cols, rows=optics),
                                      StarBlock(name="particles", columns=cols, rows=rows)])

    res = refine_ctf(tmp_path / "in.star", tmp_path / "out", half1_map=tmp_path / "h.mrc",
                     config=CtfRefineConfig(backend="cpu"))
    out = read_star(res.output_star)["optics"]
    assert [int(float(r["_rlnOpticsGroup"])) for r in out.rows] == [1, 2]
    assert [float(r["_rlnBeamTiltX"]) for r in out.rows] == [0.25, 0.25]
    assert "_rlnOddZernike" not in out.columns and "_rlnMagMat00" not in out.columns


def test_polish_reads_the_params_file_train_writes(tmp_path, capsys):
    from tt_cryo.cli import main

    pf = tmp_path / "opt_params_all_groups.txt"
    pf.write_text("0.7000 1200.00 3.5000\n")
    argv = ["polish", "--i", "p.star", "--o", str(tmp_path), "--params-file", str(pf), "--dry-run", "--json"]
    assert main(argv) == 0
    params = json.loads(capsys.readouterr().out)["params"]
    assert (params["s_vel"], params["s_div"], params["s_acc"]) == (0.7, 1200.0, 3.5)
    pf.write_text("0.7\n")
    assert main(argv) != 0


def test_mag_matrix_slices_at_mag_times_k():
    """RELION's projector samples ``R^T @ M @ k``; a shear keeps that on the grid."""
    n = 16
    rng = np.random.default_rng(0)
    vol = rng.normal(size=(n, n, n)) + 1j * rng.normal(size=(n, n, n))
    plain = project_volume_central_slice(vol, 0.0, 0.0, 0.0)
    sheared = project_volume_central_slice(vol, 0.0, 0.0, 0.0, mag=np.array([[1.0, 1.0], [0.0, 1.0]]))
    for ky in range(4):
        np.testing.assert_allclose(sheared[ky, :4], plain[ky, ky : ky + 4], atol=1e-12)


def test_ctf_grid_is_evaluated_at_mag_times_k():
    mag = np.array([[1.01, 0.004], [0.002, 0.992]])
    kx, ky, _ = rfft2_freq_grid(32, 1.5)
    mx, my, m2 = rfft2_freq_grid(32, 1.5, mag)
    np.testing.assert_allclose(mx, mag[0, 0] * kx + mag[0, 1] * ky)
    np.testing.assert_allclose(my, mag[1, 0] * kx + mag[1, 1] * ky)
    np.testing.assert_allclose(m2, mx * mx + my * my)


def test_polish_fits_each_micrograph_on_its_own():
    rng = np.random.default_rng(0)
    refs = rng.standard_normal((8, 64, 64)).astype(np.float32)
    drift = np.where(np.arange(8) < 4, 0.6, -0.6)  # px per frame, opposite on the two micrographs
    f = np.arange(6) - 2.5
    kx = np.fft.rfftfreq(64)
    frames = np.stack(
        [[np.fft.irfft2(np.fft.rfft2(r) * np.exp(-2j * np.pi * kx * d * t), s=r.shape) for t in f] for r, d in zip(refs, drift)]
    ).astype(np.float32)
    coords = np.tile([[100.0, 100.0], [300.0, 100.0], [100.0, 300.0], [300.0, 300.0]], (2, 1))
    res = polish_particles_from_arrays(
        frames, refs, coords, config=PolishConfig(backend="cpu"), micrographs=["a"] * 4 + ["b"] * 4
    )
    slope = np.polyfit(f, res.trajectories_px[:, :, 0].T, 1)[0]
    assert np.all(np.sign(slope[:4]) == -np.sign(slope[4:])) and np.all(np.abs(slope) > 0.3)
