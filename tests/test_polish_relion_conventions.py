"""ctf-refine and polish read RELION's conventions, checked against data built independently of them."""

import numpy as np
from scipy.ndimage import map_coordinates

from tt_cryo.io.mrc import write_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.pipeline.runner import plan_pipeline
from tt_cryo.polish.bayesian import PolishConfig, polish_particles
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
