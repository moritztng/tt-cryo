"""The float64 sums reference: one splat per shared orientation equals one splat per (particle, orientation)."""
import numpy as np

from tt_relion import sums


def _rotations(rng, n):
    q, _ = np.linalg.qr(rng.standard_normal((n, 3, 3)))
    return q.reshape(n, 9).astype(np.float32)


def _particle(rng, eulers, premultiplied):
    nx, ny, T = 9, 16, 5
    O, P = len(eulers), nx * ny
    w = rng.random((O, T)).astype(np.float32)
    w[rng.random((O, T)) < 0.5] = 0          # below the threshold
    w[0] = 0                                 # an orientation without a significant sample
    ctf = rng.uniform(-1, 1, P).astype(np.float32)  # negative values: weight rows that RELION skips when premultiplied
    return dict(imgX=nx, imgY=ny, image_size=P, orientation_num=O, translation_num=T, eulers=eulers.ravel(),
                weights=w.ravel(), significant_weight=0.2, weight_norm=float(w.sum()),
                trans_x=rng.uniform(-0.3, 0.3, T).astype(np.float32), trans_y=rng.uniform(-0.3, 0.3, T).astype(np.float32),
                ctfs=ctf, Minvsigma2s=rng.random(P).astype(np.float32), ctf_premultiplied=premultiplied,
                Fimg_nomask_real=rng.standard_normal(P).astype(np.float32),
                Fimg_nomask_imag=rng.standard_normal(P).astype(np.float32),
                bp_padding_factor=2.0, bp_maxR2=49, bp_mdlX=18, bp_mdlY=35, bp_mdlZ=35, bp_mdlInitY=-17, bp_mdlInitZ=-17)


def test_one_splat_per_shared_orientation_is_the_sum_of_the_particles():
    rng = np.random.default_rng(0)
    grid = _rotations(rng, 12)
    for premultiplied in (False, True):
        # each particle draws 6 of the 12 grid orientations, as particles of a global iteration share one grid
        rs = [_particle(rng, grid[rng.choice(12, 6, replace=False)], premultiplied) for _ in range(8)]
        each = [sums.backproject(r) for r in rs]
        (real, imag, weight), rows = sums.backproject_shared(rs)
        assert rows <= 12 < sum(len(sums._back_rows(r)[2]) for r in rs)
        for got, k in ((real, 0), (imag, 1), (weight, 2)):
            want = sum(e[k] for e in each)
            assert np.abs(want).max() > 0
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * np.abs(want).max())
