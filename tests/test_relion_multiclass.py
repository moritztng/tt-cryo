"""Host-side unit tests for multi-class Class3D (K>1) cache isolation, low-pass InitialModel keys, and CLI."""
from __future__ import annotations

import json
import numpy as np

from tt_microscopy.cli import main as cli_main
from tt_microscopy.refine import relion as r


def _make_3d_model(seed, box=16, pf=2, lowpass_only=False):
    rng = np.random.default_rng(seed)
    mdlX = box // 2 * pf + 1
    mdlY = box * pf
    mdlZ = box * pf
    mdlInitY = -(mdlY // 2)
    mdlInitZ = -(mdlZ // 2)
    mdl = np.zeros((mdlZ, mdlY, mdlX, 2), dtype=np.float32)
    if lowpass_only:
        cy, cz = -mdlInitY, -mdlInitZ
        mdl[cz - 2:cz + 3, cy - 2:cy + 3, 0:3, :] = rng.standard_normal((5, 5, 3, 2)).astype(np.float32)
    else:
        mdl[:] = rng.standard_normal(mdl.shape).astype(np.float32)
    geom = (mdlX, mdlY, mdlZ, mdlInitY, mdlInitZ, box // 2 - 2, (box // 2 - 2) ** 2 * pf * pf, float(pf), box // 2 + 1, box)
    return mdl.reshape(-1, 2), geom


def test_model_key_distinguishes_lowpass_multiclass_models():
    """Two low-pass filtered InitialModel / Class3D volumes that are 99% zeros must never collide."""
    m0, g0 = _make_3d_model(seed=1, box=24, lowpass_only=True)
    m1, g1 = _make_3d_model(seed=2, box=24, lowpass_only=True)
    assert r._model_key(memoryview(m0), g0) != r._model_key(memoryview(m1), g1)


def test_multiclass_3d_cache_isolation(monkeypatch):
    """Scoring K=4 distinct 3D classes sequentially must never let class 0 clobber classes 1..3."""
    monkeypatch.setattr(r, "_BACKEND", "torch")
    monkeypatch.setattr(r, "_BATCH", 0)
    monkeypatch.setattr(r, "_RESIDENT", False)
    r._refcache.clear()

    rng = np.random.default_rng(123)
    K = 4
    box = 16
    models = [_make_3d_model(seed=10 + k, box=box) for k in range(K)]
    geom = models[0][1]
    imgX, imgY = geom[8], geom[9]
    image_size = imgX * imgY
    O, T = 6, 3
    eul = np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (O, 1))
    tx = rng.uniform(-0.1, 0.1, T).astype(np.float32)
    ty = rng.uniform(-0.1, 0.1, T).astype(np.float32)
    re = rng.standard_normal(image_size).astype(np.float32)
    im = rng.standard_normal(image_size).astype(np.float32)
    corr = np.ones(image_size, dtype=np.float32)

    pass1 = []
    for k in range(K):
        mdl, g = models[k]
        d = r.diff2_coarse_batch(
            memoryview(mdl), eul, tx, ty, np.zeros(T, dtype=np.int64),
            re[None], im[None], corr[None], *g, shared=True,
        )
        pass1.append(d)

    for i in range(K):
        for j in range(i + 1, K):
            assert not np.allclose(pass1[i], pass1[j]), f"class {i} and {j} collided!"

    for k in reversed(range(K)):
        mdl, g = models[k]
        d2 = r.diff2_coarse_batch(
            memoryview(mdl), eul, tx, ty, np.zeros(T, dtype=np.int64),
            re[None], im[None], corr[None], *g, shared=True,
        )
        np.testing.assert_allclose(d2, pass1[k], rtol=1e-6, atol=1e-6)


def test_cli_classify3d_and_init_model(capsys):
    rc = cli_main(["classify3d", "--ranks", "3", "--dry-run", "--json", "--", "--i", "particles.star", "--ref", "init.mrc", "--K", "3"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["stage"] == "classify3d"
    assert data["ranks"] == 3
    assert data["injected_cpu_flag"] is True
    assert "--cpu" in data["command"]

    rc2 = cli_main(["init-model", "--vdam", "--dry-run", "--json", "--", "--i", "particles.star", "--o", "InitialModel/run", "--K", "1"])
    assert rc2 == 0
    data2 = json.loads(capsys.readouterr().out)
    assert data2["stage"] == "init-model"
    assert data2["ranks"] == 1
    assert "--grad" in data2["command"]
    assert "--cpu" in data2["command"]
