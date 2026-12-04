"""Host-side unit tests for RELION-5 Class2D (ref_dim == 2, mdlZ == 0) projection, diff2, and CLI."""
from __future__ import annotations

import json
import math
import numpy as np
import torch

from tt_microscopy.cli import main as cli_main
from tt_microscopy.refine import relion as r


def _ref_project2d_f64(mdl, x, y, eul, mdlX, mdlY, mdlInitY, maxR2_padded, pf):
    """Independent pure-NumPy float64 transcription of RELION AccProjectorKernel::project2Dmodel."""
    O, P = eul.shape[0], len(x)
    out_r = np.zeros((O, P), dtype=np.float64)
    out_i = np.zeros((O, P), dtype=np.float64)
    for o in range(O):
        e0, e1, _, e3, e4 = eul[o, :5].astype(np.float64)
        for p in range(P):
            xp = (e0 * x[p] + e1 * y[p]) * pf
            yp = (e3 * x[p] + e4 * y[p]) * pf
            r2 = int(math.trunc(xp * xp + yp * yp))
            if r2 > maxR2_padded:
                continue
            inv = xp < 0.0
            if inv:
                xp, yp = -xp, -yp
            x0 = int(math.floor(xp))
            y0 = int(math.floor(yp))
            fx, fy = xp - x0, yp - y0
            off = (y0 - mdlInitY) * mdlX + x0
            d00 = mdl[off].astype(np.float64)
            d01 = mdl[off + 1].astype(np.float64)
            d10 = mdl[off + mdlX].astype(np.float64)
            d11 = mdl[off + mdlX + 1].astype(np.float64)
            dx0 = d00 + (d01 - d00) * fx
            dx1 = d10 + (d11 - d10) * fx
            val = dx0 + (dx1 - dx0) * fy
            out_r[o, p] = val[0]
            out_i[o, p] = -val[1] if inv else val[1]
    return out_r, out_i


def _make_2d_problem(seed=0, box=32, pf=2, O=16, T=5):
    rng = np.random.default_rng(seed)
    maxR = box // 2 - 2
    mdlX = box // 2 * pf + 1
    mdlY = box * pf
    mdlInitY = -(mdlY // 2)
    maxR2_padded = int(maxR * maxR * pf * pf)
    mdl = rng.standard_normal((mdlY * mdlX, 2)).astype(np.float32)

    imgX = box // 2 + 1
    imgY = box
    image_size = imgX * imgY
    psis = np.linspace(0, 2 * np.pi, O, endpoint=False)
    eul = np.zeros((O, 9), dtype=np.float32)
    eul[:, 0] = np.cos(psis)
    eul[:, 1] = np.sin(psis)
    eul[:, 3] = -np.sin(psis)
    eul[:, 4] = np.cos(psis)
    eul[:, 8] = 1.0

    tx = rng.uniform(-0.15, 0.15, T).astype(np.float32)
    ty = rng.uniform(-0.15, 0.15, T).astype(np.float32)
    re = rng.standard_normal(image_size).astype(np.float32)
    im = rng.standard_normal(image_size).astype(np.float32)
    corr = np.abs(rng.standard_normal(image_size)).astype(np.float32) + 0.1
    return dict(
        mdl=mdl, mdlX=mdlX, mdlY=mdlY, mdlZ=0, mdlInitY=mdlInitY, mdlInitZ=0,
        maxR=maxR, maxR2_padded=maxR2_padded, pf=float(pf),
        imgX=imgX, imgY=imgY, image_size=image_size,
        eul=eul, tx=tx, ty=ty, re=re, im=im, corr=corr, O=O, T=T,
    )


def test_project2d_matches_float64_reference():
    prob = _make_2d_problem(seed=42, box=24, O=12, T=4)
    pix = np.arange(prob["image_size"])
    x = (pix % prob["imgX"]).astype(np.float32)
    yi = pix // prob["imgX"]
    y = np.where(yi > prob["maxR"], yi - prob["imgY"], yi).astype(np.float32)

    ref_r, ref_i = _ref_project2d_f64(
        prob["mdl"], x, y, prob["eul"], prob["mdlX"], prob["mdlY"],
        prob["mdlInitY"], prob["maxR2_padded"], prob["pf"],
    )
    got_r, got_i = r._project(
        torch, torch.from_numpy(prob["mdl"]), torch.from_numpy(x), torch.from_numpy(y),
        torch.from_numpy(prob["eul"]), prob["mdlX"], prob["mdlY"], 0,
        prob["mdlInitY"], 0, prob["maxR2_padded"], prob["pf"],
    )
    np.testing.assert_allclose(got_r.numpy(), ref_r, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_i.numpy(), ref_i, rtol=1e-5, atol=1e-5)


def test_diff2_coarse_and_fine_2d_parity(monkeypatch):
    monkeypatch.setattr(r, "_BACKEND", "torch")
    monkeypatch.setattr(r, "_BATCH", 0)
    monkeypatch.setattr(r, "_RESIDENT", False)
    prob = _make_2d_problem(seed=7, box=24, O=10, T=5)

    out_c = np.zeros(prob["O"] * prob["T"], dtype=np.float32)
    ok = r.diff2_coarse(
        memoryview(prob["mdl"]), memoryview(prob["eul"]),
        memoryview(prob["tx"]), memoryview(prob["ty"]),
        memoryview(prob["re"]), memoryview(prob["im"]), memoryview(prob["corr"]),
        memoryview(out_c),
        prob["mdlX"], prob["mdlY"], 0, prob["mdlInitY"], 0,
        prob["maxR"], prob["maxR2_padded"], prob["pf"],
        prob["imgX"], prob["imgY"], prob["O"], prob["T"], prob["image_size"],
    )
    assert ok
    assert np.all(np.isfinite(out_c)) and (out_c > 0).all()

    rot_idx = np.array([0, 2, 5, 9, 3], dtype=np.uint64)
    trans_idx = np.array([1, 0, 4, 2, 3], dtype=np.uint64)
    sum_init = 12.5
    out_f = np.zeros(len(rot_idx), dtype=np.float32)
    ok_f = r.diff2_fine(
        memoryview(prob["mdl"]), memoryview(prob["eul"]),
        memoryview(prob["tx"]), memoryview(prob["ty"]),
        memoryview(prob["re"]), memoryview(prob["im"]), memoryview(prob["corr"]),
        memoryview(rot_idx), memoryview(trans_idx), memoryview(out_f),
        prob["mdlX"], prob["mdlY"], 0, prob["mdlInitY"], 0,
        prob["maxR"], prob["maxR2_padded"], prob["pf"],
        prob["imgX"], prob["imgY"], sum_init,
        prob["O"], prob["T"], len(rot_idx), prob["image_size"], 1,
    )
    assert ok_f
    expected = out_c.reshape(prob["O"], prob["T"])[rot_idx, trans_idx] + sum_init
    np.testing.assert_allclose(out_f, expected, rtol=1e-5, atol=1e-4)


def test_diff2_coarse_batch_2d_matches_single(monkeypatch):
    monkeypatch.setattr(r, "_BACKEND", "torch")
    monkeypatch.setattr(r, "_RESIDENT", False)
    prob = _make_2d_problem(seed=11, box=24, O=8, T=4)

    out_s = np.zeros(prob["O"] * prob["T"], dtype=np.float32)
    monkeypatch.setattr(r, "_BATCH", 0)
    assert r.diff2_coarse(
        memoryview(prob["mdl"]), memoryview(prob["eul"]),
        memoryview(prob["tx"]), memoryview(prob["ty"]),
        memoryview(prob["re"]), memoryview(prob["im"]), memoryview(prob["corr"]),
        memoryview(out_s),
        prob["mdlX"], prob["mdlY"], 0, prob["mdlInitY"], 0,
        prob["maxR"], prob["maxR2_padded"], prob["pf"],
        prob["imgX"], prob["imgY"], prob["O"], prob["T"], prob["image_size"],
    )

    batch_out = r.diff2_coarse_batch(
        memoryview(prob["mdl"]), prob["eul"], prob["tx"], prob["ty"],
        np.zeros(prob["T"], dtype=np.int64),
        prob["re"][None], prob["im"][None], prob["corr"][None],
        prob["mdlX"], prob["mdlY"], 0, prob["mdlInitY"], 0,
        prob["maxR"], prob["maxR2_padded"], prob["pf"],
        prob["imgX"], prob["imgY"], shared=True,
    )
    np.testing.assert_allclose(batch_out.T.reshape(-1), out_s, rtol=1e-5, atol=1e-4)


def test_cli_classify2d_em_and_vdam(capsys):
    rc = cli_main(["classify2d", "--vdam", "--dry-run", "--json", "--", "--i", "particles.star", "--o", "Class2D/run", "--K", "50"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["stage"] == "classify2d"
    assert data["injected_cpu_flag"] is True
    assert "--cpu" in data["command"]
    assert "--grad" in data["command"]
    assert data["env"]["TT_RELION_RESIDENT"] == "1"

    rc2 = cli_main(["classify2d", "--ranks", "2", "--dry-run", "--json", "--", "--i", "particles.star", "--o", "Class2D/em", "--K", "50"])
    assert rc2 == 0
    data2 = json.loads(capsys.readouterr().out)
    assert data2["ranks"] == 2
    assert "--grad" not in data2["command"]
    assert "relion_refine_mpi" in " ".join(data2["command"])
