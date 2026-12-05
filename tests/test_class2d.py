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


def test_project_2d_multi_host_matches_float64_shared_and_distinct_eulers():
    """project_2d_multi_host matches float64 reference on both shared-Euler fast path and distinct per-class Eulers."""
    from tt_microscopy.refine.fast_ops import project_2d_multi_host

    rng = np.random.default_rng(101)
    prob = _make_2d_problem(seed=101, box=24, O=10, T=3)
    pix = np.arange(prob["image_size"])
    x = (pix % prob["imgX"]).astype(np.float32)
    yi = pix // prob["imgX"]
    y = np.where(yi > prob["maxR"], yi - prob["imgY"], yi).astype(np.float32)

    K = 6
    mdls = [rng.standard_normal(prob["mdl"].shape).astype(np.float32) for _ in range(K)]

    # Case 1: all K classes share the same Euler set (Class2D EM/VDAM fast path).
    cls_counts = [prob["O"]] * K
    eul_shared = np.concatenate([prob["eul"]] * K, axis=0)
    got_r, got_i = project_2d_multi_host(
        mdls, eul_shared, cls_counts, x, y,
        prob["mdlX"], prob["mdlY"], prob["mdlInitY"], prob["maxR2_padded"], prob["pf"],
    )
    o = 0
    for k in range(K):
        ref_r, ref_i = _ref_project2d_f64(
            mdls[k], x, y, prob["eul"], prob["mdlX"], prob["mdlY"],
            prob["mdlInitY"], prob["maxR2_padded"], prob["pf"],
        )
        np.testing.assert_allclose(got_r[o:o + prob["O"]], ref_r, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_i[o:o + prob["O"]], ref_i, rtol=1e-5, atol=1e-5)
        o += prob["O"]

    # Case 2: distinct orientation counts per class, including an empty class (O_k = 0).
    counts2 = [7, 0, 5, 9, 4, 6]
    euls2 = []
    for c in counts2:
        if c == 0:
            continue
        psis = rng.uniform(0, 2 * np.pi, c)
        e = np.zeros((c, 9), dtype=np.float32)
        e[:, 0] = np.cos(psis)
        e[:, 1] = np.sin(psis)
        e[:, 3] = -np.sin(psis)
        e[:, 4] = np.cos(psis)
        e[:, 8] = 1.0
        euls2.append(e)
    eul_cat = np.concatenate(euls2, axis=0)
    got_r2, got_i2 = project_2d_multi_host(
        mdls, eul_cat, counts2, x, y,
        prob["mdlX"], prob["mdlY"], prob["mdlInitY"], prob["maxR2_padded"], prob["pf"],
    )
    o = 0
    for k, c in enumerate(counts2):
        if c == 0:
            continue
        ref_r, ref_i = _ref_project2d_f64(
            mdls[k], x, y, eul_cat[o:o + c], prob["mdlX"], prob["mdlY"],
            prob["mdlInitY"], prob["maxR2_padded"], prob["pf"],
        )
        np.testing.assert_allclose(got_r2[o:o + c], ref_r, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_i2[o:o + c], ref_i, rtol=1e-5, atol=1e-5)
        o += c


def test_diff2_coarse_multi2d_batch_matches_per_class_single(monkeypatch):
    """Multi-class 2D batch matches K * N individual diff2_coarse calls across variable translations."""
    monkeypatch.setattr(r, "_BACKEND", "torch")
    monkeypatch.setattr(r, "_BATCH", 0)
    monkeypatch.setattr(r, "_RESIDENT", False)

    rng = np.random.default_rng(202)
    K, N, O_psi = 8, 5, 12
    prob = _make_2d_problem(seed=202, box=24, O=O_psi, T=5)
    mdls = [rng.standard_normal(prob["mdl"].shape).astype(np.float32) for _ in range(K)]
    tn_list = [3, 5, 2, 4, 3]
    tx_list = [rng.uniform(-0.15, 0.15, tn).astype(np.float32) for tn in tn_list]
    ty_list = [rng.uniform(-0.15, 0.15, tn).astype(np.float32) for tn in tn_list]
    ir = rng.standard_normal((N, prob["image_size"])).astype(np.float32)
    ii = rng.standard_normal((N, prob["image_size"])).astype(np.float32)
    corr = np.abs(rng.standard_normal((N, prob["image_size"]))).astype(np.float32) + 0.1

    cls_counts = [O_psi] * K
    eul_all = np.concatenate([prob["eul"]] * K, axis=0)
    pn = np.repeat(np.arange(N, dtype=np.int64), tn_list)
    got = r.diff2_coarse_multi2d_batch(
        [memoryview(m) for m in mdls], eul_all, cls_counts,
        np.concatenate(tx_list), np.concatenate(ty_list), pn,
        ir, ii, corr,
        prob["mdlX"], prob["mdlY"], prob["mdlInitY"],
        prob["maxR"], prob["maxR2_padded"], prob["pf"],
        prob["imgX"], prob["imgY"], shared=True,
    )
    assert got.shape == (sum(tn_list), K * O_psi)

    r0 = 0
    for p_idx, tn in enumerate(tn_list):
        for k in range(K):
            out_s = np.zeros(O_psi * tn, dtype=np.float32)
            assert r.diff2_coarse(
                memoryview(mdls[k]), memoryview(prob["eul"]),
                memoryview(tx_list[p_idx]), memoryview(ty_list[p_idx]),
                memoryview(ir[p_idx]), memoryview(ii[p_idx]), memoryview(corr[p_idx]),
                memoryview(out_s),
                prob["mdlX"], prob["mdlY"], 0, prob["mdlInitY"], 0,
                prob["maxR"], prob["maxR2_padded"], prob["pf"],
                prob["imgX"], prob["imgY"], O_psi, tn, prob["image_size"],
            )
            got_block = got[r0:r0 + tn, k * O_psi:(k + 1) * O_psi].T.reshape(-1)
            np.testing.assert_allclose(got_block, out_s, rtol=1e-5, atol=1e-4)
        r0 += tn


def test_native_batch_multi2d_contract(monkeypatch):
    """native_batch_multi2d matches tt_bridge.cpp memoryview ABI and per-class diff2_coarse."""
    monkeypatch.setattr(r, "_BACKEND", "torch")
    monkeypatch.setattr(r, "_BATCH", 0)
    monkeypatch.setattr(r, "_RESIDENT", False)

    rng = np.random.default_rng(303)
    K, N, O_psi, T = 4, 3, 8, 4
    prob = _make_2d_problem(seed=303, box=24, O=O_psi, T=T)
    mdls = [rng.standard_normal(prob["mdl"].shape).astype(np.float32) for _ in range(K)]
    cls_on = np.array([O_psi] * K, dtype=np.int64)
    eul_all = np.ascontiguousarray(np.concatenate([prob["eul"]] * K, axis=0), dtype=np.float32)
    tn = np.array([T] * N, dtype=np.int64)
    tx = rng.uniform(-0.15, 0.15, N * T).astype(np.float32)
    ty = rng.uniform(-0.15, 0.15, N * T).astype(np.float32)
    ir = rng.standard_normal((N, prob["image_size"])).astype(np.float32)
    ii = rng.standard_normal((N, prob["image_size"])).astype(np.float32)
    w = np.abs(rng.standard_normal((N, prob["image_size"]))).astype(np.float32) + 0.1

    geom = (prob["mdlX"], prob["mdlY"], prob["mdlInitY"], prob["maxR"],
            prob["maxR2_padded"], prob["pf"], prob["imgX"], prob["imgY"])
    blocks = r.native_batch_multi2d(
        [memoryview(m) for m in mdls], geom,
        memoryview(eul_all), memoryview(cls_on),
        memoryview(tx), memoryview(ty), memoryview(tn),
        memoryview(ir), memoryview(ii), memoryview(w),
        (0.0, 0.0, 0.0),
    )
    assert len(blocks) == N
    for i in range(N):
        assert blocks[i].shape == (T, K * O_psi)
        assert blocks[i].dtype == np.float32 and blocks[i].flags["C_CONTIGUOUS"]
        for k in range(K):
            out_s = np.zeros(O_psi * T, dtype=np.float32)
            assert r.diff2_coarse(
                memoryview(mdls[k]), memoryview(prob["eul"]),
                memoryview(tx[i * T:(i + 1) * T]), memoryview(ty[i * T:(i + 1) * T]),
                memoryview(ir[i]), memoryview(ii[i]), memoryview(w[i]),
                memoryview(out_s),
                prob["mdlX"], prob["mdlY"], 0, prob["mdlInitY"], 0,
                prob["maxR"], prob["maxR2_padded"], prob["pf"],
                prob["imgX"], prob["imgY"], O_psi, T, prob["image_size"],
            )
            np.testing.assert_allclose(blocks[i][:, k * O_psi:(k + 1) * O_psi].T.reshape(-1),
                                       out_s, rtol=1e-5, atol=1e-4)


def test_d2_multi2d_views_layout():
    """device_server._d2_multi2d_views sizes match both models_sent=True and models_sent=False."""
    from tt_microscopy.refine.device_server import _d2_multi2d_views

    class _FakeShm:
        def __init__(self, n_floats):
            self.buf = bytearray(n_floats * 4)

    N, R, O, P, K, nvox = 4, 16, 120, 300, 6, 640
    for sent in (True, False):
        req = {
            "dims": [N, R, O, P, K],
            "geom": [20, 32, -16, 100, 2.0, nvox],
            "models_sent": sent,
        }
        expected = (2 * K * nvox if sent else 0) + 9 * O + 2 * P + 3 * N * P + 3 * R + R * O
        buf, sizes, parts = _d2_multi2d_views(req, _FakeShm(expected), np)
        assert buf.size == expected
        assert len(parts) == 11
        assert parts[0].size == (2 * K * nvox if sent else 0)
        assert parts[-1].size == R * O


def test_relion_prewarm_and_shutdown(monkeypatch):
    """prewarm() spawns _Server(wait_ready=False), _server() reuses it, shutdown() closes stdin."""
    from tt_microscopy.refine import relion

    created = []
    closed = []

    class _FakeStdin:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False

        def close(self):
            self.closed = True
            closed.append(self.idx)

    class _FakeProc:
        def __init__(self, idx):
            self.stdin = _FakeStdin(idx)
            self._rc = None

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    class _FakeServer:
        guest = False

        def __init__(self, chip=None, wait_ready=True):
            self.chip = chip
            self.wait_ready_called = 0
            self.inflight = 0
            self.t_sent = 0.0
            self.p = _FakeProc(len(created))
            created.append((chip, wait_ready))
            if wait_ready:
                self.wait_ready()

        def wait_ready(self):
            self.wait_ready_called += 1

    monkeypatch.setattr(relion, "_BACKEND", "ttnn")
    monkeypatch.setattr(relion, "_Server", _FakeServer)
    monkeypatch.setattr(relion, "_srv", [])
    monkeypatch.setattr(relion, "_free", None)
    monkeypatch.setattr(relion, "_prewarm_srvs", None)
    monkeypatch.setattr(relion, "_STAGE", False)
    monkeypatch.setenv("TT_RELION_PREWARM", "1")
    monkeypatch.delenv("RLX_RANK_CHIPS", raising=False)

    try:
        assert relion.prewarm() is True
        assert relion.prewarm() is False  # idempotent
        assert created == [(None, False)]

        s = relion._server()
        assert s.wait_ready_called == 1
        assert len(created) == 1  # reused prewarmed server, did not spawn a second one
        relion._done(s)

        relion.shutdown()
        assert closed == [0]
        assert relion._prewarm_srvs is None
    finally:
        relion._tl.__dict__.pop("srv", None)

