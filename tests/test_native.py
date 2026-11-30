"""The bridge's own hand-out (tt_bridge.cpp, TT_RELION_NATIVE=1) gives every caller the answer of the batch entry.

The bridge is built as a shared library and called from threads the way RELION's --j threads call it (torch
backend, CPU). Runs in a process of its own: the bridge and relion.py read their switches once."""
import ctypes
import os
import shutil
import subprocess
import sys
import sysconfig
import threading

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "integrations", "relion", "src_acc_tt")


def build(tmp):
    inc = os.path.join(tmp, "src", "acc", "tt")
    os.makedirs(inc, exist_ok=True)
    shutil.copy(os.path.join(SRC, "tt_bridge.h"), inc)
    lib = os.path.join(tmp, "libttbridge.so")
    subprocess.run(["g++", "-O2", "-std=c++14", "-fPIC", "-shared", "-pthread", "-D_TT_ENABLED", "-I" + tmp,
                    "-I" + sysconfig.get_paths()["include"], os.path.join(SRC, "tt_bridge.cpp"), "-o", lib], check=True)
    return lib


def load(lib_path):
    """-> the bridge's diff2Coarse, diff2CoarseCand and diff2Fine with RELION's signatures."""
    lib = ctypes.CDLL(lib_path)
    names = subprocess.run(["nm", "-D", lib_path], capture_output=True, text=True).stdout.split()
    coarse, cand, fine = (getattr(lib, next(s for s in names if "TTBridge" in s and k in s))
                          for k in ("11diff2Coarse", "15diff2CoarseCand", "9diff2Fine"))
    P_, I, L, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
    head = [P_, I, I, I, I, I, I, I, F, I, I, P_, P_, P_, P_, P_, P_]
    coarse.argtypes, coarse.restype = head + [P_, L, L, L], ctypes.c_bool
    cand.argtypes, cand.restype = head + [P_, P_, P_, P_, L, P_, L, L, L], L
    fine.argtypes, fine.restype = head + [P_, P_, P_, F, L, L, L, L, L], ctypes.c_bool
    return coarse, cand, fine


def test_native_handout(tmp_path):
    import pytest
    if shutil.which("g++") is None or not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")):
        pytest.skip("no compiler or Python headers")
    env = dict(os.environ, TT_RELION_BACKEND="torch", TT_RELION_NATIVE="1", TT_RELION_BATCH="4",
               TT_RELION_BATCH_WAIT_MS="50", TT_RELION_CAND_WINDOW="300", PYTHONPATH=ROOT)
    for k in ("TT_RELION_RECORD", "TT_RELION_CHECK", "TT_RELION_SHAPE", "TT_RELION_DUMP"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, __file__, build(str(tmp_path))], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "native ok" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
    assert "native hand-out on" in r.stderr


def _main(lib_path):
    from tt_relion import relion
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_batch import _case
    coarse, cand, fine = load(lib_path)
    p = lambda a: a.ctypes.data  # noqa: E731

    mdl, eul, tx, ty, ir, ii, corr, g, P = _case(seed=3, n=11, O=40, T=7)
    (n, T), O = tx.shape, eul.shape[0]
    gv = [g[k] for k in ("mdlX", "mdlY", "mdlZ", "mdlInitY", "mdlInitZ", "maxR", "maxR2_padded", "padding_factor",
                         "imgX", "imgY")]
    rng = np.random.default_rng(5)
    dense = lambda e, i, t_sel=slice(None): relion.diff2_coarse_batch(  # noqa: E731
        mdl, e, tx[i][t_sel], ty[i][t_sel], np.zeros(len(tx[i][t_sel]), np.int64), ir[i:i + 1], ii[i:i + 1],
        corr[i:i + 1], **g)                                         # [T, O] of particle i alone
    # Own orientation sets for the fine calls: every second particle brings a subset of its own.
    own = [eul if i % 2 == 0 else np.ascontiguousarray(eul[rng.choice(O, 8 + i, replace=False)]) for i in range(n)]
    los = [rng.uniform(0, 3, O).astype(np.float32) for _ in range(2)]      # one caller with priors of its own
    lt = rng.uniform(0, 3, (n, T)).astype(np.float32)
    sig = 60
    rot = [rng.integers(0, len(own[i]), sig).astype(np.uint64) for i in range(n)]
    tsel = [np.sort(rng.choice(T, 3, replace=False)) for i in range(n)]
    tri = [tsel[i][rng.integers(0, 3, sig)].astype(np.uint64) for i in range(n)]
    for i in range(n):
        tri[i][:3] = tsel[i]
    bad = []

    def check(i, what, got, ref, tol=2e-5):
        rel = np.abs(got - ref).max() / np.abs(ref).max()
        if not rel < tol:
            bad.append((i, what, float(rel)))

    def worker(i):
        a = (p(mdl), *gv, p(eul), p(tx[i]), p(ty[i]), p(ir[i]), p(ii[i]), p(corr[i]))
        ref, lo = dense(eul, i), los[i == 1]
        out = np.full(O * T, 1.0, np.float32)
        if not coarse(*a, p(out), O, T, P):
            bad.append((i, "coarse declined"))
        check(i, "coarse", out.reshape(O, T) - 1.0, ref.T)
        idx, val, best = np.zeros(O * T, np.uint64), np.zeros(O * T, np.float32), ctypes.c_double()
        k = cand(*a, p(lo), p(lt[i]), p(idx), p(val), O * T, ctypes.byref(best), O, T, P)
        e = ref.astype(np.float64) + lo[None, :] + lt[i][:, None]
        d = (e - e.min()).T.ravel()                                 # RELION's order: orientation * T + translation
        w = relion._CAND_WINDOW
        sure, may = np.flatnonzero(d < w * (1 - 1e-4)), np.flatnonzero(d < w * (1 + 1e-4))
        if k < 0 or not (np.isin(sure, idx[:k]).all() and np.isin(idx[:k], may).all() and (np.diff(idx[:k].astype(np.int64)) > 0).all()):
            bad.append((i, "cand set", int(k), len(sure)))
        else:
            check(i, "cand best", np.array([best.value]), np.array([e.min()]))
            if np.abs(val[:k] - d[idx[:k].astype(np.int64)]).max() > 1e-4 * np.abs(e).max():
                bad.append((i, "cand delta"))
        for cap in (2,):                                            # more candidates than RELION has room for
            if len(sure) > cap and cand(*a, p(lo), p(lt[i]), p(idx), p(val), cap, ctypes.byref(best), O, T, P) != -1:
                bad.append((i, "cand cap"))
        a = (p(mdl), *gv, p(own[i]), p(tx[i]), p(ty[i]), p(ir[i]), p(ii[i]), p(corr[i]))
        out = np.full(sig, 2.0, np.float32)
        if not fine(*a, p(rot[i]), p(tri[i]), p(out), 0.5, len(own[i]), T, sig, P, sig):
            bad.append((i, "fine declined"))
        ref = dense(own[i], i)
        check(i, "fine", out - 2.0, ref[tri[i].astype(np.intp), rot[i].astype(np.intp)] + np.float32(0.5))

    for _ in range(2):
        th = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in th:
            t.start()
        for t in th:
            t.join(120)
        assert not any(t.is_alive() for t in th), "a caller never came back"
    st = relion.stats()
    assert not bad, bad
    assert st["batches"] < 2 * 4 * n and st["batched"] == 2 * 4 * n - 0, st      # grouped, and every call served
    print("native ok batches %d particles %d" % (st["batches"], st["batched"]))


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    _main(sys.argv[1])
    sys.stdout.flush()
    os._exit(0)
