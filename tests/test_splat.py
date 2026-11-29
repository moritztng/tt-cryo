"""The chip back-projection's host side (tt_relion/splat.py) with the kernel's own code run on the host: two batches
of orientations into the cubes, read back as float64 and laid into RELION's array, against RELION's splat formula in
float64 (the fp32 matrices and values as given). Gate: relative L2 < 1e-8 per array."""
import shutil
import tempfile

import numpy as np
import pytest

from tt_relion import splat


def _reference(eul, rows, r, pf, shape, init):
    """backproject's splat as RELION writes it, in float64: p = pf (e0 x + e1 y), a point with x' < 0 is negated and
    its value conjugated, trilinear weights on the eight voxels around p."""
    out = np.zeros((*shape, 3))
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    for e, v in zip(np.asarray(eul, np.float64), np.asarray(rows, np.float64)):
        p = np.stack([(e[3 * i] * x + e[3 * i + 1] * y) * pf for i in range(3)], -1)        # x', y', z'
        v = v.copy()
        neg = p[..., 0] < 0
        p[neg] = -p[neg]
        v[neg, 1] = -v[neg, 1]
        keep = (v != 0).any(-1)
        p, v = p[keep], v[keep]
        p0 = np.floor(p).astype(np.int64)
        f = p - p0
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    g = (f[:, 2] if dz else 1 - f[:, 2]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 0] if dx else 1 - f[:, 0])
                    np.add.at(out, (p0[:, 2] + dz - init[0], p0[:, 1] + dy - init[1], p0[:, 0] + dx), g[:, None] * v)
    return out


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ for the kernel's host build")
@pytest.mark.parametrize("size,C", [(32, 8), (64, 16), (106, 24)])
def test_volume_against_float64(size, C):
    rng = np.random.default_rng(size)
    r, pf, O = size // 2, 2, 12
    pad = 2 * pf * r + 3                                    # RELION's padded volume: x >= 0 half, y and z centred
    shape, init = (pad, pad, pad // 2 + 1), (-(pad // 2), -(pad // 2))
    eul = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel() for _ in range(2 * O)], np.float32)
    eul[0] = np.eye(3).ravel()                              # planes along the axes: zero matrix entries
    eul[1] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32).ravel()
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    rows = (rng.normal(size=(2 * O, 2 * r + 1, r + 1, 3)) * 2.0 ** rng.integers(-20, 12, (2 * O, 2 * r + 1, r + 1, 3))).astype(np.float32)
    rows[..., 2] = np.abs(rows[..., 2])
    rows[:, x * x + y * y >= r * r] = 0                     # RELION's pixel set: x < sqrt(r^2 - y^2)
    with tempfile.TemporaryDirectory() as tmp:
        h = splat.Host(r, pf, C, build=tmp)
        h.batch(eul[:O], rows[:O])
        h.batch(eul[O:], rows[O:])                          # the volume carries from batch to batch
        got = h.read(shape, init)
        assert not h.sums.any()                             # a read takes the volume
    want = _reference(eul, rows, r, pf, shape, init)
    for k, name in enumerate(("real", "imag", "weight")):
        l2 = np.linalg.norm(got[..., k] - want[..., k]) / np.linalg.norm(want[..., k])
        print(f"size {size} C {C} {name}: rel L2 {l2:.3g}")
        assert l2 < 1e-8


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ for the kernel's host build")
def test_serve_two_ops_on_a_segment():
    """device_server's "splat" and "splat_read" on plain memory, Host in place of the chip: same volume as direct calls."""
    rng = np.random.default_rng(1)
    r, pf, n = 16, 2, 5
    pad = 2 * pf * r + 3
    shape, init = (pad, pad, pad // 2 + 1), (-(pad // 2), -(pad // 2))
    eul = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel() for _ in range(n)], np.float32)
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    rows = rng.normal(size=(n, 2 * r + 1, r + 1, 3)).astype(np.float32)
    rows[:, x * x + y * y >= r * r] = 0
    with tempfile.TemporaryDirectory() as tmp:
        made = []
        make = lambda r_, pf_, cap: made.append(cap) or splat.Host(r_, pf_, 8, build=tmp)  # noqa: E731
        mem = bytearray(4 * splat.words(n, r))
        buf = np.ndarray((splat.words(n, r),), np.float32, mem)
        buf[:9 * n], buf[9 * n:] = eul.ravel(), rows.ravel()
        vol = splat.serve(None, {"op": "splat", "dims": [n, r, pf, 64]}, mem, make)
        vol = splat.serve(vol, {"op": "splat", "dims": [n, r, pf, 64]}, mem, make)
        assert made == [64]
        out = bytearray(8 * int(np.prod(shape)) * 3)
        assert splat.serve(vol, {"op": "splat_read", "dims": [*shape, *init]}, out, make) is vol
        got = np.ndarray((*shape, 3), np.float64, out)
        h = splat.Host(r, pf, 8, build=tmp)
        h.batch(eul, rows)
        h.batch(eul, rows)
        assert np.array_equal(got, h.read(shape, init)) and got.any()
        splat.serve(vol, {"op": "splat_read", "dims": [*shape, *init]}, out, make)
        assert not got.any()


SERVER = """
import json, sys
from multiprocessing import shared_memory
from tt_relion import splat
vol, segs = None, {}
print("ready", flush=True)
for line in sys.stdin:                              # the device server's loop, Host in place of the chip
    req = json.loads(line)
    if req["shm"] not in segs:
        segs[req["shm"]] = shared_memory.SharedMemory(name=req["shm"])
        segs[req["shm"]].unlink()
    for d in req.get("drop", ()):
        segs.pop(d).close()
    vol = splat.serve(vol, req, segs[req["shm"]].buf, lambda r, pf, cap: splat.Host(r, pf, 8, build=sys.argv[1]))
    print("ok", flush=True)
"""


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ for the kernel's host build")
def test_client_through_a_server_process():
    """_Server.splat / splat_read against a process that answers as the device server does."""
    import subprocess
    import sys
    import threading

    from tt_relion.relion import _Server
    rng = np.random.default_rng(2)
    r, pf = 16, 2
    pad = 2 * pf * r + 3
    shape, init = (pad, pad, pad // 2 + 1), (-(pad // 2), -(pad // 2))
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    with tempfile.TemporaryDirectory() as tmp:
        s = object.__new__(_Server)
        s.p = subprocess.Popen([sys.executable, "-c", SERVER, tmp], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        s.wait_ready(retries=0)
        s.lock, s.turn, s.got, s.sent = threading.Lock(), threading.Condition(threading.Lock()), 0, 0
        h = splat.Host(r, pf, 8, build=tmp)
        for n in (3, 7, 2):                                 # the segment grows once, then is reused
            eul = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel() for _ in range(n)], np.float32)
            rows = rng.normal(size=(n, 2 * r + 1, r + 1, 3)).astype(np.float32)
            rows[:, x * x + y * y >= r * r] = 0
            s.splat(eul, rows, r, pf, 64)
            h.batch(eul, rows)
        got = s.splat_read(shape, init)
        assert np.array_equal(got, h.read(shape, init)) and got.any()
        assert not s.splat_read(shape, init).any()
        s.p.stdin.close()
        assert s.p.wait(timeout=10) == 0


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ for the kernel's host build")
def test_rank_entry_points(monkeypatch):
    """relion.splat_batch / splat_volume as the bridge calls them, two stand-in chips: the sum of their volumes."""
    import queue
    import subprocess
    import sys
    import threading

    from tt_relion import relion
    rng = np.random.default_rng(3)
    r, pf = 16, 2
    pad = 2 * pf * r + 3
    shape, init = (pad, pad, pad // 2 + 1), (-(pad // 2), -(pad // 2))
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    with tempfile.TemporaryDirectory() as tmp:
        srvs = []
        for _ in range(3):                                  # the third chip gets no batch and is not read
            s = object.__new__(relion._Server)
            s.p = subprocess.Popen([sys.executable, "-c", SERVER, tmp], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            s.wait_ready(retries=0)
            s.lock, s.turn, s.got, s.sent, s.inflight = threading.Lock(), threading.Condition(threading.Lock()), 0, 0, 0
            srvs.append(s)
        turn = iter([srvs[0], srvs[1], srvs[0]])
        monkeypatch.setattr(relion, "_srv", srvs)
        monkeypatch.setattr(relion, "_server", lambda: next(turn))
        monkeypatch.setattr(relion, "_done", lambda s: None)
        h = splat.Host(r, pf, 8, build=tmp)
        for n in (4, 6, 3):
            eul = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel() for _ in range(n)], np.float32)
            rows = rng.normal(size=(n, 2 * r + 1, r + 1, 3)).astype(np.float32)
            rows[:, x * x + y * y >= r * r] = 0
            relion.splat_batch(memoryview(eul), memoryview(rows), n, r, float(pf))
            h.batch(eul, rows)
        out = np.ones((*shape, 3))
        relion.splat_volume(memoryview(out), *shape, *init)
        want = h.read(shape, init)
        assert not hasattr(srvs[2], "sshm")
        l2 = np.linalg.norm(out - 1 - want) / np.linalg.norm(want)
        assert l2 < 1e-12                                   # two chips' float64 volumes added, against one volume's exact sums
        for s in srvs:
            s.p.stdin.close()
            assert s.p.wait(timeout=10) == 0
