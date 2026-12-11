"""The chip back-projection's host side (tt_relion/splat.py) with the kernel's own code run on the host: two batches
of orientations into the cubes, read back as float64 and laid into RELION's array, against RELION's splat formula in
float64 on the float64 weighted images sum_t w_t A_t, (sum_t w_t) W (the fp32 matrices, images and weights as
given). Gate: relative L2 < 1e-8 per array."""
import shutil
import tempfile

import numpy as np
import pytest

from tt_relion import splat


def _batch(rng, r, particles, O, scale=False):
    """A batch as a rank sends it: per particle 1..9 shifted images and a weight image, O orientations each with a
    matrix, a particle and some of its translations (the second one more than a header holds) -> Host.batch's
    arguments."""
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    T = rng.integers(1, 10, particles)
    T[0] = splat.TM + 5
    first = np.cumsum(T + 1) - T - 1                        # a particle's images: W, then its A_t
    rows = rng.normal(size=(int((T + 1).sum()), 2 * r + 1, r + 1, 2))
    if scale:
        rows *= 2.0 ** rng.integers(-20, 12, rows.shape)
    rows = rows.astype(np.float32)
    rows[first, ..., 0] = np.abs(rows[first, ..., 0]) * (rng.random((particles, 2 * r + 1, r + 1)) > .1)   # some pixels dropped
    rows[first, ..., 1] = 0
    rows[:, x * x + y * y >= r * r] = 0                     # RELION's pixel set: x < sqrt(r^2 - y^2)
    eul = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel() for _ in range(O)], np.float32)
    eul[0] = np.eye(3).ravel()                              # planes along the axes: zero matrix entries
    eul[1] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32).ravel()
    part = rng.integers(0, particles, O)
    part[1] = 0
    cnt = np.array([rng.integers(1, T[p] + 1) for p in part])
    cnt[1] = T[0]
    timg = np.concatenate([first[p] + 1 + rng.permutation(T[p])[:c] for p, c in zip(part, cnt)])
    tw = rng.random(len(timg)) * 2.0 ** rng.integers(-12, 1, len(timg)) / 4
    return eul, first[part], cnt, timg, tw.astype(np.float32), rows


def _reference(eul, wimg, cnt, timg, tw, rows, r, pf, shape, init):
    """backproject's splat as RELION writes it, in float64: p = pf (e0 x + e1 y), a point with x' < 0 is negated and
    its value conjugated, trilinear weights on the eight voxels around p."""
    out = np.zeros((*shape, 3))
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    rows, tw, at = np.asarray(rows, np.float64), np.asarray(tw, np.float64), np.cumsum(cnt) - cnt
    for e, wi, c, a in zip(np.asarray(eul, np.float64), wimg, cnt, at):
        p = np.stack([(e[3 * i] * x + e[3 * i + 1] * y) * pf for i in range(3)], -1)        # x', y', z'
        w = tw[a:a + c]
        v = np.concatenate([np.tensordot(w, rows[timg[a:a + c]], 1), w.sum() * rows[wi, ..., :1]], -1)
        neg = p[..., 0] < 0
        p[neg] = -p[neg]
        v[neg, 1] = -v[neg, 1]
        keep = rows[wi, ..., 0] > 0
        p, v = p[keep], v[keep]
        p0 = np.floor(p).astype(np.int64)
        f = p - p0
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    g = (f[:, 2] if dz else 1 - f[:, 2]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 0] if dx else 1 - f[:, 0])
                    np.add.at(out, (p0[:, 2] + dz - init[0], p0[:, 1] + dy - init[1], p0[:, 0] + dx), g[:, None] * v)
    return out


def _box(r, pf):
    """RELION's padded volume: x >= 0 half, y and z centred -> (shape, init)."""
    pad = 2 * pf * r + 3
    return (pad, pad, pad // 2 + 1), (-(pad // 2), -(pad // 2))


def _request(b, r):
    """Host.batch's arguments as the words of a "splat" request, and its (O, K, n)."""
    dims = (len(b[0]), len(b[3]), len(b[5]))
    buf = np.zeros(splat.words(*dims, r), np.float32)
    for v, a in zip(splat.views(buf, *dims, r), b):
        v[:] = a
    return buf, dims


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ for the kernel's host build")
@pytest.mark.parametrize("size,C", [(32, 8), (64, 16), (106, 24)])
def test_volume_against_float64(size, C):
    rng = np.random.default_rng(size)
    r, pf = size // 2, 2
    shape, init = _box(r, pf)
    a, b = _batch(rng, r, 3, 12, scale=True), _batch(rng, r, 2, 12, scale=True)
    assert splat.nplanes(a[2]) > 12                         # an orientation with more terms than a header holds
    with tempfile.TemporaryDirectory() as tmp:
        h = splat.Host(r, pf, C, build=tmp)
        h.batch(*a)
        h.batch(*b)                                         # the volume carries from batch to batch
        got = h.read(shape, init)
        assert not h.sums.any()                             # a read takes the volume
    want = _reference(*a, r, pf, shape, init) + _reference(*b, r, pf, shape, init)
    for k, name in enumerate(("real", "imag", "weight")):
        l2 = np.linalg.norm(got[..., k] - want[..., k]) / np.linalg.norm(want[..., k])
        print(f"size {size} C {C} {name}: rel L2 {l2:.3g}")
        assert l2 < 1e-8


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++ for the kernel's host build")
def test_serve_two_ops_on_a_segment():
    """device_server's "splat" and "splat_read" on plain memory, Host in place of the chip: same volume as direct calls."""
    r, pf = 16, 2
    shape, init = _box(r, pf)
    b = _batch(np.random.default_rng(1), r, 2, 5)
    with tempfile.TemporaryDirectory() as tmp:
        made = []
        make = lambda r_, pf_, cap, icap: made.append((cap, icap)) or splat.Host(r_, pf_, 8, build=tmp)  # noqa: E731
        buf, dims = _request(b, r)
        mem = bytearray(buf.tobytes())
        vol = splat.serve(None, {"op": "splat", "dims": [*dims, r, pf, 64, 32]}, mem, make)
        vol = splat.serve(vol, {"op": "splat", "dims": [*dims, r, pf, 64, 32]}, mem, make)
        assert made == [(64, 32)]
        out = bytearray(8 * int(np.prod(shape)) * 3)
        assert splat.serve(vol, {"op": "splat_read", "dims": [*shape, *init]}, out, make) is vol
        got = np.ndarray((*shape, 3), np.float64, out)
        h = splat.Host(r, pf, 8, build=tmp)
        h.batch(*b)
        h.batch(*b)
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
    vol = splat.serve(vol, req, segs[req["shm"]].buf, lambda r, pf, cap, icap: splat.Host(r, pf, 8, build=sys.argv[1]))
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
    shape, init = _box(r, pf)
    with tempfile.TemporaryDirectory() as tmp:
        s = object.__new__(_Server)
        s.p = subprocess.Popen([sys.executable, "-c", SERVER, tmp], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        s.wait_ready(retries=0)
        s.lock, s.turn, s.got, s.sent = threading.Lock(), threading.Condition(threading.Lock()), 0, 0
        h = splat.Host(r, pf, 8, build=tmp)
        for n in (3, 7, 2):                                 # the segment grows once, then is reused
            b = _batch(rng, r, 2, n)
            s.splat(b, r, pf, 64, 32)
            h.batch(*b)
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
    shape, init = _box(r, pf)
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
            b = _batch(rng, r, 2, n)
            relion.splat_batch(*(memoryview(np.ascontiguousarray(a, t)) for a, (_, t, _) in zip(b, splat.fields(0, 0, 0, r))), len(b[0]), len(b[3]), len(b[5]), r, float(pf))
            h.batch(*b)
        out = np.ones((*shape, 3))
        relion.splat_volume(memoryview(out), *shape, *init)
        want = h.read(shape, init)
        assert not hasattr(srvs[2], "sshm")
        l2 = np.linalg.norm(out - 1 - want) / np.linalg.norm(want)
        assert l2 < 1e-12                                   # two chips' float64 volumes added, against one volume's exact sums
        for s in srvs:
            s.p.stdin.close()
            assert s.p.wait(timeout=10) == 0


def test_chip_read_cubes_allocates_on_device_and_batch_reuses_buffers():
    """Chip.read_cubes uses allocate_tensor_on_device (no 4.6 GB host zero+H2D) and batch reuses staging buffers."""
    class _FakeTTNN:
        int32 = "int32"
        ROW_MAJOR_LAYOUT = "RM"
        DRAM_MEMORY_CONFIG = "DRAM"

        def __init__(self):
            self.allocs = []
            self.deallocs = []
            self.puts = 0

        class Shape(tuple):
            def __new__(cls, dims):
                return super().__new__(cls, dims)

        def allocate_tensor_on_device(self, shape, dtype, layout, dev, mem_cfg):
            arr = np.zeros(tuple(shape), dtype=np.int32)
            self.allocs.append((tuple(shape), dtype, layout))
            return arr

        def to_torch(self, t):
            class _T:
                def __init__(self, a):
                    self._a = a

                def numpy(self):
                    return self._a

            return _T(t)

        def deallocate(self, t):
            self.deallocs.append(t)

    fake = _FakeTTNN()
    chip = object.__new__(splat.Chip)
    chip.ttnn = fake
    chip.dev = object()
    chip.org = np.zeros((4, 3), dtype=np.int64)
    chip.S = 5
    chip.r = 4
    chip.pf = 2
    chip.O = 32
    chip.I = 64
    chip.head = None
    chip.norm = None
    chip._hdr = np.zeros((2 * chip.O, splat.HW), np.uint32)
    chip._nrm = np.zeros((1, chip.O * 3), np.uint32)
    chip._prev_h = 0
    chip._prev_m = 0
    chip._img = None
    chip._prev_n = 0
    ran = []
    chip._run = lambda mode, nh, second: ran.append((mode, nh, second.shape))
    chip._put = lambda a: (setattr(fake, "puts", fake.puts + 1) or a.copy())

    res = chip.read_cubes()
    assert res.shape == (4, chip.S**3 * 3)
    assert res.dtype == np.float64
    assert fake.puts == 0
    assert fake.allocs == [((4, chip.S**3 * 6), "int32", "RM")]
    assert len(fake.deallocs) == 1
    assert ran == [(3, 0, (4, chip.S**3 * 6))]

    rng = np.random.default_rng(7)
    b1 = _batch(rng, chip.r, 1, 4)
    n1 = len(b1[5])
    chip.batch(*b1)
    assert chip._img is None
    assert ran[-1][2] == (n1 * (2 * chip.r + 1), (chip.r + 1) * 2)
    b2 = _batch(rng, chip.r, 1, 2)
    n2 = len(b2[5])
    chip.batch(*b2)
    assert chip._img is None
    assert ran[-1][2] == (n2 * (2 * chip.r + 1), (chip.r + 1) * 2)


def test_splat_serve_compact_f32():
    rng = np.random.default_rng(19)
    C = 8
    S = C + 1
    org = splat.cubes(10, 2, C)
    cubes_f64 = rng.normal(size=(len(org), S**3 * 3)).astype(np.float64)

    class _FakeVol:
        def __init__(self):
            self.C, self.S, self.org = C, S, org
        def read_cubes(self):
            return cubes_f64

    mem_f32 = bytearray(16 + 4 * cubes_f64.size)
    splat.serve(_FakeVol(), {"op": "splat_read", "dims": [41, 41, 21, -20, -20], "compact": 1, "f32": 1}, mem_f32, None)
    hdr = np.ndarray((2,), np.int64, mem_f32)
    assert tuple(hdr) == (C, len(org))
    got = np.ndarray(cubes_f64.shape, np.float32, mem_f32, 16)
    assert np.array_equal(got.view(np.uint32), cubes_f64.astype(np.float32).view(np.uint32))


