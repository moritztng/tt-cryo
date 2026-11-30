# Host only, no chip. A rank's --j threads in a closed loop through the real bridge (_collect, the batch stacking,
# _resident_d2) against stand-in chips that copy the request like _Server.d2 and then sleep a batch time, one batch
# at a time each. Shapes are the 32-chip job's it004: a coarse call brings the iteration's 4,608 orientations and 21
# translations on a 420-pixel image, a fine call 27 orientations of its own and 40 translations on 11,704 pixels.
# Prints particles per second, the chips' busy share and where the threads waited.
# usage: loop_bench.py threads chips seconds [think_ms] [coarse_ms] [fine_ms]
# LOCK_MS=<ms>: each call also holds the interpreter lock that long (pure Python), half before and half after the batch.
# BURN_MS=<ms>: each particle also burns that much CPU outside the lock (RELION's own work), so the cores are contended.
# NATIVE=1: the threads call the bridge itself (tt_bridge.cpp built as a library, TT_RELION_NATIVE=1), as RELION's do.
import hashlib
import json
import os
import queue
import sys
import threading
import time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
os.environ.setdefault("TT_RELION_BATCH", "32")
os.environ.setdefault("TT_RELION_BATCH_ROWS", "1024")
os.environ.setdefault("TT_RELION_BATCH_WAIT_MS", "50")
os.environ.setdefault("TT_RELION_OWN_FORM", "1")
os.environ.setdefault("TT_RELION_OWN_DIRECT", "1")
os.environ.setdefault("TT_RELION_PROFILE", "1")
os.environ.setdefault("TT_RELION_CAND_WINDOW", "40")
NATIVE = os.environ.get("NATIVE", "") not in ("", "0")
if NATIVE:
    os.environ["TT_RELION_NATIVE"] = "1"
from tt_relion import relion  # noqa: E402

J, K, SECS = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
THINK, T_C, T_F = (float(sys.argv[i]) / 1e3 if len(sys.argv) > i else d for i, d in ((4, 0.02), (5, 0.077), (6, 0.090)))
relion._BACKEND, relion._RESIDENT = "ttnn", True
LOCK = float(os.environ.get("LOCK_MS", "0")) / 2e3
BURN, _junk = float(os.environ.get("BURN_MS", "0")) / 1e3, bytes(1 << 18)


def burn():
    t = time.thread_time()
    while time.thread_time() - t < BURN:
        hashlib.sha256(_junk)                   # releases the lock


def hold():
    t = time.thread_time()
    while time.thread_time() - t < LOCK:
        sum(range(500))


class Chip:
    """The host side of _Server.d2 without the device: the same copies into a segment, the request line, the
    staged order, then the batch time asleep."""
    guest = False

    def __init__(self, i):
        self.chip, self.inflight, self.t_sent, self.model_key = str(i), 0, 0.0, None
        self.c, self.lock, self.run = {"rt_s": 0.0, "copy_s": 0.0}, threading.Lock(), threading.Lock()
        self.busy_s = 0.0

    def d2(self, mdl_mv, model, eul, x, y, xr, xi, w, tx, ty, pn, ref_key, prior=None, own=None):
        N, R, O = xr.shape[0], tx.size, eul.shape[0]
        parts = [eul, x, y, xr, xi, w, tx, ty, pn] + ([] if prior is None else [prior[0], prior[1]])
        t0 = time.time()
        with self.lock:
            buf = np.empty(sum(a.size for a in parts), np.float32)
            o = 0
            for a in parts:
                buf[o:o + a.size] = a.reshape(-1)
                o += a.size
            json.dumps({"op": "d2", "dims": [N, R, O, x.shape[0]], "model": model, "ref_key": ref_key})
            self.model_key, self.t_sent = model[0], time.time()
            relion._staged()
            t1 = self.t_sent
        with self.run:                          # behind the batch before it, as a staged request is
            dt = T_C if own is None else T_F
            time.sleep(dt)
            self.busy_s += dt
        t2 = time.time()
        if own is not None:
            nt = np.bincount(pn.astype(np.int64), minlength=N)
            out = [np.zeros((t_, o_), np.float32) for t_, o_ in zip(nt, own)]
        else:
            n = 50 * N                          # ~50 candidates a particle
            out = (np.sort(np.random.randint(0, R, n)).astype(np.int32), np.random.randint(0, O, n).astype(np.int32),
                   np.zeros(n, np.float32), np.zeros(N))
        self.c["rt_s"] += t2 - t1
        self.c["copy_s"] += t1 - t0 + time.time() - t2
        return out


relion._srv[:] = [Chip(i) for i in range(K)]
relion._free = queue.Queue()
mdl = np.random.rand(1 << 20).astype(np.float32)
eul_c = np.random.rand(4608, 9).astype(np.float32)
lo, geom_c, geom_f = np.zeros(4608, np.float32), (64, 64, 33, 0, 0, 14, 196, 2, 15, 28), (64, 64, 33, 0, 0, 76, 5776, 2, 77, 152)
done, stop = [0] * J, []
if NATIVE:
    import ctypes
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tests"))
    import test_native
    n_coarse, n_cand, n_fine = test_native.load(test_native.build(tempfile.mkdtemp()))
    p = lambda a: a.ctypes.data  # noqa: E731


def worker(i):
    """One particle after the other through RELION's two entry points, with buffers shaped like RELION's."""
    rng = np.random.default_rng(i)
    ic, wc = rng.random((2, 420), np.float32), np.ones(420, np.float32)
    im, wf = rng.random((2, 11704), np.float32), np.ones(11704, np.float32)
    wc[::4] = 0
    wf[::5] = 0
    txc, lt = rng.random((2, 21), np.float32), np.zeros(21, np.float32)
    txf = rng.random((2, 148), np.float32)
    idx, val = np.zeros(4608 * 21, np.uint64), np.zeros(4608 * 21, np.float32)
    while not stop:
        time.sleep(THINK)                       # RELION's own work on the particle, outside the interpreter
        burn()
        hold()
        if NATIVE:
            best = ctypes.c_double()
            n_cand(p(mdl), *geom_c, p(eul_c), p(txc[0]), p(txc[1]), p(ic[0]), p(ic[1]), p(wc), p(lo), p(lt), p(idx), p(val),
                   idx.size, ctypes.byref(best), 4608, 21, 420)
        else:
            relion.diff2_coarse_cand(mdl, eul_c, txc[0], txc[1], ic[0], ic[1], wc, lo, lt, idx, val, *geom_c, 4608, 21, 420)
        hold()
        eul_f = rng.random((27, 9), np.float32)
        trans = rng.choice(148, 40, replace=False).astype(np.uint64)
        rot_idx, trans_idx = rng.integers(0, 27, 270).astype(np.uint64), trans[rng.integers(0, 40, 270)]
        trans_idx[:40] = trans
        out = np.zeros(270, np.float32)
        hold()
        if NATIVE:
            n_fine(p(mdl), *geom_f, p(eul_f), p(txf[0]), p(txf[1]), p(im[0]), p(im[1]), p(wf), p(rot_idx), p(trans_idx), p(out),
                   0.0, 27, 148, 270, 11704, 27)
        else:
            relion.diff2_fine(mdl, eul_f, txf[0], txf[1], im[0], im[1], wf, rot_idx, trans_idx, out, *geom_f, 0.0,
                              27, 148, 270, 11704, 27)
        hold()
        done[i] += 1


th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(J)]
t0, c0 = time.time(), time.process_time()
for t in th:
    t.start()
time.sleep(2.0)                                 # warm-up: the first batches hash the model and the pixel sets
with relion._glock:
    t0, c0, done[:] = time.time(), time.process_time(), [0] * J
    relion._stats.update(batches=0, batched=0, lead_s=0.0)
    for k_ in relion._waits:
        relion._waits[k_] = 0.0
    for k_ in relion._gaps:
        relion._gaps[k_] = 0.0
    for s in relion._srv:
        s.busy_s, s.c["rt_s"] = 0.0, 0.0
    relion._lock_ms()
time.sleep(SECS)
span, cpu, n = time.time() - t0, time.process_time() - c0, sum(done)
busy = sum(s.busy_s for s in relion._srv)
w, st = relion._waits, relion._stats
print(f"lock_ms {LOCK * 2e3:.2f} threads {J} chips {K} yield_ms {relion._YIELD * 1e3:.0f} switch_ms {sys.getswitchinterval() * 1e3:.0f}: "
      f"{n / span:.0f} particles/s, chip busy share {busy / (K * span):.2f}, in flight {J * span / max(n, 1):.2f} s a particle, "
      f"process cpu {cpu / span:.2f} cores ({1e3 * cpu / max(n, 1):.2f} cpu-ms a particle), batches {st.get('batches', 0)} mean {st.get('batched', 0) / max(1, st.get('batches', 0)):.1f}, "
      f"lead - rt {(st.get('lead_s', 0) - sum(s.c['rt_s'] for s in relion._srv)) / max(1, st.get('batches', 0)) * 1e3:.1f} ms a batch, "
      f"wait thread-s a particle: stand {w['stand'] / max(n, 1):.3f} queue {w['queue'] / max(n, 1):.3f} "
      f"chip {w['chip'] / max(n, 1):.3f} wake {w['wake'] / max(n, 1):.3f}", flush=True)
g = relion._gaps
print(f"lock_ms mean/max {relion._lock_ms()}, chip idle share: starve {g['starve'] / (K * span):.3f} lead {g['lead'] / (K * span):.3f} "
      f"long {g['long'] / (K * span):.3f}", flush=True)
stop.append(1)
os._exit(0)
