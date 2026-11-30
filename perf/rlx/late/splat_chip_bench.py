"""One-chip gate of the chip back-projection as the job will call it (tt_relion/splat.py Chip) against the kernel's own
code on the host (splat.Host): O orientations of size-SIZE particles a batch (17 orientations, 6 shifted images and
62 terms a particle, the it026 means), two batches into the same resident volume.
Parity: every word of every cube's integer sums, then every bit of the float64 volume laid into RELION's array.
Timing: the second batch (the first builds the kernel), upload and chip run apart; the read (its program is built by a
read of the empty volume first; a read leaves the volume zero, checked). AICLK is sampled during the timed runs.
  TT_VISIBLE_DEVICES=20 timeout 900 python splat_chip_bench.py [SIZE=258] [O=2048]
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")             # the host build's cube walk: other rows' arms may be timing

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from _tt import Clock, open_dev  # noqa: E402

from tt_relion import splat  # noqa: E402

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 258
O = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else 1         # dataflow processors a tile
r, pf, PO, PT = SIZE // 2, 2, 17, 6                         # orientations and shifted images a particle
NP = O // PO
pad = 2 * pf * r + 3
shape, init = (pad, pad, pad // 2 + 1), (-(pad // 2), -(pad // 2))
rng = np.random.default_rng(0)
load1 = lambda: open("/proc/loadavg").read().split()[0]  # noqa: E731


def batch_data():
    """Host.batch's arguments, and the pixels the batch splats."""
    eul = np.array([np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel() for _ in range(NP * PO)], np.float32)
    y, x = np.meshgrid(np.arange(-r, r + 1), np.arange(r + 1), indexing="ij")
    img = (rng.normal(size=(NP, 1 + PT, 2 * r + 1, r + 1, 2)) * 2.0 ** rng.integers(-30, 21, (NP, 1 + PT, 2 * r + 1, r + 1, 2))).astype(np.float32)
    img[:, 0, ..., 0], img[:, 0, ..., 1] = np.abs(img[:, 0, ..., 0]), 0     # image 0 of a particle is W
    img[:, :, x * x + y * y >= r * r] = 0                   # RELION's pixel set
    part = np.repeat(np.arange(NP), PO)
    cnt = np.tile(np.array([4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3]), NP)        # 62 terms
    timg = np.concatenate([p * (1 + PT) + 1 + rng.permutation(PT)[:c] for p, c in zip(part, cnt)])
    tw = (rng.random(len(timg)) * 2.0 ** rng.integers(-10, 0, len(timg))).astype(np.float32)
    return (eul, part * (1 + PT), cnt, timg, tw, img.reshape(-1, 2 * r + 1, r + 1, 2)), int((img[:, 0, ..., 0] > 0).sum()) * PO


dev, nodes = open_dev()
t0 = time.perf_counter()
chip = splat.Chip(dev, r, pf, planes=NP * PO, images=NP * (1 + PT), procs=PROCS)
t_init = time.perf_counter() - t0
host = splat.Host(r, pf)
empty = chip.read(shape, init)                              # builds the read program
clk = Clock(nodes)
ts, px = [], 0
for i in range(2):
    b, px = batch_data()
    chip.batch(*b)
    ts.append(chip.t)
    t0 = time.perf_counter()
    host.batch(*b)
    t_host = time.perf_counter() - t0
lo, med = clk.stop()
words = chip.words()
print(json.dumps(dict(check="chip batch", procs=PROCS, size=SIZE, cube=splat.CUBE, cores=len(chip.cores), cubes=len(chip.org), particles=NP, orientations=NP * PO, images=NP * (1 + PT), batches=2,
                      pixels_a_batch=px, words=int(words.size), words_nonzero=int((words != 0).sum()),
                      words_differ=int((words != host.sums).sum()), s_init=round(t_init, 3), s_upload=round(ts[1][0], 4),
                      s_chip=round(ts[1][1], 4), s_chip_first=round(ts[0][1], 4), s_host_threads=round(t_host, 3),
                      chip_ms_a_particle=round(ts[1][1] / NP * 1e3, 2), upload_ms_a_particle=round(ts[1][0] / NP * 1e3, 2),
                      aiclk_min=lo, aiclk_med=med, load1=load1())), flush=True)
del words
clk = Clock(nodes)
t0 = time.perf_counter()
got = chip.read(shape, init)
t_read = time.perf_counter() - t0
lo, med = clk.stop()
want = host.read(shape, init)
print(json.dumps(dict(check="chip read", shape=list(shape), sums=int(want.size), sums_nonzero=int((want != 0).sum()),
                      bits_differ=int((got.view(np.uint64) != want.view(np.uint64)).sum()), s_read=round(t_read, 3),
                      nonzero_before_first_batch=int((empty != 0).sum()), words_nonzero_after_read=int((chip.words() != 0).sum()),
                      aiclk_min=lo, aiclk_med=med, load1=load1())), flush=True)
