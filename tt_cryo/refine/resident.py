"""diff2 on the chip from raw operands: the device-resident form of RELION's coarse and fine kernels.

RELION's accelerated kernels compute, per particle, d2(o, t) = sum_p w_p |P_o(p) - S_t(p) X(p)|^2 with
w = corr / 2, P_o the reference projected at orientation o, and S_t a translation phase. Expanded,
    d2 = sum w |X|^2  +  sum w |P_o|^2  -  2 sum w Re(conj(P_o) S_t X),
the last two are matrix products with the projections [O, K] on one side for every particle of a batch. Here
the projections are made on the chip from the model (proj_rot), both products run as exact Ozaki digit
products (oz_cut, oz_fused, oz_combine) and the three terms are combined on the chip in double-fp32. The host
sends images, weights, translations and Euler matrices and reads back d2.

One instance per chip, used by tt_relion.device_server. The steps are the ones perf/rlx/resident/global_pass.py
measured against float64 on real particles; that script stays the precision reference.
"""
from collections import OrderedDict
import contextlib
import fcntl
import os
import tempfile
import sys
import time

import numpy as np
import torch
import ttnn

from .fast_ops import (_INV_FACE, direct_operands_fast, direct_operands_rm_fast, direct_pages_par_fast, pack_rot_fast, project_2d_multi_host,
                       unpack_fused_d2_fast,
                       dense_window_cut_fast, nx_f64_fast, shift_operands_kchip_fast, shift_operands_reim_fast, slot_to_dst_flat, slot_to_dst_rm,
                       own_window_cut_fast, unpack_fold_fast, unpack_shells_fast, window_cut_fast, window_cut_idx_fast)
from .oz_fused import cand_compact, cand_compact_many, oz_all, oz_combine, oz_cut, oz_fused, row_min_enqueue, row_min_finish
from .d2_assemble import d2_assemble, shift_combine, shift_turn_combine, shift_turn_combine_reim

_DEVICE_MULTI_CQ: dict[int, bool] = {}
_MALLOPT_DONE = False


def _tune_glibc_malloc() -> None:
    global _MALLOPT_DONE
    if _MALLOPT_DONE:
        return
    _MALLOPT_DONE = True
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.mallopt.restype = ctypes.c_int
        libc.mallopt(-3, 128 * 1024 * 1024)  # M_MMAP_THRESHOLD = 128 MB
        libc.mallopt(-1, -1)                 # M_TRIM_THRESHOLD = disabled
    except Exception:
        pass


def default_num_command_queues() -> int:
    """Return configured command queue count (TT_CRYO_NUM_CQS, default 2; 1 forces 1-CQ fallback)."""
    raw = os.environ.get("TT_CRYO_NUM_CQS", "2").strip()
    try:
        return 1 if int(raw) <= 1 else 2
    except ValueError:
        return 2


def open_device_2cq(device_id: int = 0, *, num_command_queues: int | None = None):
    """Open a Blackhole device with 2 command queues by default, falling back automatically to 1-CQ."""
    _tune_glibc_malloc()
    n_cqs = default_num_command_queues() if num_command_queues is None else int(num_command_queues)
    if n_cqs >= 2:
        try:
            dev = ttnn.open_device(device_id=device_id, num_command_queues=2)
            _DEVICE_MULTI_CQ[id(dev)] = True
            return dev
        except Exception:
            pass
    dev = ttnn.open_device(device_id=device_id)
    _DEVICE_MULTI_CQ[id(dev)] = False
    return dev


def has_multi_cq(device) -> bool:
    """Return True if device has >= 2 hardware command queues and TT_CRYO_NUM_CQS != 1."""
    if device is None or default_num_command_queues() <= 1:
        return False
    key = id(device)
    cached = _DEVICE_MULTI_CQ.get(key)
    if cached is not None:
        return cached
    try:
        ev = ttnn.record_event(device, 1)
        ttnn.wait_for_event(0, ev)
        _DEVICE_MULTI_CQ[key] = True
        return True
    except Exception:
        _DEVICE_MULTI_CQ[key] = False
        return False
_OZ_CAND_COMPACT = cand_compact
from . import proj_lerp as _proj_lerp
from .proj_lerp import G_MAX, T_MAX, VP, corner_table, corner_table_blk16, direct_pages, proj_rot, proj_rot_blk16

fold_lanes_fp32 = getattr(_proj_lerp, "fold_lanes_fp32", None)

KRUN = 480      # oz_fused's longest K run (15 tiles)
# TT_RELION_K_FIT=1: the product's runs are sized to K. Padded to whole 480-wide runs, a 576-column product (285
# pixels) runs 960 columns and a 2,048-column one 2,400; fitted they run 576 (2 runs of 9 tiles) and 2,080 (5 of 13).
K_FIT = os.environ.get("TT_RELION_K_FIT", "1") not in ("", "0")
# TT_RELION_OZ_ALL=1: fused all-diagonals Ozaki product + oz_combine epilogue (no S tensor in DRAM, 1 pass over A/B
# per K-run). Default 1 after 1-chip bit-exact check, float64 replay gate (160/160), and 8-chip ABBA.
OZ_ALL = os.environ.get("TT_RELION_OZ_ALL", "1") not in ("", "0")
# TT_RELION_COARSE_HIFI4: 0=off (Ozaki), 1=single-pass HiFi4 fp32_dest_acc matmul for coarse cross+norm,
# 2=HiFi4 matmul for coarse cross + Ozaki for coarse norm (zero same-sign bias on norm).
COARSE_HIFI4 = int(os.environ.get("TT_RELION_COARSE_HIFI4", "0"))
MULTI2D_HIFI4 = int(os.environ.get("TT_RELION_MULTI2D_HIFI4", "1"))
# 1: for COARSE_HIFI4=1, do not round rows up to oz_fused's RBLK=512 in _layout; minimize (rows + nb, nb) instead so
# N=22..32 x T=21 batches stay on chip _shift with nb=32, rows=672 rather than falling back to host _operands (nb=512).
HIFI4_LAYOUT = os.environ.get("TT_RELION_HIFI4_LAYOUT", "1") not in ("", "0")
RBLK = 512      # oz_fused row block
OBLK = 256      # oz_fused column block
# share of free DRAM a held reference set may take (a global set that fits is projected once per model)
REF_FRAC = float(os.environ.get("TT_RELION_REF_FRAC", "0.3333"))
OCH = max(OBLK, int(os.environ.get("TT_RELION_OCH", "4096")) // OBLK * OBLK)
OCH_HIFI4 = max(OBLK, int(os.environ.get("TT_RELION_OCH_HIFI4", "12288")) // OBLK * OBLK)
SHIFT_FUSED = os.environ.get("TT_RELION_SHIFT_FUSED", "1") not in ("", "0")     # orientations per product. Each chunk is
                # its own run of programs, so a small batch (one 512-row tile) may be cheaper on fewer, wider chunks
RUP = 64        # uploaded rows come in whole steps of this: a fine pass has a new row count on every call, and
                # each new shape costs seconds of program builds
TBLK = 1 << 14  # voxels per block of the table build (1 MB of table)
K_PACK = os.environ.get("TT_RELION_K_PACK", "1") not in ("", "0")
SUB = os.environ.get("TT_RELION_SUBPHASE", "") not in ("", "0")   # split prod_s and read_s (a device sync per step: a profile, not a rate)
OPT = int(os.environ.get("TT_RELION_OP_THREADS", "4"))     # host threads that build a batch's image operand
# TT_RELION_SYNC_SLEEP=<f>: before it waits for the chip at a phase mark, the server sleeps f times the shortest time
# that phase has taken at the same shapes (the first run aside: it holds the program build). A wait on the device
# keeps one host thread busy for as long as it lasts; a sleep does not, and the cores go to RELION's threads. Default
# 0.85 (0 turns it off). Below 1 the sleep ends before the chip does unless a phase got faster than it has ever been.
SYNC_SLEEP = float(os.environ.get("TT_RELION_SYNC_SLEEP", "0.85"))
_MODEL_LOG = os.environ.get("TT_RELION_MODEL_LOG", "0") not in ("", "0")   # set_model splits (device_server.py)
# TT_RELION_SYNC_RECENT=<n>: predict from the shortest of a phase's last n runs instead of its shortest ever (0). On
# a loaded host a phase runs well over its shortest ever, and the wait after the sleep is a spinning thread. A sleep
# that overshoots is booked as the phase's time, so the prediction comes back down by SYNC_SLEEP a run.
SYNC_RECENT = int(os.environ.get("TT_RELION_SYNC_RECENT", "8"))
# TT_RELION_SYNC_QUANTILE=<q>: quantile of recent phase times used by SYNC_SLEEP (0.0 = min, 0.5 = median). On a
# CPU-saturated Galaxy host, 0.5 avoids min-biased under-sleeping that burns thousands of CPU-s in synchronize_device.
SYNC_QUANTILE = max(0.0, min(1.0, float(os.environ.get("TT_RELION_SYNC_QUANTILE", "0.0"))))


def _pred_val(p):
    if not p:
        return 0.0
    if SYNC_QUANTILE <= 0.0 or len(p) == 1:
        return min(p)
    s = sorted(p)
    idx = min(len(s) - 1, int(SYNC_QUANTILE * (len(s) - 1)))
    return s[idx]
# Column tiles per unit of the own-form products (0: one unit per particle and digit, the widest). The fused product
# hands whole units (digit k, row block, column block) to cores and unit k costs k + 1 digit pairs: q particles of
# one row tile and one column block are q n unequal units, fewer than the cores of a chip, so the largest unit sets
# the wall. Narrower units give every core several (with TT_RELION_OZ_ZIG balanced), at more B fetches per product.
OWN_NB = int(os.environ.get("TT_RELION_OWN_NB", "0"))
# 1: d2_own forms sum w |ref - img|^2 directly in float32 on the core that projects (proj_rot with img), with no digit
# product: one program for all orientations of a batch. It takes T_MAX translations per particle; a particle with more
# takes another pass.
OWN_DIRECT = int(os.environ.get("TT_RELION_OWN_DIRECT", "0"))
# 1: FOLD=3 packed float32 shell sums + exact 64-bit d2 total (halves fine readback tensor D; bit-exact d2).
SHELL_F32 = os.environ.get("TT_RELION_SHELL_F32", "1") not in ("0", "")
SHELL_BF16 = os.environ.get("TT_RELION_SHELL_BF16", "0") not in ("0", "")
# 1: the chip adds the direct form's 1,024 lane sums itself (exactly, in the writer) and 256 B per orientation come
# back. 0: the lane sums come back, 4 KB per (orientation, translation), and are added here.
OWN_FOLD = int(os.environ.get("TT_RELION_OWN_FOLD", "0"))
# 1: replace proj_rot scalar RISC-V fold with FPU 2-slice bf16->fp32 reduction (fold_lanes_fp32)
FAST_FOLD = int(os.environ.get("TT_RELION_FAST_FOLD", "1"))
# d2 uploads each particle's weighted image once and the chip makes the translated rows (Resident._shift). The host
# form (TT_RELION_CHIP_SHIFT=0) builds every row in float64 and uploads all of them: 84 MB for a fine batch of
# 21 particles, 250 ms of a busy host per batch against 18 ms on the chip.
SHIFT = os.environ.get("TT_RELION_CHIP_SHIFT", "1") not in ("", "0")
WIDE = os.environ.get("TT_RELION_PAGE_WIDE", "1") != "0"    # a program's page groups are one tensor, made in one build
# 1: the page build makes a translation's phase once for its re and im page (half the tiles through the phase ops), and
# a chunk's pages are the re pages, the im pages, then g
HALF = WIDE and os.environ.get("TT_RELION_PAGE_HALF", "1") not in ("", "0")
# 1: HALF combine uses ttnn.addcmul (4 full-width ops instead of 6); opt-in until float64-gated on a chip
PAGE_FMA = os.environ.get("TT_RELION_PAGE_FMA", "0") not in ("", "0")
# 1: fused generic_op direct_pages kernel replaces ~29 ttnn ops in _direct_pages (bit-exact vs HALF, 2.7x faster imgdig)
PAGE_KERN = HALF and os.environ.get("TT_RELION_PAGE_KERN", "1") not in ("", "0")
# While the chip runs a phase the server would sleep (SYNC_SLEEP) or spin (SYNC_SLEEP 0); with OVERLAP it first makes the
# host operands of the request waiting behind this one (Resident.hook, set by the server), so that batch's host part is
# off the chip's time.
OVERLAP = os.environ.get("TT_RELION_OVERLAP", "1") not in ("", "0")
GROUPS = min(G_MAX, int(os.environ.get("TT_RELION_PAGE_GROUPS", G_MAX)))   # page groups a direct program takes; 1 = one program per 16 translations
# 1: pipeline all coarse orientation chunks (prod + row_min) without per-chunk device syncs and sleep-wait cand_compact_many
COARSE_PIPE = os.environ.get("TT_RELION_COARSE_PIPE", "1") not in ("", "0")
# 1: elide redundant host/imgdig/post-read synchronize_device barriers when SUB=0 so direct_pages+proj_rot and coarse shift+prod execute back-to-back
PIPE_FINE = os.environ.get("TT_RELION_PIPE_FINE", "1") not in ("", "0")
# 1: overlap d2_own CQ-1 D2H + host unpack + reply of batch K with direct_pages + proj_rot of batch K+1 across staged RPCs
PIPE_RPC = os.environ.get("TT_RELION_PIPE_RPC", "1") not in ("", "0")
DEFERRED_RPC = object()
# 1: the chip builds the model's corner table itself (proj_lerp.corner_table) and the host uploads the model, an eighth
# of the table. With 32 chips on a host the 12 GB tables of the last iteration held every chip for 111 to 250 s.
CHIP_TABLE = int(os.environ.get("TT_RELION_CHIP_TABLE", "0"))
PROJ_BLK16 = int(os.environ.get("TT_RELION_PROJ_BLK16", "1"))
# Chips of a host that upload a large table at once. With CHIP_TABLE=1 the upload is 8 B/voxel (~1.5 GB at final,
# vs 12 GB when host-built), so 16 concurrent turns cut 32-chip Galaxy serialization from 4 waves to 2.
TURNS = int(os.environ.get("TT_RELION_TABLE_TURNS", "16" if CHIP_TABLE else "4"))
MAX_MODELS = int(os.environ.get("TT_RELION_MAX_MODELS", "256"))
DRAM_HEADROOM = int(os.environ.get("TT_RELION_DRAM_HEADROOM_MB", "4096")) << 20


def _nb(tiles, most):
    """the widest column block of at most `most` tiles that divides `tiles` (OWN_NB caps it)"""
    most = min(most, OWN_NB) if OWN_NB > 0 else most
    return max(d for d in range(1, most + 1) if tiles % d == 0)
FAR = 3000.0    # pixel coordinate of a pad pixel: outside every radius, so it projects to zero
FARP = 1e30     # -log prior / 2 of an excluded orientation and of a pad column: never inside a window


def _pool(p=[]):
    if not p:
        from concurrent.futures import ThreadPoolExecutor
        p.append(ThreadPoolExecutor(OPT))
    return p[0]


def _amax(a, axis):
    """max |a| along an axis, without the |a| temporary."""
    return np.maximum(a.max(axis), -a.min(axis)).astype(np.float64)


def k_pad(K):
    """K rounded up to the fewest equal runs oz_fused takes."""
    nrun = -(-K // KRUN)
    return nrun * (-(-K // (32 * nrun)) * 32 if K_FIT else KRUN)


def _exp(m):
    """Exponent e with |x| <= 2^e for the maxima m (0 for an all-zero row)."""
    return np.where(m > 0, np.floor(np.log2(np.maximum(m, 1e-300))) + 1, 0).astype(np.int32)


def _rep(x, k, dim=0):
    """x [m, O] (whole tiles) k times along the rows (or dim), by tile copies; x is consumed. ttnn.repeat_interleave
    rounds fp32 through bf16, and one concat takes at most 50 tensors."""
    if k == 1:
        return x
    y = ttnn.concat([x] * min(k, 16), dim=dim)
    if k > 16:
        y, y16 = ttnn.concat([y] * (k // 16) + [x] * (k % 16), dim=dim), y
        ttnn.deallocate(y16)
    ttnn.deallocate(x)
    return y


def _corner_table(mdl, X, Y):
    """mdl float32 [nvox, 2] -> [nvox, 16]: the 8 trilinear corners of every base voxel on one row, corner
    4 dz + 2 dy + dx in columns 2c and 2c + 1, zero past the last voxel. Built a block at a time: at full image
    size the table is 12 GB, and a corner per pass over all of it is eight times the memory traffic. A voxel moves
    as one complex number: copied as pairs of floats the same build takes four times as long."""
    nvox = len(mdl)
    mdl = np.ascontiguousarray(mdl, np.float32).view(np.complex64).reshape(nvox)
    tb = np.empty((nvox, 8), np.complex64)
    offs = [dx + dy * X + dz * X * Y for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
    for a in range(0, nvox, TBLK):
        for c, o in enumerate(offs):
            src = mdl[a + o:a + o + TBLK]
            tb[a:a + len(src), c] = src
            tb[a + len(src):a + TBLK, c] = 0
    return tb.view(np.float32).reshape(nvox, 16)


_MODEL_PAGES_BUF = None


def _model_pages(mdl, X, Y, pages=None):
    """mdl float32 [nvox, 2] -> [M, 1024] for proj_lerp.corner_table: VP voxels a page, then zeros as far as the last
    voxel's corners reach and one page more (a core reads two pages per corner pair). pages: the same layout already
    built by the sender (relion TT_RELION_MODEL_PAD), used as is when its length matches."""
    global _MODEL_PAGES_BUF
    nvox = len(mdl)
    nrows = (nvox + X * Y + X) // VP + 2
    need = nrows * 2 * VP
    if pages is not None and pages.size == need:
        return pages.reshape(nrows, 2 * VP)
    if _MODEL_PAGES_BUF is None or _MODEL_PAGES_BUF.size < need:
        _MODEL_PAGES_BUF = np.empty(need, np.float32)
    flat = _MODEL_PAGES_BUF[:need]
    flat[:2 * nvox] = np.asarray(mdl, np.float32).reshape(-1)
    flat[2 * nvox:] = 0.0
    return flat.reshape(nrows, 2 * VP)


def _free(*ts):
    for t in ts:
        ttnn.deallocate(t)


_r, _c = np.divmod(np.arange(1024).reshape(32, 32), 32)
_FACE = ((_r // 16) * 2 + _c // 16) * 256 + (_r % 16) * 16 + _c % 16     # tile element (r, c) -> its place in the 4 KB


def _wide(a):
    """[n, NC, k, 1024] pages -> [n, NC, 32, 32 k]: page (n, chunk, j) as the tile at columns 32 j. A tile sits on
    the chip as four 16 x 16 faces, so element (r, c) takes the page's entry _FACE[r, c]."""
    n, NC, k, _ = a.shape
    return a[..., _FACE].transpose(0, 1, 3, 2, 4).reshape(n, NC, 32, 32 * k)


@contextlib.contextmanager
def _turn():
    """One of TURNS places on this host, waited for. The table of a full-size model is 12 GB and passes through host
    memory twice on its way to the chip; every chip of the host wants it in the same second of the last iteration."""
    d = os.path.join(tempfile.gettempdir(), "tt-relion-turn")
    os.makedirs(d, exist_ok=True)
    fd = None
    while fd is None:
        for i in range(TURNS):
            f = os.open(os.path.join(d, str(i)), os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fd = f
                break
            except BlockingIOError:
                os.close(f)
        else:
            time.sleep(0.01)
    try:
        yield
    finally:
        os.close(fd)


class Resident:
    def __init__(self, dev, digits=13, norm_digits=None, coarse_digits=None, coarse_norm_digits=None):
        # norm_digits: digits of the sum w |P|^2 product alone. Its element products are all positive, so every one
        # the digit pairs i + j < n cut off lowers the sum; it runs on one row per particle, so more digits there
        # cost a few percent of the cross product.
        _tune_glibc_malloc()
        self.dev, self.n, self.n2 = dev, digits, norm_digits or digits
        self.multi_cq = has_multi_cq(dev)
        self._cq1_hold = []
        self.nc = coarse_digits or digits
        self.nc2 = coarse_norm_digits or (self.n2 if coarse_digits is None else coarse_digits)
        self.tab = None
        self.tab_blk = None
        self.free = None
        self.models = OrderedDict()  # model_key -> {tab, geom, pf, nbytes, refs, bal, ref_key}
        self.multi2d_cache = None    # (rkey, refs, bal) for batched multi-class 2D coarse passes
        self._turn_cache = OrderedDict()  # (pkey, rows, dr, tx, ty) -> (cos, sin) on chip
        self.pixsets = {}       # key -> (pixel coordinates on the chip, P, NC)
        self.phase = {}         # key -> the same coordinates in the chip's K order, for _shift
        self.pages = {}         # key -> the coordinates once per image page, for _direct_pages
        self.lanes = {}         # key -> wavg_shells' pixel layout (host side)
        self._dst_plain = {}    # (P, NC) -> int32 flat index in [NC, 32, 96]
        self._lane_xy = {}      # key -> (lx_far, ly_far, lx, ly, pix_i32, dst_flat)
        self._bal_xy = {}       # key -> (bx_far, by_far, bx, by, pix_i32, dst_flat, NC)
        self.model_key = self.ref_key = self.pkey = None
        self._cand_cap_hint = {}
        self._rmin_ovf = 0
        self._dense_ovf = {}
        self._rmap_cache = {}
        self.refs = []          # per orientation chunk: dict(O, B, B2) before the first batch, digits after
        self.bal = None         # the K-diagonal balance of the held reference set, image side, per product
        # where a batch's wall goes: operand build on the host, then the chip (dev_s, split into its phases with
        # the device synchronised at each mark), and how full the row tile was (rows used of rows computed)
        self.c = dict(host_s=0.0, dev_s=0.0, proj_s=0.0, refdig_s=0.0, imgdig_s=0.0, prod_s=0.0, read_s=0.0,
                      px_oz_s=0.0, px_comb_s=0.0, pn_oz_s=0.0, pn_comb_s=0.0, p_asm_s=0.0,
                      rd_min_s=0.0, rd_thr_s=0.0, rd_scan_s=0.0, rd_cnt_s=0.0, rd_out_s=0.0, rd_dense_s=0.0, rd_post_s=0.0,
                      batches=0, rows=0, rows_padded=0, slept_s=0.0, model_s=0.0, ahead_s=0.0)  # model_s: the table, once per model
        self.hook = None        # called while the chip runs (OVERLAP): makes the next request's host operands
        self.pred = {}          # (phase, shapes) -> its walls after the first run that the sleep predicts from
        self._pending_rpc = None  # cross-RPC 2-CQ pipelined d2_own state (PIPE_RPC)

    def _pre_wait(self, t0, key, per=1):
        """Before a wait on the chip for phase `key` (started at t0): make the next request's host operands (the
        OVERLAP hook) while the chip runs, then sleep SYNC_SLEEP of the phase's predicted time. Returns the seconds
        slept. With SYNC_SLEEP 0 there is no prediction, so the hook runs at every keyed wait: the server would
        otherwise spin there and build the next request's operands after the chip is done."""
        if key is None:
            return 0.0
        hook = getattr(self, "hook", None)     # (a test may make a Resident without __init__)
        if SYNC_SLEEP <= 0:
            if hook is not None:
                h0 = time.time()
                hook()
                self.c["ahead_s"] = self.c.get("ahead_s", 0.0) + time.time() - h0
            return 0.0
        due = t0 + SYNC_SLEEP * _pred_val(self.pred.get(key)) * per
        d = due - time.time()
        if d > 0.003 and hook is not None:
            h0 = time.time()
            hook()
            self.c["ahead_s"] = self.c.get("ahead_s", 0.0) + time.time() - h0
            d = due - time.time()
        if d <= 0.0003:
            return 0.0
        d = min(d, 4.0)
        time.sleep(d)
        self.c["slept_s"] += d
        return d

    def _mark_host(self, name, t0):
        """Book host/enqueue seconds since t0 to phase `name` without forcing a device barrier."""
        t1 = time.time()
        self.c[name] += t1 - t0
        return t1

    def _mark(self, name, t0, key=None, per=1):
        """Wait for the chip and book the seconds since t0 to phase `name`. key: the shapes that set this phase's
        device time, for TT_RELION_SYNC_SLEEP. per: a size the phase's time grows with and the key leaves out (the
        orientations of a batch, a new number every time); the prediction is then the shortest time per unit."""
        if key is not None:
            key = (name,) + tuple(key)
        slept = self._pre_wait(t0, key, per)
        t_sync = time.time()
        ttnn.synchronize_device(self.dev)
        t1 = time.time()
        self.c["sync_spin_s"] = self.c.get("sync_spin_s", 0.0) + (t1 - t_sync)
        dt = t1 - t0
        self.c[name] += dt
        if SYNC_SLEEP > 0 and key is not None:
            # A shape's first run holds its program build, so it predicts nothing: seeded with the build's seconds,
            # the sleeps after it would overshoot and come down by only 1 - SYNC_SLEEP a batch.
            p = self.pred.setdefault(key, None)
            if p is None:
                self.pred[key] = []
            elif slept > 0.0 and (t1 - t_sync) < 0.0005:
                # Overshot the chip: nudge prediction down gently without ratcheting into heavy busy-spin.
                if p:
                    p.append(min(p) * 0.98)
                    p[:] = p[-SYNC_RECENT:] if SYNC_RECENT else [min(p)]
            elif dt < 4.0 and (not p or (dt / per) < 4.0 * max(p)):
                p.append(dt / per)
                p[:] = p[-SYNC_RECENT:] if SYNC_RECENT else [min(p)]
        return t1

    def _sleep_sync(self, t0, key, per=1):
        """SYNC_SLEEP + OVERLAP hook + synchronize_device without modifying phase totals (for sub-steps inside a phase)."""
        slept = self._pre_wait(t0, key, per)
        t_sync = time.time()
        ttnn.synchronize_device(self.dev)
        t1 = time.time()
        self.c["sync_spin_s"] = self.c.get("sync_spin_s", 0.0) + (t1 - t_sync)
        dt = t1 - t0
        if SYNC_SLEEP > 0 and key is not None:
            p = self.pred.setdefault(key, None)
            if p is None:
                self.pred[key] = []
            elif slept > 0.0 and (t1 - t_sync) < 0.0005:
                # Overshot the chip: nudge prediction down gently without ratcheting into heavy busy-spin.
                if p:
                    p.append(min(p) * 0.98)
                    p[:] = p[-SYNC_RECENT:] if SYNC_RECENT else [min(p)]
            elif dt < 4.0 and (not p or (dt / per) < 4.0 * max(p)):
                p.append(dt / per)
                p[:] = p[-SYNC_RECENT:] if SYNC_RECENT else [min(p)]
        return t1

    def _sub(self, name, t0):
        return self._mark(name, t0) if SUB else t0

    # ---- uploads -------------------------------------------------------------------------------------------
    def _get_row_map(self, rows, dr):
        key = (int(rows), dr.tobytes())
        t = self._rmap_cache.get(key)
        if t is None:
            if len(self._rmap_cache) >= 16:
                for old_t in self._rmap_cache.values():
                    ttnn.deallocate(old_t)
                self._rmap_cache.clear()
            rmap = np.full(int(rows), -1, np.int32)
            rmap[dr] = np.arange(len(dr), dtype=np.int32)
            t = ttnn.from_torch(
                torch.from_numpy(rmap.reshape(int(rows) // 32, 32)),
                dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev,
            )
            self._rmap_cache[key] = t
        return t

    def _put(self, x, layout=ttnn.TILE_LAYOUT, cq=0):
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        if cq == 1 and getattr(self, "multi_cq", False):
            return ttnn.from_torch(t, dtype=ttnn.float32, layout=layout, device=self.dev, queue_id=1)
        return ttnn.from_torch(t, dtype=ttnn.float32, layout=layout, device=self.dev)

    def _put_tile_fast(self, x, cq=0):
        """Upload a 32x32-aligned fp32 matrix as ROW_MAJOR and tilize on-chip for large inputs (>=256 KB)."""
        if (self.dev is not None and x.ndim == 2 and x.size >= 65536
                and x.shape[0] % 32 == 0 and x.shape[1] % 32 == 0 and cq == 0):
            t_rm = self._put(x, ttnn.ROW_MAJOR_LAYOUT, cq=0)
            t = ttnn.to_layout(t_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(t_rm)
            return t
        return self._put(x) if cq == 0 else self._put(x, ttnn.TILE_LAYOUT, cq=cq)

    def _ti(self, e, m, cq=0):
        e = np.pad(np.asarray(e, np.int32), (0, m - len(e))).reshape(-1, 32)
        t = torch.from_numpy(e)
        if cq == 1 and getattr(self, "multi_cq", False):
            return ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, queue_id=1)
        return ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)

    def _cq1_to_cq0(self):
        if getattr(self, "multi_cq", False):
            ev = ttnn.record_event(self.dev, 1)
            ttnn.wait_for_event(0, ev)

    def _cq0_to_cq1(self):
        if getattr(self, "multi_cq", False):
            ev = ttnn.record_event(self.dev, 0)
            ttnn.wait_for_event(1, ev)

    def _d2h_enqueue(self, t):
        if getattr(self, "multi_cq", False):
            ev0 = ttnn.record_event(self.dev, 0)
            ttnn.wait_for_event(1, ev0)
            h = t.cpu(blocking=False, cq_id=1)
            ev1 = ttnn.record_event(self.dev, 1)
            return (h, ev1, t)
        return (ttnn.to_torch(t).numpy(), None, t)

    def _d2h_finish(self, item):
        h, ev1, dev_t = item
        if ev1 is not None:
            ttnn.event_synchronize(ev1)
            arr = ttnn.to_torch(h).numpy()
        else:
            arr = h
        ttnn.deallocate(dev_t)
        return arr

    def _d2h_finish_sleep(self, item, t0=None, key=None, per=1):
        """Finish an async CQ-1 D2H transfer with SYNC_SLEEP so event_synchronize does not busy-spin."""
        h, ev1, dev_t = item
        if ev1 is not None:
            slept = self._pre_wait(t0, key if t0 is not None else None, per)
            t_sync = time.time()
            ttnn.event_synchronize(ev1)
            t1 = time.time()
            self.c["sync_spin_s"] = self.c.get("sync_spin_s", 0.0) + (t1 - t_sync)
            if SYNC_SLEEP > 0 and key is not None and t0 is not None:
                dt = t1 - t0
                p = self.pred.setdefault(key, None)
                if p is None:
                    self.pred[key] = []
                elif slept > 0.0 and (t1 - t_sync) < 0.0005:
                    if p:
                        p.append(min(p) * 0.98)
                        p[:] = p[-SYNC_RECENT:] if SYNC_RECENT else [min(p)]
                elif dt < 4.0 and (not p or (dt / per) < 4.0 * max(p)):
                    p.append(dt / per)
                    p[:] = p[-SYNC_RECENT:] if SYNC_RECENT else [min(p)]
            arr = ttnn.to_torch(h).numpy()
        else:
            arr = h
        ttnn.deallocate(dev_t)
        return arr

    def flush_pending(self):
        """Drain any cross-RPC pipelined d2_own pass (PIPE_RPC): finish CQ-1 D2H, unpack into SHM, reply."""
        p = getattr(self, "_pending_rpc", None)
        if p is None:
            return None
        self._pending_rpc = None
        (d2h_p, ids_p, n_oi_p, s0_p, NG_p, T_p, uff_p, ufast_p,
         t_rot_p, t_img_p, t_proj_p, pkey_p, per_core_p,
         tG_cache_p, unpack_fn, t1_p, n_pn_p, on_done_cb) = p
        c = self.c
        try:
            arr_p = self._d2h_finish_sleep(d2h_p, t_proj_p, ("proj_s",) + pkey_p, per_core_p)
            t_after_p = time.time()
            c["proj_s"] += t_after_p - t_proj_p
            for t in (t_rot_p, *t_img_p):
                ttnn.deallocate(t)
            if tG_cache_p:
                _free(*tG_cache_p.values())
                tG_cache_p.clear()
            unpack_fn(arr_p, ids_p, n_oi_p, s0_p, NG_p, T_p, uff_p, ufast_p)
            t_read_end = time.time()
            c["read_s"] += t_read_end - t_after_p
            c["dev_s"] += t_read_end - t1_p
            c["batches"] += 1
            c["rows"] += n_pn_p
        except BaseException:
            for t in (t_rot_p, *t_img_p):
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
            if tG_cache_p:
                _free(*tG_cache_p.values())
                tG_cache_p.clear()
            raise
        if on_done_cb is not None:
            on_done_cb()
        return t_after_p

    def _free_model_refs(self, entry):
        for r in entry["refs"]:
            for v in r.values():
                if isinstance(v, ttnn.Tensor):
                    ttnn.deallocate(v)
        entry["refs"], entry["bal"], entry["ref_key"] = [], None, None

    def _sync_active_model(self):
        if self.model_key is not None and self.model_key in self.models:
            e = self.models[self.model_key]
            e["refs"], e["bal"], e["ref_key"] = self.refs, self.bal, self.ref_key
            e["geom"] = self.geom

    def _dram_free(self):
        if self.dev is None:
            return 1 << 34
        v = ttnn.get_memory_view(self.dev, ttnn.BufferType.DRAM)
        return v.num_banks * v.total_bytes_free_per_bank

    def activate_model(self, key, maxR2=None):
        """Switch active model to an already-resident entry in self.models (O(1), no upload)."""
        if key not in self.models:
            return False
        if key != self.model_key:
            self._sync_active_model()
            e = self.models[key]
            self.models.move_to_end(key)
            self.tab = e["tab"]
            self.tab_blk = e.get("tab_blk")
            self.geom = e["geom"]
            self.pf = e["pf"]
            self.model_key = key
            self.refs, self.bal, self.ref_key = e["refs"], e["bal"], e["ref_key"]
            self._rmin_ovf = 0
        if maxR2 is not None:
            self.set_radius(maxR2)
        return True

    def _drop_multi2d(self):
        if self.multi2d_cache is not None:
            _, refs, _ = self.multi2d_cache
            for r in refs:
                for v in r.values():
                    if isinstance(v, ttnn.Tensor):
                        ttnn.deallocate(v)
            self.multi2d_cache = None

    def has_multi2d(self, ref_key):
        if self.multi2d_cache is None or ref_key is None:
            return False
        return self.multi2d_cache[0] == (ref_key, self.n, self.n2, MULTI2D_HIFI4)

    def _evict_models(self, need_bytes, keep=None):
        """Evict LRU cached refs / models until DRAM has room for need_bytes + DRAM_HEADROOM."""
        self._sync_active_model()
        for k, e in list(self.models.items()):
            if self._dram_free() >= need_bytes + DRAM_HEADROOM and len(self.models) < MAX_MODELS:
                return
            if k == keep:
                continue
            if e["refs"]:
                self._free_model_refs(e)
                if k == self.model_key:
                    self.refs, self.bal, self.ref_key = [], None, None
        if self._dram_free() < need_bytes + DRAM_HEADROOM and self._turn_cache:
            while self._turn_cache:
                _, (oc, os_) = self._turn_cache.popitem(last=False)
                _free(oc, os_)
        if self._dram_free() < need_bytes + DRAM_HEADROOM and self.multi2d_cache is not None:
            self._drop_multi2d()
        for k in list(self.models.keys()):
            if len(self.models) < MAX_MODELS and self._dram_free() >= need_bytes + DRAM_HEADROOM:
                break
            if k == keep:
                continue
            e = self.models.pop(k)
            self._free_model_refs(e)
            if e["tab"] is not None:
                ttnn.deallocate(e["tab"])
            if e.get("tab_blk") is not None:
                ttnn.deallocate(e["tab_blk"][0])
            if e.get("pages") is not None:
                ttnn.deallocate(e["pages"])
            if k == self.model_key:
                self.tab = None
                self.tab_blk = None
                self.model_key = None
                self.refs, self.bal, self.ref_key = [], None, None

    def evict_all(self, keep_active=False):
        """Evict cached models/refs/aux caches to reclaim DRAM (e.g. when splat hits DRAM OOM)."""
        self.flush_pending()
        self._evict_models(1 << 60, keep=self.model_key if keep_active else None)
        if not keep_active:
            for pix, _, _ in self.pixsets.values():
                ttnn.deallocate(pix)
            for v in self.phase.values():
                _free(*(v or ())[:2])
            for v in self.pages.values():
                _free(*v)
            self.pixsets, self.phase, self.pages = {}, {}, {}
        ttnn.synchronize_device(self.dev)
        self.free = self._dram_free()

    def _ensure_tab(self):
        """Materialize the fp32 corner table from resident model pages on first non-blk16 use."""
        if self.tab is not None or self.model_key is None:
            return self.tab
        e = self.models.get(self.model_key)
        if e is None or e.get("pages") is None:
            return self.tab
        pages = e["pages"]
        nvox = e["nvox"]
        geom = e["geom"]
        t0 = time.time()
        need = nvox * 16 * 4
        self._evict_models(need, keep=self.model_key)
        try:
            tab = ttnn.allocate_tensor_on_device(ttnn.Shape([nvox, 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                                                 self.dev, ttnn.DRAM_MEMORY_CONFIG)
        except RuntimeError as exc:
            if "Out of Memory" not in str(exc):
                raise
            self._evict_models(1 << 60, keep=self.model_key)
            ttnn.synchronize_device(self.dev)
            tab = ttnn.allocate_tensor_on_device(ttnn.Shape([nvox, 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                                                 self.dev, ttnn.DRAM_MEMORY_CONFIG)
        t_ct = time.time()
        corner_table(pages, tab, geom["X"], geom["Y"])
        self._sleep_sync(t_ct, ("corner_table", nvox))
        ttnn.deallocate(pages)
        e["tab"] = tab
        e["pages"] = None
        e["nbytes"] += need
        self.tab = tab
        self.free = self._dram_free()
        self.c["model_s"] += time.time() - t0
        return tab

    def set_model(self, key, mdl, X, Y, Z, initY, initZ, maxR2, pf, pages=None):
        """mdl float32 [nvox, 2], RELION's padded half volume (3D: Z > 0) or 2D reference (Z == 0).
        Held in an LRU multi-model cache so Class2D (K=10..200) and Class3D (K=2..8+) do not thrash."""
        self.flush_pending()
        if key in self.models:
            self.activate_model(key, maxR2)
            return
        assert maxR2 < FAR * FAR
        t0 = time.time()
        self._sync_active_model()
        is_2d = (Z == 0)
        use_blk = bool(PROJ_BLK16 and not is_2d and X >= 100)
        lazy_tab = bool(CHIP_TABLE and use_blk)
        need_bytes = (len(mdl) * 16) if lazy_tab else (len(mdl) * 16 * 4 * (2 if use_blk else 1) + (len(mdl) * 8 if CHIP_TABLE else 0))
        self._evict_models(need_bytes)
        if len(self.pixsets) >= 8:
            for pix, _, _ in self.pixsets.values():
                ttnn.deallocate(pix)
            for v in self.phase.values():
                _free(*(v or ())[:2])
            for v in self.pages.values():
                _free(*v)
            self.pixsets, self.phase, self.pages = {}, {}, {}
        def _alloc_tab():
            with _turn() if len(mdl) * (8 if CHIP_TABLE else 64) > 1 << 30 else contextlib.nullcontext():
                if lazy_tab:
                    t = None
                    t_p0 = time.time()
                    pg = _model_pages(mdl, X, Y, pages)
                    t_p1 = time.time()
                    p = self._put(pg, ttnn.ROW_MAJOR_LAYOUT)
                    del pg
                    if _MODEL_LOG:
                        ttnn.synchronize_device(self.dev)
                        self._msplit = (t_p0 - t0, t_p1 - t_p0, time.time() - t_p1)
                elif CHIP_TABLE:    # the turn covers what passes through the host; the chips then build side by side
                    t = ttnn.allocate_tensor_on_device(ttnn.Shape([len(mdl), 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                                                       self.dev, ttnn.DRAM_MEMORY_CONFIG)
                    p = self._put(_model_pages(mdl, X, Y, pages), ttnn.ROW_MAJOR_LAYOUT)
                else:
                    t = self._put(_corner_table(mdl, X, Y), ttnn.ROW_MAJOR_LAYOUT)
                    p = None
                ttnn.synchronize_device(self.dev)
                return t, p

        try:
            tab, pages = _alloc_tab()
        except RuntimeError as exc:
            if "Out of Memory" not in str(exc):
                raise
            # DRAM fragmentation can leave total free bytes >= need_bytes while the largest
            # contiguous bank block is smaller than tab. Evict all cached models/caches and retry.
            self._evict_models(1 << 60)
            for pix, _, _ in self.pixsets.values():
                ttnn.deallocate(pix)
            for v in self.phase.values():
                _free(*(v or ())[:2])
            for v in self.pages.values():
                _free(*v)
            self.pixsets, self.phase, self.pages = {}, {}, {}
            ttnn.synchronize_device(self.dev)
            tab, pages = _alloc_tab()
        tab_blk = None
        if lazy_tab:
            t_ct = time.time()
            try:
                tb, bx, by, _bz = corner_table_blk16(pages, X, Y, Z)
                tab_blk = (tb, bx, by)
                self._sleep_sync(t_ct, ("corner_table_blk16", len(mdl)))
                if _MODEL_LOG:
                    w, cp, up = getattr(self, "_msplit", (0.0, 0.0, 0.0))
                    print("TTMSPLIT %d wait=%.3f pages=%.3f put=%.3f build=%.3f" % (os.getpid(), w, cp, up, time.time() - t_ct),
                          file=sys.stderr, flush=True)
            except RuntimeError as exc:
                if "Out of Memory" not in str(exc):
                    raise
                tab_blk = None
                tab = ttnn.allocate_tensor_on_device(ttnn.Shape([len(mdl), 16]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                                                     self.dev, ttnn.DRAM_MEMORY_CONFIG)
                corner_table(pages, tab, X, Y)
                self._sleep_sync(t_ct, ("corner_table", len(mdl)))
                ttnn.deallocate(pages)
                pages = None
                need_bytes = len(mdl) * 16 * 4
        elif CHIP_TABLE:
            t_ct = time.time()
            corner_table(pages, tab, X, Y)
            if use_blk:
                try:
                    tb, bx, by, _bz = corner_table_blk16(pages, X, Y, Z)
                    tab_blk = (tb, bx, by)
                except RuntimeError as exc:
                    if "Out of Memory" not in str(exc):
                        raise
                    tab_blk = None
            self._sleep_sync(t_ct, ("corner_table", len(mdl)))
            ttnn.deallocate(pages)
            pages = None
        elif use_blk:
            p_tmp = self._put(_model_pages(mdl, X, Y), ttnn.ROW_MAJOR_LAYOUT)
            try:
                tb, bx, by, _bz = corner_table_blk16(p_tmp, X, Y, Z)
                tab_blk = (tb, bx, by)
            except RuntimeError as exc:
                if "Out of Memory" not in str(exc):
                    raise
                tab_blk = None
            ttnn.synchronize_device(self.dev)
            ttnn.deallocate(p_tmp)
        self.free = self._dram_free()
        # For 2D references (Z == 0), proj_rot clamps zi to [0, ZS - 2]; passing Z=2, initZ=0 with
        # zeroed e6/e7 keeps zi = 0 and fz = 0 identically, yielding exact 2D bilinear interpolation.
        geom = dict(X=X, Y=Y, Z=2 if is_2d else Z, initY=initY, initZ=0 if is_2d else initZ,
                    maxR2=maxR2, is_2d=is_2d)
        self.models[key] = dict(tab=tab, tab_blk=tab_blk, pages=pages, nvox=len(mdl), geom=geom, pf=pf,
                                nbytes=need_bytes, refs=[], bal=None, ref_key=None)
        self.tab, self.tab_blk, self.geom, self.pf, self.model_key = tab, tab_blk, geom, pf, key
        self.refs, self.bal, self.ref_key = [], None, None
        self._rmin_ovf = 0
        self._dense_ovf = {}
        self.c["model_s"] += time.time() - t0

    def set_radius(self, maxR2):
        """The projection's radius cut for the calls that follow. It belongs to the pass (the coarse pass cuts the same
        model at a smaller radius than the fine one), so it is set per call; a held set keeps the cut it was projected
        with, which is why the caller's ref_key carries the radius."""
        assert maxR2 < FAR * FAR
        if maxR2 != self.geom["maxR2"]:
            self.geom = dict(self.geom, maxR2=maxR2)

    def set_pixels(self, key, x, y):
        """x, y float32 [P]: the image's Fourier pixel coordinates, in RELION's pixel order. Coarse and fine calls
        alternate between two image sizes, so every set of the current model stays on the chip."""
        if key not in self.pixsets:
            P = len(x)
            NC = -(-P // 1024)
            pxy = np.full((2, NC * 1024), FAR, np.float32)
            pxy[0, :P], pxy[1, :P] = x, y
            pix = self._put(pxy.reshape(2, NC, 1024).transpose(1, 0, 2).reshape(2 * NC, 1024), ttnn.ROW_MAJOR_LAYOUT)
            self.pixsets[key] = (pix, P, NC)
        self.pix, self.P, self.NC = self.pixsets[key]
        self.pkey = key
        # A set of one chunk fills only the first tiles of its re and im halves (a coarse pass at 285 pixels: 9 of
        # 32), and the products pay for every K column: K holds those tiles alone. TT_RELION_K_PACK=0: all 32.
        self.K = self.NC * 2 * (-(-self.P // 32) * 32 if K_PACK and self.NC == 1 else 1024)
        self.Kp = k_pad(self.K)

    @property
    def W(self):
        """K columns of a chunk's real (and imaginary) half."""
        return self.K // (2 * self.NC)

    def _drop_refs(self):
        for r in self.refs:
            for v in r.values():
                if isinstance(v, ttnn.Tensor):
                    ttnn.deallocate(v)
        if getattr(self, "_bal_ts", None) is not None:
            ttnn.deallocate(self._bal_ts)
            self._bal_ts = None
        self.refs, self.bal, self.ref_key = [], None, None
        if self.model_key is not None and self.model_key in self.models:
            e = self.models[self.model_key]
            e["refs"], e["bal"], e["ref_key"] = [], None, None
        self._rmin_ovf = 0

    # ---- reference side ------------------------------------------------------------------------------------
    def _kchip(self, re, im):
        """[n, P] real and imaginary parts -> [n, K] in the chip's K order: per chunk of pixels, re then im."""
        n = re.shape[0]
        z = np.zeros((2, n, self.NC * self.W), np.float32)
        z[0, :, :self.P], z[1, :, :self.P] = re, im
        return z.reshape(2, n, self.NC, self.W).transpose(1, 2, 0, 3).reshape(n, self.K)

    def _kref(self, pr, n):
        """proj_rot's rows [2 n NC, 1024] (re, im per orientation and chunk) -> tiles [n, K]."""
        if self.W < 1024:
            pr, full = ttnn.slice(pr, [0, 0], [2 * n, self.W]), pr
            ttnn.deallocate(full)
        return ttnn.to_layout(ttnn.reshape(pr, (n, self.K)), ttnn.TILE_LAYOUT)

    def _colmax(self, t):
        return ttnn.to_torch(ttnn.max(ttnn.abs(t), dim=0)).double().numpy().reshape(-1)[:self.K]

    def _rowmax(self, t):
        return ttnn.to_torch(ttnn.max(ttnn.abs(t), dim=-1)).double().numpy().reshape(-1)[:int(t.shape[0])]

    def _rot6(self, e):
        r = e[:, [0, 1, 3, 4, 6, 7]] * self.pf
        if (getattr(self, "geom", None) or {}).get("is_2d"):
            r = r.copy()
            r[:, 4:6] = 0.0
        return r

    def _project(self, eul, pad_och=False, och=None, half_b2=False):
        """Euler matrices [O, 9] -> per chunk the projections B [O, K] and B^2 ([O, K/2] when half_b2), fp32 on chip."""
        och = OCH if och is None else int(och)
        out = []
        for o0 in range(0, len(eul), och):
            e = eul[o0:o0 + och]
            Op = och if (pad_och and len(eul) > och and len(e) >= och // 2) else (-(-len(e) // OBLK) * OBLK)
            rot = np.zeros((Op, 8), np.float32)
            rot[:len(e), :6] = self._rot6(e)
            rot[len(e):] = rot[0]               # pad with a real orientation, so the maxima are the set's own
            t_rot = self._put(rot, ttnn.ROW_MAJOR_LAYOUT)
            pr = proj_rot(self._ensure_tab(), self.pix, t_rot, self.geom)
            ttnn.deallocate(t_rot)
            if half_b2 and self.dev is not None:
                if self.W < 1024:
                    pr_w = ttnn.slice(pr, [0, 0], [2 * Op * self.NC, self.W])
                    ttnn.deallocate(pr)
                else:
                    pr_w = pr
                B = ttnn.to_layout(ttnn.reshape(pr_w, (Op, self.K)), ttnn.TILE_LAYOUT)
                pr_3d = ttnn.reshape(pr_w, (Op * self.NC, 2, self.W))
                re_sl = ttnn.slice(pr_3d, [0, 0, 0], [Op * self.NC, 1, self.W])
                im_sl = ttnn.slice(pr_3d, [0, 1, 0], [Op * self.NC, 2, self.W])
                re_t = ttnn.to_layout(ttnn.reshape(re_sl, (Op, self.K // 2)), ttnn.TILE_LAYOUT)
                im_t = ttnn.to_layout(ttnn.reshape(im_sl, (Op, self.K // 2)), ttnn.TILE_LAYOUT)
                _free(pr_w, pr_3d, re_sl, im_sl)
                re2, im2 = ttnn.multiply(re_t, re_t), ttnn.multiply(im_t, im_t)
                _free(re_t, im_t)
                B2 = ttnn.add(re2, im2)
                _free(re2, im2)
            else:
                B = self._kref(pr, Op)
                B2 = ttnn.multiply(B, B)
            out.append(dict(O=len(e), B=B, B2=B2))
        return out

    def _digits(self, X, e, rows, n=None, tea=None):
        pr, pk = rows - int(X.shape[0]), self.Kp - int(X.shape[1])
        Xp = ttnn.pad(X, [(0, pr), (0, pk)], 0.0) if pr or pk else X
        own_tea = tea is None
        t_e = self._ti(e, rows) if own_tea else tea
        d = oz_cut(Xp, t_e, n or self.n)
        if own_tea and isinstance(t_e, ttnn.Tensor):
            ttnn.deallocate(t_e)
        if Xp is not X:
            ttnn.deallocate(Xp)
        return d

    def _hifi4_cfg(self):
        cfg = getattr(self, "_hifi4_ckc", None)
        if cfg is None:
            cfg = ttnn.init_device_compute_kernel_config(
                self.dev.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=True,
            )
            self._hifi4_ckc = cfg
        return cfg

    def _balance(self, refs, ma, ma2, n=None, n2=None, hifi4=0):
        """Exact power-of-two rebalance along K, A diag(d) and diag(1/d) B: the weights peak at high frequency and
        the reference at low, so without it the digits are spent on the mismatch. Cuts the reference digits and
        returns diag(d) for both products."""
        n, n2 = n or self.n, n2 or self.n2
        def ex(mb, m):
            ok = (m > 0) & (mb > 0)
            return np.where(ok, np.round(0.5 * (np.log2(np.where(ok, mb, 1)) - np.log2(np.where(ok, m, 1)))), 0).astype(int)
        mb, mb2 = (np.max([self._colmax(r[k]) for r in refs], 0) for k in ("B", "B2"))
        e, e2 = ex(mb, ma), ex(mb2, ma2)
        for r in refs:
            Op = -(-r["O"] // OBLK) * OBLK
            for name, ee in (("B", e), ("B2", e2)):
                s = self._put(np.ldexp(1.0, -ee).reshape(1, -1))
                Xb = ttnn.multiply(r[name], s)
                if hifi4 == 1 or (hifi4 == 2 and name == "B"):
                    r[name + "b"] = Xb
                    ttnn.deallocate(s); ttnn.deallocate(r[name])
                else:
                    eb = _exp(self._rowmax(Xb))
                    teb = self._ti(eb, Op)
                    r[name + "d"], r[name + "e"], r[name + "te"] = self._digits(Xb, eb, Op, n2 if name == "B2" else n, tea=teb), eb, teb
                    for t in (s, Xb, r[name]):
                        ttnn.deallocate(t)
                del r[name]
        # the image side of the balance. A pixel no reference of the set reaches (outside the projection's radius)
        # adds nothing to either product, but left in, unbalanced, it sets the row's exponent: zero it
        return [(np.ldexp(1.0, ee) * (m > 0)).astype(np.float32) for ee, m in ((e, mb), (e2, mb2))]

    # ---- one batch -----------------------------------------------------------------------------------------
    def _product(self, Ad, ea, rows, r, name, n=None, tea=None):
        Op = -(-r["O"] // OBLK) * OBLK
        n = n or (self.n2 if name == "B2" else self.n)
        eb = r[name + "e"]
        assert int(ea.min()) + int(eb.min()) - 2 * n > -126 and int(ea.max()) + int(eb.max()) < 127
        ts = time.time()
        own_tea = tea is None
        cached_teb = r.get(name + "te")
        own_teb = cached_teb is None
        if OZ_ALL:
            t_ea = self._ti(ea, rows) if own_tea else tea
            t_eb = self._ti(eb, Op) if own_teb else cached_teb
            res = oz_all(Ad, r[name + "d"], t_ea, t_eb, n)
            if res is not None:
                if own_tea:
                    ttnn.deallocate(t_ea)
                if own_teb:
                    ttnn.deallocate(t_eb)
                self._sub("px_oz_s" if name == "B" else "pn_oz_s", ts)
                return res
        else:
            t_ea, t_eb = None, None
        S = oz_fused(Ad, r[name + "d"], n, rb=min(rows, RBLK) // 32, bt=True)
        ts = self._sub("px_oz_s" if name == "B" else "pn_oz_s", ts)
        if t_ea is None:
            t_ea = self._ti(ea, rows) if own_tea else tea
            t_eb = self._ti(eb, Op) if own_teb else cached_teb
        hi, lo = oz_combine(S, t_ea, t_eb, n)
        ttnn.deallocate(S)
        if own_tea:
            ttnn.deallocate(t_ea)
        if own_teb:
            ttnn.deallocate(t_eb)
        self._sub("px_comb_s" if name == "B" else "pn_comb_s", ts)
        return hi, lo

    def _candidates(self, kept, rmin, plt, window, dr, pn, N, rows, rmin_exact=False, rmin_lazy=False, dense_compacted=False):
        """The samples within window of each particle's best, from the matrices kept on the chip (value = d2 / 2 +
        orientation prior / 2). rmin [R]: each row's minimum as the chip reduced it; when rmin_exact=False
        (ttnn.min, bf16-class), the chip window is wider by 2^-6; when rmin_exact=True (exact IEEE fp32 row_min),
        only a tiny fp64->fp32 rounding guard is needed. When rmin_lazy=True, exact row_min runs only if a chunk
        overflows cand_compact under the wider bf16 threshold."""
        ts = time.time()

        def _make_thr(rm, exact):
            best = np.full(N, np.inf)
            np.minimum.at(best, pn, 2.0 * rm + plt)
            rmin_fin = np.abs(rm[np.abs(rm) < FARP / 2])
            rmin_scale = float(rmin_fin.max()) if len(rmin_fin) else 0.0
            marg = (1e-3 + rmin_scale * 1e-5) if exact else (1.0 + rmin_scale * 2.0 ** -6)
            th = np.full(rows, -np.inf)
            th[dr] = (best[pn] + window - plt) / 2 + marg
            return th

        rr, oo, vv = [], [], []
        total_O = sum(O for _, _, O in kept)
        g = None if self.dev is None else self.dev.compute_with_storage_grid_size()
        max_cores = 0 if g is None else int(g.x) * int(g.y)
        compact_chunks, small_chunks = [], []
        for D, o0, O in kept:
            nc = min(max_cores, (rows // 32) * (-(-O // 32)))
            if nc > 0 and rows * O <= 2 * nc * 4096:
                small_chunks.append((D, o0, O))
            else:
                compact_chunks.append((D, o0, O))
        dkey = (self.model_key, total_O)
        skip_compact = (rmin is None) or (bool(compact_chunks) and self._dense_ovf.get(dkey, 0) >= 1)
        if rmin is not None:
            thr = _make_thr(rmin, rmin_exact)
            thr_f = thr[dr].astype(np.float32)
        else:
            thr = thr_f = None
        t_thr = None
        row_of = np.full(rows, -1, np.int64)
        row_of[dr] = np.arange(len(dr))
        def _dense_filter(D, o0, O):
            d = ttnn.to_torch(D).numpy()[dr, :O]
            i = np.flatnonzero(d < thr_f[:, None])
            if len(i):
                r_, c_ = np.divmod(i, O)
                rr.append(r_); oo.append(c_ + o0); vv.append(d.reshape(-1)[i])
        idx_chunks, vv_chunks, O_chunks, o0_chunks = [], [], [], []
        overflowed = list(compact_chunks) if skip_compact else []
        if compact_chunks and not skip_compact:
            t_thr = ttnn.from_torch(torch.from_numpy(thr.astype(np.float32).reshape(rows // 32, 32)),
                                    dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            ts = self._sub("rd_thr_s", ts)
            if cand_compact is _OZ_CAND_COMPACT and len(compact_chunks) >= 1:
                wait_cb = (lambda t_s: self._sleep_sync(t_s, ("cand_scan", rows, bool(rmin_exact)),
                           len(compact_chunks))) if (COARSE_PIPE and not SUB and self.dev is not None) else None
                results = cand_compact_many(compact_chunks, t_thr, rows, sub=self._sub, wait=wait_cb)
                ts = time.time()
                for D, o0, O, res in results:
                    if res is None:
                        overflowed.append((D, o0, O))
                    else:
                        idx_chunks.append(res[0]); vv_chunks.append(res[1]); O_chunks.append(O); o0_chunks.append(o0)
            else:
                for D, o0, O in compact_chunks:
                    res = cand_compact(D, t_thr, rows, O, sub=self._sub)
                    ts = time.time()
                    if res is None:
                        overflowed.append((D, o0, O))
                    else:
                        idx_chunks.append(res[0]); vv_chunks.append(res[1]); O_chunks.append(O); o0_chunks.append(o0)

        if overflowed and not skip_compact and rmin_lazy and not rmin_exact and self.dev is not None:
            self._rmin_ovf += 1
            ts = time.time()
            items = [row_min_enqueue(D, O) for D, _o0, O in kept]
            rmin_ex = row_min_finish(items, dr)
            ts = self._sub("rd_min_s", ts)
            thr = _make_thr(rmin_ex, True)
            thr_f = thr[dr].astype(np.float32)
            t_thr_ex = ttnn.from_torch(torch.from_numpy(thr.astype(np.float32).reshape(rows // 32, 32)),
                                       dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            ts = self._sub("rd_thr_s", ts)
            still = []
            if cand_compact is _OZ_CAND_COMPACT and len(overflowed) >= 1:
                results = cand_compact_many(overflowed, t_thr_ex, rows, sub=self._sub)
                ts = time.time()
                for D, o0, O, res in results:
                    if res is None:
                        still.append((D, o0, O))
                    else:
                        idx_chunks.append(res[0]); vv_chunks.append(res[1]); O_chunks.append(O); o0_chunks.append(o0)
            else:
                for D, o0, O in overflowed:
                    res = cand_compact(D, t_thr_ex, rows, O, sub=self._sub)
                    ts = time.time()
                    if res is None:
                        still.append((D, o0, O))
                    else:
                        idx_chunks.append(res[0]); vv_chunks.append(res[1]); O_chunks.append(O); o0_chunks.append(o0)
            ttnn.deallocate(t_thr_ex)
            overflowed = still

        if overflowed and not skip_compact:
            self._dense_ovf[dkey] = self._dense_ovf.get(dkey, 0) + 1
        if idx_chunks and not overflowed and not small_chunks:
            for D, _o0, _O in kept:
                ttnn.deallocate(D)
            if t_thr is not None:
                ttnn.deallocate(t_thr)
            fast_idx = window_cut_idx_fast(idx_chunks, vv_chunks, O_chunks, o0_chunks, row_of, rows, plt, pn, N, window)
            if fast_idx is not None:
                r_out, o_out, dl_out, best_out = fast_idx
                self.c["cand"] = self.c.get("cand", 0) + len(r_out)
                if self.dev is not None and not skip_compact and compact_chunks and len(r_out) * 12 >= len(dr) * total_O:
                    self._dense_ovf[dkey] = self._dense_ovf.get(dkey, 0) + 1
                self._sub("rd_post_s", ts)
                return r_out, o_out, dl_out, best_out
            for idx_c, vv_c, O_c, o0_c in zip(idx_chunks, vv_chunks, O_chunks, o0_chunks):
                r_, c_ = np.divmod(idx_c, O_c)
                rr.append(row_of[r_]); oo.append(c_ + o0_c); vv.append(vv_c)
            out = self._window_cut(None, rr, oo, vv, plt, window, pn, N, total_O)
            if self.dev is not None and not skip_compact and compact_chunks and len(out[0]) * 12 >= len(dr) * total_O:
                self._dense_ovf[dkey] = self._dense_ovf.get(dkey, 0) + 1
            self._sub("rd_post_s", ts)
            return out
        for idx_c, vv_c, O_c, o0_c in zip(idx_chunks, vv_chunks, O_chunks, o0_chunks):
            r_, c_ = np.divmod(idx_c, O_c)
            rr.append(row_of[r_]); oo.append(c_ + o0_c); vv.append(vv_c)
        if not rr and (overflowed or small_chunks):
            dense_raw = []
            for D, o0, O in overflowed:
                dense_raw.append((ttnn.to_torch(D).numpy(), o0, O))
                self.c["cand_dense"] = self.c.get("cand_dense", 0) + 1
                ts = self._sub("rd_dense_s", ts)
            for D, o0, O in small_chunks:
                dense_raw.append((ttnn.to_torch(D).numpy(), o0, O))
                ts = self._sub("rd_dense_s", ts)
            for D, _o0, _O in kept:
                ttnn.deallocate(D)
            if t_thr is not None:
                ttnn.deallocate(t_thr)
            dr_eff = np.arange(len(dr), dtype=np.int64) if dense_compacted else dr
            fast_dense = dense_window_cut_fast(dense_raw, dr_eff, plt, pn, N, window)
            if fast_dense is not None:
                r_out, o_out, dl_out, best_out = fast_dense
                self.c["cand"] = self.c.get("cand", 0) + len(r_out)
                self._sub("rd_post_s", ts)
                return r_out, o_out, dl_out, best_out
            for d_raw, o0, O in dense_raw:
                d = d_raw[dr, :O]
                i = np.flatnonzero(d < thr_f[:, None])
                if len(i):
                    r_, c_ = np.divmod(i, O)
                    rr.append(r_); oo.append(c_ + o0); vv.append(d.reshape(-1)[i])
        else:
            for D, o0, O in overflowed:
                _dense_filter(D, o0, O)
                self.c["cand_dense"] = self.c.get("cand_dense", 0) + 1
                ts = self._sub("rd_dense_s", ts)
            for D, o0, O in small_chunks:
                _dense_filter(D, o0, O)
                ts = self._sub("rd_dense_s", ts)
            for D, _o0, _O in kept:
                ttnn.deallocate(D)
            if t_thr is not None:
                ttnn.deallocate(t_thr)
        out = self._window_cut(None, rr, oo, vv, plt, window, pn, N, total_O)
        if self.dev is not None and not skip_compact and compact_chunks and len(out[0]) * 12 >= len(dr) * total_O:
            self._dense_ovf[dkey] = self._dense_ovf.get(dkey, 0) + 1
        self._sub("rd_post_s", ts)
        return out

    def _window_cut(self, d_full, rr, oo, vv, plt, window, pn, N, total_O):
        """The exact window over what came back: the dense matrix if a chunk overflowed, else the compacted lists."""
        if d_full is not None:
            best = np.full(N, np.inf)
            np.minimum.at(best, pn, 2.0 * d_full.min(axis=1).astype(np.float64) + plt)
            assert np.isfinite(best).all(), "a particle's window missed its own best sample"
            bp = best[pn]
            cut_f = ((bp + window - plt) * 0.5).astype(np.float32)
            m = d_full < (cut_f + np.maximum(np.abs(cut_f) * np.float32(1e-5), np.float32(1e-3)))[:, None]
            i, n = np.flatnonzero(m), np.count_nonzero(m, axis=1)      # flat and per row: no 2-D gather, no row list
            dl = d_full.reshape(-1)[i].astype(np.float64)
            dl *= 2.0
            dl += np.repeat(plt, n)
            dl -= np.repeat(bp, n)
            k = np.flatnonzero(dl < window)
            r_ = i[k] // total_O
            self.c["cand"] = self.c.get("cand", 0) + len(k)
            return r_.astype(np.int32), (i[k] - r_ * total_O).astype(np.int32), dl[k].astype(np.float32), best
        fast = window_cut_fast(rr, oo, vv, plt, pn, N, window)
        if fast is not None:
            r_out, o_out, dl_out, best = fast
            self.c["cand"] = self.c.get("cand", 0) + len(r_out)
            return r_out, o_out, dl_out, best
        rr = np.concatenate(rr)
        oo = np.concatenate(oo)
        vv = 2.0 * np.concatenate(vv).astype(np.float64) + plt[rr]
        assert (rr >= 0).all()
        best = np.full(N, np.inf)
        np.minimum.at(best, pn[rr], vv)
        assert np.isfinite(best).all(), "a particle's window missed its own best sample"
        dl = vv - best[pn[rr]]
        k = np.flatnonzero(dl < window)
        if len(pn) <= 65536 and total_O <= 65536:   # (row, orientation) order by two radix passes: numpy's stable sort
            k = k[np.argsort(oo[k].astype(np.uint16), kind="stable")]                   # of 16-bit keys is one
            k = k[np.argsort(rr[k].astype(np.uint16), kind="stable")]
        else:
            k = k[np.argsort(rr[k].astype(np.int64) * total_O + oo[k], kind="quicksort")]
        self.c["cand"] = self.c.get("cand", 0) + len(k)
        return rr[k].astype(np.int32), oo[k].astype(np.int32), dl[k].astype(np.float32), best

    @staticmethod
    def _layout(pn, N, hifi4=0, tight_rows=False):
        """Where the rows go on the chip: (device row of each row, particle of each norm row, norm rows, rows).

        sum w |P_o|^2 depends on the particle alone, so its product runs on a few norm rows and whole-tile copies
        spread the result over the translations: device row = slot * nb + norm row, with nb norm rows (a row block
        oz_fused has). Particles bring lists of different lengths, and one slot per translation of the longest would
        pad the short ones. A particle takes a norm row per S of its translations instead, with the S that needs
        the fewest rows, then the fewest norm rows, then the fewest copies of a particle: never more rows than the
        translations fill, and a fine batch of 21 particles and 800 rows has 64 norm rows, not 1024.

        When hifi4 == 1 (and HIFI4_LAYOUT), oz_fused is not called so rows need only be S * nb (multiple of 32), not
        a multiple of RBLK=512; minimizing (rows + nb, nb) keeps N=22..32 x T=21 on chip _shift (nb=32, rows=672)
        instead of collapsing to S=1, nb=512 (host _operands + 16x norm matmul).

        When tight_rows=True (used by d2_multi2d), rows <= RBLK round up to {256, 384, 512} (divisible by nb and 64)
        to cut padding on 2D batches while keeping at most two extra kernel shapes in the program cache."""
        R = len(pn)
        assert (np.diff(pn) >= 0).all()
        blk = lambda v: -(-v // RBLK) * RBLK  # noqa: E731
        slot = np.arange(R) - np.searchsorted(pn, pn)       # a row's place among the rows of its particle
        nt, best = np.bincount(pn, minlength=N), None
        unrounded = (hifi4 == 1) and HIFI4_LAYOUT
        tight = tight_rows and (os.environ.get("TT_RELION_TIGHT_ROWS", "1") not in ("", "0"))
        for S in range(int(nt.max()), 0, -1):
            m = int((-(-nt // S)).sum())
            nb = blk(m) if m > RBLK else 32 << int(np.ceil(np.log2(max(m, 32) / 32)))    # a row block oz_fused has
            if unrounded:
                r_tot = S * nb
            elif tight and S * nb <= RBLK:
                r_tot = next((b for b in (256, 384, 512) if b >= S * nb and b % nb == 0), blk(S * nb))
            else:
                r_tot = blk(S * nb)
            key = (r_tot + nb, nb) if (unrounded or tight) else (r_tot, nb)
            if best is None or key < best[0]:
                best = key, r_tot, nb, S
        _, rows, nb, S = best
        per = -(-nt // S)                       # norm rows of each particle
        return (slot % S) * nb + (np.cumsum(per) - per)[pn] + slot // S, np.repeat(np.arange(N), per), nb, rows

    def _operands(self, xr, xi, w, tx, ty, pn, x, y, dr=None, sel=None, n=None):
        """Particle side, fp32 in the chip's K order. Row r is particle pn[r] at translation (tx[r], ty[r]) and sits
        on device row dr[r] of n: A [n, K] = w S_t X. A2 = w on both parts and nx = sum w |X|^2 (float64), one row
        per particle in sel. The products are float64 and rounded once; the phase is separable in x and y, so the
        sines are taken per distinct coordinate, and a 1024-pixel chunk at a time keeps the temporaries in cache."""
        dr, sel = np.arange(len(pn)) if dr is None else dr, pn if sel is None else sel
        n = int(dr.max()) + 1 if n is None else n
        w = w.astype(np.float64)
        xw = (xr + 1j * xi) * w                                                              # [N, P] complex128
        (xu, xj), (yu, yj) = np.unique(x, return_inverse=True), np.unique(y, return_inverse=True)
        A = np.zeros((n, self.NC, 2, self.W), np.float32)

        def rows(a, b):                         # rows a .. b: their own rows of A, so the parts run side by side
            ex = np.exp(1j * tx[a:b, None].astype(np.float64) * xu)                          # [rows, distinct x]
            ey = np.exp(1j * ty[a:b, None].astype(np.float64) * yu)
            for c in range(self.NC):
                p = slice(c * 1024, min(c * 1024 + 1024, self.P))
                z = ex[:, xj[p]] * ey[:, yj[p]] * xw[pn[a:b], p]
                A[dr[a:b], c, 0, :p.stop - p.start], A[dr[a:b], c, 1, :p.stop - p.start] = z.real, z.imag
        # The server is one thread and the chip waits while it builds this. Runs of 32 rows keep a run's complex
        # temporaries (0.5 MB each) in cache, and OPT threads take the runs side by side. A fine batch brings ~500
        # rows: runs of 128 gave four threads five runs to share (45 ms for 537 rows x 9,922 pixels, 24 ms with 32).
        R = len(pn)
        cuts = list(range(0, R, 32)) + [R]
        list(_pool().map(rows, cuts[:-1], cuts[1:])) if OPT > 1 and len(cuts) > 2 else [rows(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        nx = nx_f64_fast(xr, xi, w)
        if nx is None:
            nx = (w * (xr.astype(np.float64) ** 2 + xi.astype(np.float64) ** 2)).sum(1)
        return A.reshape(n, self.K), self._kchip(w, w)[sel], nx[sel]

    def _shift_operands(self, xr, xi, w, x, y, sel, need_m=True, nb=None, bal=None):
        """The particle side when the chip makes the rows, one row per norm row in sel: (U, V, M) float32 in the
        chip's K order with w S_t X = cos(th) U + sin(th) V, th = x tx + y ty, and M = |w X| on both parts, which
        bounds every row the chip will make of that particle; then A2 and nx as _operands. None when the pixel
        coordinates are not integers (the exact phase of _shift needs them)."""
        if not self._turns_ok(x, y):
            return None
        n_out = len(sel) if nb is None else int(nb)
        s_opt, s2_opt = (bal[0], bal[1]) if bal is not None else (None, None)
        fast = shift_operands_kchip_fast(xr, xi, w, sel, self.NC, self.W, n_out, need_m=need_m, s=s_opt, s2=s2_opt)
        if fast is not None:
            return fast
        w64 = w.astype(np.float64)
        wr, wi = (w64 * xr).astype(np.float32), (w64 * xi).astype(np.float32)
        nx = (w64 * (xr.astype(np.float64) ** 2 + xi.astype(np.float64) ** 2)).sum(1)
        k = lambda a, b: self._kchip(a[sel], b[sel])  # noqa: E731
        U, V, A2 = k(wr, wi), k(-wi, wr), k(w, w)
        km = k(np.hypot(wr, wi), np.hypot(wr, wi)) if need_m else None
        if s_opt is not None:
            U = U * s_opt; V = V * s_opt
        if s2_opt is not None:
            A2 = A2 * s2_opt
        if n_out > len(sel):
            U = np.pad(U, ((0, n_out - len(sel)), (0, 0)))
            V = np.pad(V, ((0, n_out - len(sel)), (0, 0)))
            A2 = np.pad(A2, ((0, n_out - len(sel)), (0, 0)))
        return U, V, km, A2, nx[sel]

    def _turns_ok(self, x, y):
        """True when the chip can make this pixel set's translated rows (integer coordinates); its x, y in the
        chip's K order and their bounds are then in self.phase."""
        if self.pkey not in self.phase:
            ok = bool((np.rint(x) == x).all() and (np.rint(y) == y).all())
            if ok:
                xk = self._kchip(x[None], x[None])
                yk = self._kchip(y[None], y[None])
                if self.dev is not None and SHIFT_FUSED:
                    xh = np.zeros(self.NC * self.W, np.float32); xh[:self.P] = x
                    yh = np.zeros(self.NC * self.W, np.float32); yh[:self.P] = y
                    t_xb = self._put_tile_fast(np.broadcast_to(xh[None, :], (32, self.NC * self.W)).copy())
                    t_yb = self._put_tile_fast(np.broadcast_to(yh[None, :], (32, self.NC * self.W)).copy())
                else:
                    t_xb = t_yb = None
                self.phase[self.pkey] = (self._put(xk), self._put(yk),
                                         float(np.abs(x).max()), float(np.abs(y).max()), t_xb, t_yb)
            else:
                self.phase[self.pkey] = None
        return self.phase[self.pkey] is not None

    def _shift(self, U, V, tx, ty, dr, nb, rows, hifi4_shift=False, t_s=None):
        """A [rows, K] = cos(th) U + sin(th) V on the chip, th = x tx + y ty: the rows of _operands without the
        upload. U, V [norm rows, K]; device row slot * nb + norm row (_layout), so the images are copied by whole tiles.

        fp32 holds th ~ 20 rad to 2e-6, and that would be the error of the row. In turns it is exact: tx / 2 pi =
        a + da with a on a grid coarse enough that u = a x + b y is exact in fp32 (x, y are integers), u - round(u)
        is exact too, and th = 2 pi (u - round(u)) + (da x + db y) is rounded at |th| <= pi. Measured against
        float64 on [1024, 26880]: rms 9e-8 of the row (rounding the float64 row once: 3e-8), 17.5 ms."""
        ph = self.phase[self.pkey]
        t_x, t_y, xm, ym = ph[0], ph[1], ph[2], ph[3]
        t_xb, t_yb = (ph[4], ph[5]) if len(ph) >= 6 else (None, None)

        if self.dev is not None and SHIFT_FUSED and t_xb is not None and t_yb is not None:
            U_pad = U if len(U) == nb else np.pad(U, ((0, nb - len(U)), (0, 0)))
            tU0 = self._put_tile_fast(U_pad)
            tp = 2.0 * np.pi
            tx64, ty64 = tx.astype(np.float64), ty.astype(np.float64)
            q = 2.0 ** (23 - int(np.ceil(np.log2((np.abs(tx64).max() * xm + np.abs(ty64).max() * ym) / tp + 1.0))))
            a = np.rint(tx64 / tp * q) / q
            b = np.rint(ty64 / tp * q) / q
            da = (tx64 - tp * a).astype(np.float32)
            db = (ty64 - tp * b).astype(np.float32)
            RT = rows // 32
            params = np.zeros((4, rows), np.float32)
            params[0, dr] = a.astype(np.float32)
            params[1, dr] = b.astype(np.float32)
            params[2, dr] = da
            params[3, dr] = db
            params_rm = params.reshape(4, RT, 32).transpose(1, 0, 2).reshape(RT, 128)
            t_par = self._put(params_rm, ttnn.ROW_MAJOR_LAYOUT)
            kp_out = self.Kp if (not hifi4_shift and self.Kp >= self.K) else self.K
            A = shift_turn_combine_reim(t_xb, t_yb, tU0, t_par, rows, self.W, t_s=t_s, Kp=kp_out)
            _free(tU0, t_par)
            return A

        def lin(ca, cb):                        # ca x + cb y, [rows, K]
            cols = np.zeros((2, rows, 1), np.float32)
            cols[0, dr, 0], cols[1, dr, 0] = ca, cb
            ta, tb = self._put(cols[0]), self._put(cols[1])
            px, py = ttnn.multiply(ta, t_x), ttnn.multiply(tb, t_y)
            r = ttnn.add(px, py)
            _free(ta, tb, px, py)
            return r
        if self.dev is not None and rows <= 2048:
            U_pad = U if len(U) == nb else np.pad(U, ((0, nb - len(U)), (0, 0)))
            V_pad = V if len(V) == nb else np.pad(V, ((0, nb - len(V)), (0, 0)))
            tU0 = self._put_tile_fast(U_pad)
            tV0 = self._put_tile_fast(V_pad)
            tkey = (self.pkey, rows, np.ascontiguousarray(dr, np.int32).tobytes(),
                    np.ascontiguousarray(tx, np.float32).tobytes(), np.ascontiguousarray(ty, np.float32).tobytes())
            cached = self._turn_cache.get(tkey)
            if cached is not None:
                self._turn_cache.move_to_end(tkey)
                c, s = cached
            else:
                c, s = self._turn(tx, ty, lin)
                self._turn_cache[tkey] = (c, s)
                while len(self._turn_cache) > 8:
                    _, (oc, os_) = self._turn_cache.popitem(last=False)
                    _free(oc, os_)
            kp_out = self.Kp if (not hifi4_shift and self.Kp >= int(c.shape[1])) else int(c.shape[1])
            A = shift_combine(c, s, tU0, tV0, Kp=kp_out)
            _free(tU0, tV0)
            return A
        U_pad = U if len(U) == nb else np.pad(U, ((0, nb - len(U)), (0, 0)))
        V_pad = V if len(V) == nb else np.pad(V, ((0, nb - len(V)), (0, 0)))
        tU, tV = (_rep(self._put_tile_fast(v), rows // nb) for v in (U_pad, V_pad))
        return self._turn_rows(tx, ty, lin, tU, tV)

    def _turn_rows(self, tx, ty, lin, tU, tV):
        """cos(th) tU + sin(th) tV, th as in _turn, in the layout of tU and tV, which are consumed."""
        c, s = self._turn(tx, ty, lin)
        cu, sv = ttnn.multiply(c, tU), ttnn.multiply(s, tV)
        _free(c, s, tU, tV)
        A = ttnn.add(cu, sv)
        _free(cu, sv)
        return A

    def _turn(self, tx, ty, lin):
        """cos(th), sin(th) with th = x tx + y ty exact in turns (_shift); lin(ca, cb) = ca x + cb y."""
        xm, ym = self.phase[self.pkey][2:4]
        tp, tx, ty = 2 * np.pi, tx.astype(np.float64), ty.astype(np.float64)
        q = 2.0 ** (23 - int(np.ceil(np.log2((np.abs(tx).max() * xm + np.abs(ty).max() * ym) / tp + 1))))
        a, b = np.rint(tx / tp * q) / q, np.rint(ty / tp * q) / q
        u = lin(a, b)
        n = ttnn.round(u)
        f = ttnn.subtract(u, n)
        th0, dl = ttnn.multiply(f, tp), lin(tx - tp * a, ty - tp * b)
        th = ttnn.add(th0, dl)
        _free(u, n, f, th0, dl)
        c, s = ttnn.cos(th), ttnn.sin(th)
        _free(th)
        return c, s

    def _direct_pages(self, G, n, ids, r0, s0, tx, ty, x, y, NG=1, zero=False, T_req=None,
                      tG_cache=None, keep_tG=False):
        """proj_rot's image pages of particles ids at translations s0 .. s0 + T_MAX, made on the chip: no translated
        row passes through the host. G [N, NC, 32, 96] = g, g re X, g im X per chunk as three tiles (_wide).

        A page is 1,024 fp32 and so is a tile: the tensor is [n, NC, 32, 32 NA] in tiles, NA = 2 T_MAX + 1, whose tile
        (particle, chunk, a) is the kernel's page (particle NC + chunk) NA + a. Page a = 0 is g (th = 0 there), then
        re, im of each translation: cos(th) (g re X, g im X) + sin(th) (-g im X, g re X) as in _shift. The shape is
        the same for every program of a pixel set and n (the caller rounds the particles up): a new shape costs
        every op here a program, 0.8 s together. Translations and particles past the real ones get th = 0 and
        g = 0, pages nobody reads. NG > 1: the next groups of T_MAX translations follow in the same tensor,
        [n, NC, 32, 32 NA NG], so a program's groups cost one build (15 ops whatever the size). zero: the image after
        a particle's last translation is all zero (the shell rows' sum w |ref|^2), one more multiply by a 0 / 1 page mask.

        HALF: re and im of a translation share th, so the phase ops run on [n, NC, 32, 32 T_MAX NG], one tile a
        translation, and the tensor is [n, NC, 32, 32 (2 T_MAX NG + 1)]: the re pages, the im pages, then g
        (proj_rot's half). The pages hold the same products, re = cos g re X - sin g im X, im = cos g im X + sin g re X."""
        T_use = T_req if (PAGE_KERN and NG == 1 and T_req is not None and 1 <= T_req <= T_MAX) else T_MAX
        T, NA, NC = T_use, 2 * T_use + 1, self.NC
        W = NG * (T if HALF else NA)            # phase tiles a chunk
        if PAGE_KERN:
            if (self.pkey, "xy") not in self.pages:
                xy = np.zeros((2, NC * 1024), np.float32)
                xy[0, :self.P], xy[1, :self.P] = x, y
                self.pages[self.pkey, "xy"] = [self._put(_wide(xy.reshape(2, NC, 1, 1024)))]
            t_xy = self.pages[self.pkey, "xy"][0]
            tG_key = (n, ids.tobytes()) if tG_cache is not None else None
            tG = tG_cache.get(tG_key) if tG_key is not None else None
            tG_owned = (tG is None)
            if tG is None:
                if G.ndim == 4 and G.shape[2] == 3 and G.shape[3] == 1024:
                    contig_ids = len(ids) > 0 and int(ids[-1]) - int(ids[0]) == len(ids) - 1
                    if contig_ids and n == len(ids):
                        G_src = G[int(ids[0]):int(ids[-1]) + 1]
                    else:
                        buf = getattr(self, "_g_src_buf", None)
                        if buf is None or buf.shape != (n, NC, 3, 1024):
                            buf = np.empty((n, NC, 3, 1024), np.float32)
                            self._g_src_buf = buf
                        if contig_ids:
                            buf[:len(ids)] = G[int(ids[0]):int(ids[-1]) + 1]
                        else:
                            np.take(G, ids, axis=0, out=buf[:len(ids)])
                        if len(ids) < n:
                            buf[len(ids):] = 0.0
                        G_src = buf
                    tG = ttnn.from_torch(torch.from_numpy(G_src.reshape(3 * n * NC, 1024)),
                                         dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
                elif G.ndim == 5:
                    G_src = np.zeros((n, NC, 3, 1024), np.float32)
                    for k in range(3):
                        G_src[:len(ids), :, k] = G[k, ids].reshape(len(ids), NC, 1024)[..., _INV_FACE]
                    tG = ttnn.from_torch(torch.from_numpy(G_src.reshape(3 * n * NC, 1024)),
                                         dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
                else:
                    G_src = np.zeros((n, NC, 3, 1024), np.float32)
                    for k in range(3):
                        G_src[:len(ids), :, k] = G[ids][..., 32 * k:32 * k + 32].reshape(len(ids), NC, 1024)[..., _INV_FACE]
                    tG = ttnn.from_torch(torch.from_numpy(G_src.reshape(3 * n * NC, 1024)),
                                         dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
                if tG_cache is not None and keep_tG:
                    tG_cache[tG_key] = tG
                    tG_owned = False
            xm, ym = self.phase[self.pkey][2:4]
            par_f = getattr(self, "_par_f_buf", None)
            if par_f is None or par_f.shape != (n, 4 * W + 16):
                par_f = np.empty((n, 4 * W + 16), np.float32)
                self._par_f_buf = par_f
            if not direct_pages_par_fast(ids, r0, tx, ty, s0, n, W, xm, ym, zero, par_f):
                cx_cy_buf = getattr(self, "_cx_cy_buf", None)
                if cx_cy_buf is None or cx_cy_buf.shape != (2, n, NG * T):
                    cx_cy_buf = np.empty((2, n, NG * T), np.float64)
                    self._cx_cy_buf = cx_cy_buf
                cx_cy_buf.fill(0.0)
                cx, cy = cx_cy_buf[0], cx_cy_buf[1]
                for j, i in enumerate(ids):
                    k = max(min(int(r0[i + 1] - r0[i]) - s0, NG * T), 0)
                    cx[j, :k], cy[j, :k] = tx[r0[i] + s0:r0[i] + s0 + k], ty[r0[i] + s0:r0[i] + s0 + k]
                tp = 2 * np.pi
                q = 2.0 ** (23 - int(np.ceil(np.log2((np.abs(cx).max() * xm + np.abs(cy).max() * ym) / tp + 1))))
                a = np.rint(cx / tp * q) / q
                b = np.rint(cy / tp * q) / q
                par_f.fill(0.0)
                par_f[:, 0:4 * W:4] = a
                par_f[:, 1:4 * W:4] = b
                par_f[:, 2:4 * W:4] = cx - tp * a
                par_f[:, 3:4 * W:4] = cy - tp * b
                par_u = par_f.view(np.uint32)
                par_u[:, 4 * W] = 0xFFFFFFFF
                if zero:
                    for j, i in enumerate(ids):
                        z = int(r0[i + 1] - r0[i]) - s0
                        if 0 <= z < W:
                            par_u[j, 4 * W] = z
            t_par = ttnn.from_torch(torch.from_numpy(par_f.view(np.int32)),
                                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            t = direct_pages(t_xy, tG, t_par, n, NC, W)
            _free(t_par)
            if tG_owned:
                _free(tG)
            return t
        cx_cy_buf = getattr(self, "_cx_cy_buf", None)
        if cx_cy_buf is None or cx_cy_buf.shape != (2, n, NG * T):
            cx_cy_buf = np.empty((2, n, NG * T), np.float64)
            self._cx_cy_buf = cx_cy_buf
        cx_cy_buf.fill(0.0)
        cx, cy = cx_cy_buf[0], cx_cy_buf[1]
        for j, i in enumerate(ids):
            k = max(min(int(r0[i + 1] - r0[i]) - s0, NG * T), 0)
            cx[j, :k], cy[j, :k] = tx[r0[i] + s0:r0[i] + s0 + k], ty[r0[i] + s0:r0[i] + s0 + k]
        if (self.pkey, W) not in self.pages:
            xy = np.zeros((2, NC * 1024), np.float32)
            xy[0, :self.P], xy[1, :self.P] = x, y
            self.pages[self.pkey, W] = [self._put(_wide(np.repeat(v.reshape(1, NC, 1, 1024), W, 2))) for v in xy]
        t_x, t_y = self.pages[self.pkey, W]

        def lin(ca, cb):                        # per page: a = 0 none, then each translation's twice; [n, 1, 1, 32 NA NG]
            if HALF:
                cols = np.empty((2, n, 1, 1, W, 32), np.float32)
                cols[0, :, 0, 0] = ca.reshape(n, W, 1)
                cols[1, :, 0, 0] = cb.reshape(n, W, 1)
            else:
                cols = np.zeros((2, n, 1, 1, NG, NA, 32), np.float32)
                cols[0, :, 0, 0, :, 1:], cols[1, :, 0, 0, :, 1:] = (
                    np.repeat(v.reshape(n, NG, T), 2, 2)[..., None] for v in (ca, cb))
            ta, tb = (ttnn.to_layout(self._put(v.reshape(n, 1, 1, W * 32), ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
                      for v in cols)
            px, py = ttnn.multiply(ta, t_x), ttnn.multiply(tb, t_y)
            r = ttnn.add(px, py)
            _free(ta, tb, px, py)
            return r
        if G.ndim == 5:
            Gn = np.zeros((3, n) + G.shape[2:], np.float32)
            Gn[:, :len(ids)] = G[:, ids]
            g, re, im = Gn[0], Gn[1], Gn[2]
        else:
            Gn = np.zeros((n,) + G.shape[1:], np.float32)
            Gn[:len(ids)] = G[ids]
            g, re, im = (Gn[..., 32 * k:32 * k + 32] for k in range(3))
        if HALF:
            c, s = self._turn(cx.ravel(), cy.ravel(), lin)
            tre, tim = (_rep(self._put(v), W, 3) for v in (re, im))
            if PAGE_FMA:
                cr, ci = ttnn.multiply(c, tre), ttnn.multiply(c, tim)
                _free(c)
                re_p = ttnn.addcmul(cr, s, tim, value=-1.0)
                im_p = ttnn.addcmul(ci, s, tre, value=1.0)
                _free(s, tre, tim, cr, ci)
                parts = re_p, im_p, self._put(g)
            else:
                cr, si = ttnn.multiply(c, tre), ttnn.multiply(s, tim)
                ci, sr = ttnn.multiply(c, tim), ttnn.multiply(s, tre)
                _free(c, s, tre, tim)
                parts = ttnn.subtract(cr, si), ttnn.add(ci, sr), self._put(g)
                _free(cr, si, ci, sr)
            t = ttnn.concat(list(parts), dim=3)
            _free(*parts)
            if zero:
                m = np.ones((n, 2 * W + 1, 32), np.float32)
                for j, i in enumerate(ids):
                    z = int(r0[i + 1] - r0[i]) - s0
                    if 0 <= z < W:
                        m[j, z] = m[j, W + z] = 0
                t_m = ttnn.to_layout(self._put(m.reshape(n, 1, 1, (2 * W + 1) * 32), ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
                t, old = ttnn.multiply(t, t_m), t
                _free(old, t_m)
            return t

        def pages(head, pair):                  # head, then the pair T times; all of that NG times
            parts = self._put(head), _rep(self._put(np.concatenate(pair, 3)), T, 3)
            t = ttnn.concat(list(parts), dim=3)
            _free(*parts)
            return _rep(t, NG, 3)
        A = self._turn_rows(cx.ravel(), cy.ravel(), lin, pages(g, (re, im)), pages(np.zeros_like(g), (-im, re)))
        if zero:
            keep = np.ones((n, NG * T, 2), np.float32)
            for j, i in enumerate(ids):
                z = int(r0[i + 1] - r0[i]) - s0                     # the slot after the last translation, if in this tensor
                if 0 <= z < NG * T:
                    keep[j, z] = 0
            m = np.ones((n, NG, NA, 32), np.float32)
            m[:, :, 1:] = keep.reshape(n, NG, 2 * T, 1)
            t_m = ttnn.to_layout(self._put(m.reshape(n, 1, 1, NG * NA * 32), ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
            A, old = ttnn.multiply(A, t_m), A
            _free(old, t_m)
        return A

    def _d2_operands(self, xr, xi, w, tx, ty, pn, x, y, need_m=True, hifi4=0, tight_rows=True, bal=None):
        """d2's host part: the row layout, then the particle side (U, V, M, A2 when the chip makes the rows, else
        A, A2) and the norms as float32 hi + lo halves."""
        dr, sel, nb, rows = self._layout(pn, len(xr), hifi4=hifi4, tight_rows=tight_rows)
        # the chip makes the rows itself where its two images per norm row are a small upload beside the rows
        use_reim = (self.dev is not None and SHIFT_FUSED and SHIFT and 4 * nb <= rows and self._turns_ok(x, y))
        half_a2 = bool(hifi4 == 1 and self.dev is not None)
        if use_reim:
            s2_opt = bal[1] if (bal is not None and len(bal[1]) == (self.K // 2 if half_a2 else self.K)) else None
            reim = shift_operands_reim_fast(xr, xi, w, sel, self.NC, self.W, nb, need_m=need_m,
                                            s2=s2_opt, half_a2=half_a2)
            if reim is not None:
                U, M, A20, nx = reim
                nxh = (nx / 2).astype(np.float32)
                return dr, sel, nb, rows, [U, None, M, A20, (None, s2_opt)], None, A20, nxh, (nx / 2 - nxh).astype(np.float32)
        if xr.dtype == np.uint16:
            xr = (xr.astype(np.uint32) << 16).view(np.float32)
            xi = (xi.astype(np.uint32) << 16).view(np.float32)
            w = (w.astype(np.uint32) << 16).view(np.float32)
        elif xr.dtype == np.float16:
            xr = xr.astype(np.float32)
            xi = xi.astype(np.float32)
        ops = self._shift_operands(xr, xi, w, x, y, sel, need_m=need_m, nb=nb, bal=bal) if SHIFT and 4 * nb <= rows else None
        A0 = None
        if ops is None:
            up = min(-(-(int(dr.max()) + 1) // RUP) * RUP, rows)
            A0, A20, nx = self._operands(xr, xi, w, tx, ty, pn, x, y, dr, sel, up)
            if half_a2:
                A20 = A20.reshape(len(A20), self.NC, 2, self.W)[:, :, 0, :].reshape(len(A20), self.K // 2).copy()
        else:
            *ops, A20, nx = ops
            if half_a2 and A20.shape[1] == self.K:
                A20 = A20.reshape(len(A20), self.NC, 2, self.W)[:, :, 0, :].reshape(len(A20), self.K // 2).copy()
        nxh = (nx / 2).astype(np.float32)
        return dr, sel, nb, rows, ops and ops + [A20, bal], A0, A20, nxh, (nx / 2 - nxh).astype(np.float32)

    @contextlib.contextmanager
    def _on(self, pkey):
        """The pixel set pkey (already on the chip) as the current one for host work, then back."""
        was = self.pix, self.P, self.NC, self.pkey, self.K, self.Kp
        self.pix, self.P, self.NC = self.pixsets[pkey]
        self.pkey = pkey
        self.K = self.NC * 2 * (-(-self.P // 32) * 32 if K_PACK and self.NC == 1 else 1024)
        self.Kp = k_pad(self.K)
        try:
            yield
        finally:
            self.pix, self.P, self.NC, self.pkey, self.K, self.Kp = was

    def prep_d2(self, pkey, xr, xi, w, tx, ty, pn, x, y, ref_key=None, has_prior=True):
        """d2's host operands for a later call on pixel set pkey, made now (OVERLAP); None where that call makes
        them itself (pixel set or its phase table not on the chip yet)."""
        if pkey not in self.pixsets or (SHIFT and pkey not in self.phase) or self.pixsets[pkey][1] != len(x):
            return None
        hifi4 = COARSE_HIFI4 if has_prior else 0
        held_ok = bool(hifi4 and ref_key is not None and self.ref_key == (ref_key, self.nc, self.nc2, hifi4) and self.bal is not None)
        need_m = not held_ok
        bal_hint = self.bal if (held_ok and hifi4 == 1) else None
        with self._on(pkey):
            return self._d2_operands(xr, xi, w, tx, ty, pn, x, y, need_m=need_m, hifi4=hifi4, tight_rows=True, bal=bal_hint)

    def d2(self, eul, xr, xi, w, tx, ty, pn, x, y, ref_key=None, out=None, prior=None, pre=None, tight_rows=True):
        self.flush_pending()
        """float32 [R, O]. eul [O, 9]; xr, xi, w [N, P]; tx, ty, pn [R]: row r scores particle pn[r] at translation
        (tx[r], ty[r]) (phase = x tx + y ty, RELION's units), so particles may bring different numbers of translations.

        ref_key names an orientation set shared by many batches (a global pass): its projections and digits stay on
        the chip until another key or model arrives, so the key must also identify the pixel set. Without it the set
        is used once. out: where to write the result (the server passes the shared segment).

        prior = (lo [O], lt [R], window), float64: -log of RELION's orientation prior per orientation (inf = excluded)
        and of its offset prior per row. Then the dense matrix stays on the chip and the call returns the candidates
        instead, (row [n] int32, orientation [n] int32, delta [n] float32, best [N] float64): every sample whose
        d2 + lo + lt lies within window of its particle's best, delta = that distance, in row order.
        """
        R = len(tx)
        t0 = time.time()
        n, n2 = (self.nc, self.nc2) if prior is not None else (self.n, self.n2)
        hifi4 = self.ref_key[3] if (isinstance(self.ref_key, tuple) and len(self.ref_key) >= 4 and self.ref_key[0] == ref_key) else COARSE_HIFI4
        eul = np.asarray(eul, np.float32).reshape(-1, 9)
        half_b2 = bool(hifi4 == 1 and self.dev is not None)
        ref_bytes_pre = ((6 if half_b2 else 8) * self.K) if hifi4 == 1 else (4 * self.K + 2 * n2 * self.Kp if hifi4 == 2 else 2 * (n + n2) * self.Kp)
        omax_pre = max(OBLK, int(self.free * REF_FRAC) // ref_bytes_pre // OBLK * OBLK) if self.free else len(eul)
        held_pre = bool(ref_key is not None and len(eul) <= omax_pre and self.ref_key == (ref_key, n, n2, hifi4) and self.bal is not None)
        need_m = not (hifi4 and held_pre)
        bal_hint = self.bal if (hifi4 == 1 and held_pre) else None
        dr, sel, nb, rows, ops, A0, A20, nxh, nxl = self._d2_operands(xr, xi, w, tx, ty, pn, x, y, need_m=need_m, hifi4=hifi4, tight_rows=tight_rows, bal=bal_hint) if pre is None else pre
        pre_bal = None
        if ops is not None:
            if len(ops) == 5:
                U0, V0, M0, A20, pre_bal = ops
            else:
                U0, V0, M0, A20 = ops
        pad = lambda v: np.pad(v, (0, nb - len(v)))[:, None]    # noqa: E731
        if prior is None:
            out = np.empty((R, len(eul)), np.float32) if out is None else out
        else:
            plo, plt, window = np.asarray(prior[0], np.float64) / 2, np.asarray(prior[1], np.float64), float(prior[2])
            plo = np.where(np.isfinite(plo), plo, FARP)
            kept, rmin = [], []
        t0 = t1 = self._mark_host("host_s", t0) if (PIPE_FINE and not SUB) else self._mark("host_s", t0)
        t_nxh, t_nxl = self._put(pad(nxh)), self._put(pad(nxl))

        def tsum(a, b):     # TwoSum in true-fp32 eltwise ops: a + b = s + err exactly
            s_ = ttnn.add(a, b)
            bp = ttnn.subtract(s_, a)
            return s_, ttnn.add(ttnn.subtract(a, ttnn.subtract(s_, bp)), ttnn.subtract(b, bp))

        # The digit planes of a reference set (two products, bf16 planes) get a third of the memory the model's
        # table left. At full image size that is about 1,000 orientations and a call brings more: it is then
        # projected, scored and dropped a piece at a time, each piece with its own balance, and never held.
        rkey = (ref_key, n, n2, hifi4) if ref_key is not None else None
        ref_bytes = ((6 if half_b2 else 8) * self.K) if hifi4 == 1 else (4 * self.K + 2 * n2 * self.Kp if hifi4 == 2 else 2 * (n + n2) * self.Kp)
        omax = max(OBLK, int(self.free * REF_FRAC) // ref_bytes // OBLK * OBLK)
        if len(eul) > omax:
            rkey = None
        held = rkey is not None and rkey == self.ref_key
        if ops is not None and M0 is None and (not held or not hifi4):
            if V0 is not None:
                M0 = np.hypot(U0[:len(sel)], V0[:len(sel)])
            else:
                u3 = U0[:len(sel)].reshape(len(sel), self.NC, 2, self.W)
                mh = np.hypot(u3[:, :, 0, :], u3[:, :, 1, :])
                M0 = np.stack([mh, mh], axis=2).reshape(len(sel), self.K)
        ma, ma2 = (None, None) if held else (_amax(A0 if ops is None else M0, 0), _amax(A20, 0))
        t_rmin = None
        rmin_items = []
        rmin_env = os.environ.get("TT_RELION_RMIN_EXACT", "auto").strip().lower()
        rmin_auto = (rmin_env in ("auto", "adaptive", "3")) and (self.dev is not None)
        rmin_exact = ((rmin_env in ("1", "always", "true")) or (rmin_auto and self._rmin_ovf >= 2)) and (self.dev is not None)
        rmin_lazy = ((rmin_env in ("lazy", "2")) or (rmin_auto and not rmin_exact)) and (self.dev is not None)
        rmin_onchip = int(os.environ.get("TT_RELION_RMIN_ONCHIP", "1") not in ("", "0"))
        g_dev = None if self.dev is None else self.dev.compute_with_storage_grid_size()
        max_cores_d2 = 0 if g_dev is None else int(g_dev.x) * int(g_dev.y)
        skip_rmin = False
        if prior is not None:
            if self._dense_ovf.get((self.model_key, len(eul)), 0) >= 1:
                skip_rmin = True
            elif max_cores_d2 > 0 and len(eul) <= (OCH_HIFI4 if hifi4 == 1 else OCH):
                nc_s = min(max_cores_d2, (rows // 32) * (-(-len(eul) // 32)))
                if nc_s > 0 and rows * len(eul) <= 2 * nc_s * 4096:
                    skip_rmin = True
        for o0 in range(0, len(eul), omax):
            if held:
                refs, (s, s2) = self.refs, self.bal
            else:
                ne = len(eul[o0:o0 + omax])
                refs = self._project(eul[o0:o0 + omax], pad_och=bool(hifi4), och=(OCH_HIFI4 if hifi4 == 1 else OCH), half_b2=half_b2)
                nblk = -(-ne // OBLK)
                t0 = self._mark("proj_s", t0, (self.NC,), nblk)
                s, s2 = self._balance(refs, ma, ma2, n, n2, hifi4=hifi4)
                t0 = self._mark("refdig_s", t0, (self.Kp,), nblk)
                if rkey is not None:
                    self._drop_refs()
                    self.refs, self.bal, self.ref_key = refs, (s, s2), rkey
            last = o0 + omax >= len(eul)
            s2_scaled = (ops is not None and pre_bal is not None and pre_bal[1] is s2)
            s_scaled = (ops is not None and pre_bal is not None and pre_bal[0] is s)
            A2 = A20 if s2_scaled else (A20 * s2)               # powers of two: exact in fp32
            tea = tea2 = None
            if ops is None:
                A = np.multiply(A0, s, out=A0 if last else None)
                ea = None if hifi4 else _exp(_amax(A, 1))
                tA = self._put_tile_fast(A)
                if not hifi4:
                    tea = self._ti(ea, rows)
            else:                               # a row's exponent from its particle's bound: cos^2 + sin^2 = 1 to 1e-6 there
                if hifi4:
                    ea = None
                else:
                    ea = np.zeros((rows // nb, nb), np.int32)
                    ea[:, :len(M0)] = _exp((M0 * s).max(1) * (1 + 1e-5))
                    ea = ea.reshape(-1)
                if self.dev is not None and SHIFT_FUSED and V0 is None:
                    # Unscaled U0 goes directly to shift_turn_combine_reim with cached on-chip t_s!
                    if rkey is not None and self.bal is not None and self.bal[0] is s:
                        t_s = getattr(self, "_bal_ts", None)
                        if t_s is None or getattr(self, "_bal_ts_src", None) is not s:
                            if t_s is not None:
                                ttnn.deallocate(t_s)
                            t_s = self._put(s.reshape(self.K // 32, 32), ttnn.ROW_MAJOR_LAYOUT)
                            self._bal_ts = t_s
                            self._bal_ts_src = s
                        free_ts = False
                    else:
                        t_s = self._put(s.reshape(self.K // 32, 32), ttnn.ROW_MAJOR_LAYOUT)
                        free_ts = True
                    tA = self._shift(U0, None, tx, ty, dr, nb, rows, hifi4_shift=bool(hifi4), t_s=t_s)
                    if free_ts:
                        ttnn.deallocate(t_s)
                else:
                    U_in = U0 if s_scaled else (U0 * s)
                    V_in = V0 if s_scaled else (V0 * s)
                    tA = self._shift(U_in, V_in, tx, ty, dr, nb, rows, hifi4_shift=bool(hifi4))
                if not hifi4:
                    tea = self._ti(ea, rows)
            if not hifi4 and self.dev is not None and self.Kp >= A2.shape[1]:
                a2_pad = A2 if (len(A2) == nb and A2.shape[1] == self.Kp) else np.pad(A2, ((0, nb - len(A2)), (0, self.Kp - A2.shape[1])))
                tA2 = self._put_tile_fast(a2_pad)
            else:
                pad_r = min(-len(A2) % RUP, nb - len(A2))
                a2_pad = A2 if pad_r == 0 else np.pad(A2, ((0, pad_r), (0, 0)))
                tA2 = self._put_tile_fast(a2_pad)
            if hifi4:
                if hifi4 == 2:
                    ea2 = _exp(_amax(A2, 1))
                    tea2 = self._ti(ea2, nb)
                pr_a = rows - int(tA.shape[0])
                tAp = ttnn.pad(tA, [(0, pr_a), (0, 0)], 0.0) if pr_a else tA
                if hifi4 == 1:
                    pr_a2 = nb - int(tA2.shape[0])
                    tA2p = ttnn.pad(tA2, [(0, pr_a2), (0, 0)], 0.0) if pr_a2 else tA2
                    Ad = A2d = ea2 = None
                else:
                    A2d = self._digits(tA2, ea2, nb, n2, tea=tea2)
                    Ad = tA2p = None
            else:
                ea2 = _exp(_amax(A2, 1))
                tea2 = self._ti(ea2, nb)
                Ad = self._digits(tA, ea, rows, n, tea=tea)
                A2d = self._digits(tA2, ea2, nb, n2, tea=tea2)
                tAp = tA2p = None
            pipe = COARSE_PIPE and (not SUB) and ((prior is None) or rmin_exact or rmin_onchip or skip_rmin)
            t0 = self._mark_host("imgdig_s", t0) if (PIPE_FINE and pipe) else self._mark("imgdig_s", t0, (rows, nb, self.Kp))
            pending_d2h = []
            oo = o0
            for r in refs:
                if hifi4:
                    cfg = self._hifi4_cfg()
                    ts = time.time()
                    Ch = ttnn.matmul(tAp, r["Bb"], transpose_b=True, dtype=ttnn.float32, compute_kernel_config=cfg)
                    ts = self._sub("px_oz_s", ts)
                    if hifi4 == 1:
                        Nh = ttnn.matmul(tA2p, r["B2b"], transpose_b=True, dtype=ttnn.float32, compute_kernel_config=cfg)
                        ts = self._sub("pn_oz_s", ts)
                        sh = ttnn.add(ttnn.multiply(Nh, 0.5), t_nxh)
                        ttnn.deallocate(Nh)
                        if prior is not None:
                            Op = int(sh.shape[1])
                            p_chunk = plo[oo:oo + r["O"]]
                            if r["O"] < Op or p_chunk.any():
                                if rkey is not None and "_p" in r and np.array_equal(p_chunk, r["_p"]):
                                    t_ph = r["_tph"]
                                else:
                                    ph = np.full(Op, FARP, np.float32)
                                    ph[:r["O"]] = p_chunk
                                    t_ph = self._put(ph[None])
                                    if rkey is not None:
                                        if "_tph" in r:
                                            ttnn.deallocate(r["_tph"])
                                        r["_p"], r["_tph"] = p_chunk.copy(), t_ph
                                sh = ttnn.add(sh, t_ph)
                                if rkey is None:
                                    ttnn.deallocate(t_ph)
                        sh = _rep(sh, rows // nb)
                        D = ttnn.subtract(sh, Ch)
                        Cl = lo = None
                    else:
                        Nh, Nl = self._product(A2d, ea2, nb, r, "B2", n2, tea=tea2)
                        ts = time.time()
                        sh, se = tsum(ttnn.multiply(Nh, 0.5), ttnn.add(ttnn.multiply(Nh, 0.0), t_nxh))
                        lo = ttnn.add(ttnn.add(se, ttnn.multiply(Nl, 0.5)), t_nxl)
                        for t in (Nh, Nl):
                            ttnn.deallocate(t)
                        if prior is not None:
                            Op = int(sh.shape[1])
                            p_chunk = plo[oo:oo + r["O"]]
                            if r["O"] < Op or p_chunk.any():
                                if rkey is not None and "_p" in r and np.array_equal(p_chunk, r["_p"]):
                                    t_ph, t_pl = r["_tph"], r["_tpl"]
                                else:
                                    ph = np.full(Op, FARP, np.float32)
                                    ph[:r["O"]] = p_chunk
                                    pl = np.zeros(Op, np.float32)
                                    pl[:r["O"]] = p_chunk - ph[:r["O"]].astype(np.float64)
                                    t_ph, t_pl = self._put(ph[None]), self._put(pl[None])
                                    if rkey is not None:
                                        for old_k in ("_tph", "_tpl"):
                                            if old_k in r:
                                                ttnn.deallocate(r[old_k])
                                        r["_p"], r["_tph"], r["_tpl"] = p_chunk.copy(), t_ph, t_pl
                                sh, sp = tsum(sh, ttnn.add(ttnn.multiply(sh, 0.0), t_ph))
                                lo = ttnn.add(ttnn.add(lo, sp), t_pl)
                                if rkey is None:
                                    for t in (t_ph, t_pl):
                                        ttnn.deallocate(t)
                        sh, lo = _rep(sh, rows // nb), _rep(lo, rows // nb)
                        D = ttnn.subtract(ttnn.add(sh, lo), Ch)
                        Cl = None
                else:
                    Ch, Cl = self._product(Ad, ea, rows, r, "B", n, tea=tea)
                    Nh, Nl = self._product(A2d, ea2, nb, r, "B2", n2, tea=tea2)
                    ts = time.time()
                    t_ph = t_pl = None
                    if prior is not None:
                        Op = int(Nh.shape[1])
                        p_chunk = plo[oo:oo + r["O"]]
                        if r["O"] < Op or p_chunk.any():
                            if rkey is not None and "_p" in r and np.array_equal(p_chunk, r["_p"]):
                                t_ph, t_pl = r["_tph"], r["_tpl"]
                            else:
                                ph = np.full(Op, FARP, np.float32)
                                ph[:r["O"]] = p_chunk
                                pl = np.zeros(Op, np.float32)
                                pl[:r["O"]] = p_chunk - ph[:r["O"]].astype(np.float64)
                                t_ph, t_pl = self._put(ph[None]), self._put(pl[None])
                                if rkey is not None:
                                    for old_k in ("_tph", "_tpl"):
                                        if old_k in r:
                                            ttnn.deallocate(r[old_k])
                                    r["_p"], r["_tph"], r["_tpl"] = p_chunk.copy(), t_ph, t_pl
                    use_rm = (self.dev is not None) and (prior is None or skip_rmin)
                    rmap_t = self._get_row_map(rows, dr) if use_rm else None
                    if self.dev is not None:
                        D = d2_assemble(Ch, Cl, Nh, Nl, t_nxh, t_nxl, t_ph, t_pl,
                                        row_map_t=rmap_t, R_out=len(dr) if use_rm else 0,
                                        scale2=(prior is None))
                        sh = lo = None
                        for t in (Nh, Nl):
                            ttnn.deallocate(t)
                        if rkey is None and t_ph is not None:
                            for t in (t_ph, t_pl):
                                ttnn.deallocate(t)
                    else:
                        sh, se = tsum(ttnn.multiply(Nh, 0.5), ttnn.add(ttnn.multiply(Nh, 0.0), t_nxh))
                        lo = ttnn.add(ttnn.add(se, ttnn.multiply(Nl, 0.5)), t_nxl)
                        for t in (Nh, Nl):
                            ttnn.deallocate(t)
                        if t_ph is not None:
                            sh, sp = tsum(sh, ttnn.add(ttnn.multiply(sh, 0.0), t_ph))
                            lo = ttnn.add(ttnn.add(lo, sp), t_pl)
                            if rkey is None:
                                for t in (t_ph, t_pl):
                                    ttnn.deallocate(t)
                        sh, lo = _rep(sh, rows // nb), _rep(lo, rows // nb)
                        dh, de = tsum(sh, ttnn.neg(Ch))
                        D = ttnn.add(dh, ttnn.subtract(ttnn.add(de, lo), Cl))
                self._sub("p_asm_s", ts)
                if not pipe:
                    t0 = self._mark("prod_s", t0, (rows, nb, self.Kp, -(-r["O"] // OBLK), prior is not None))
                if prior is None:
                    scaled_on_dev = (not hifi4 and self.dev is not None)
                    if self.multi_cq and len(refs) > 1:
                        pending_d2h.append((
                            self._d2h_enqueue(D), oo, r["O"], scaled_on_dev, time.time(),
                            ("fine_prod", rows, nb, self.Kp, -(-r["O"] // OBLK), bool(hifi4)),
                        ))
                        D = None  # freed in _d2h_finish_sleep
                    else:
                        if pipe and self.dev is not None:
                            self._sleep_sync(t0, ("fine_prod", rows, nb, self.Kp, -(-r["O"] // OBLK), bool(hifi4)))
                        d_arr = ttnn.to_torch(D).numpy()
                        if scaled_on_dev:
                            out[:, oo:oo + r["O"]] = d_arr[:, :r["O"]]
                        else:
                            np.multiply(d_arr[dr, :r["O"]], 2.0, out=out[:, oo:oo + r["O"]])     # the chip holds d2 / 2
                else:                           # the row minima come back; the matrix waits for its window
                    if not skip_rmin:
                        if rmin_exact:
                            rmin_items.append(row_min_enqueue(D, r["O"]))
                        else:
                            m = ttnn.min(D, dim=-1, keepdim=True)
                            if rmin_onchip:
                                if t_rmin is None:
                                    t_rmin = m
                                else:
                                    m2 = ttnn.minimum(t_rmin, m)
                                    ttnn.deallocate(t_rmin); ttnn.deallocate(m)
                                    t_rmin = m2
                            else:
                                rmin.append(ttnn.to_torch(m).double().numpy().reshape(-1)[dr])
                                ttnn.deallocate(m)
                    kept.append((D, oo, r["O"]))
                    if not skip_rmin:
                        self._sub("rd_min_s", t0)
                if not pipe:
                    t0 = self._mark("read_s", t0)
                oo += r["O"]
                for t in (Ch, Cl, sh, lo) + ((D,) if prior is None else ()):
                    if t is not None:
                        ttnn.deallocate(t)
            if pending_d2h:
                for item, oo_i, O_i, scaled_on_dev, t_enq, pkey in pending_d2h:
                    d_arr = self._d2h_finish_sleep(item, t_enq, pkey)
                    if scaled_on_dev:
                        out[:, oo_i:oo_i + O_i] = d_arr[:, :O_i]
                    else:
                        np.multiply(d_arr[dr, :O_i], 2.0, out=out[:, oo_i:oo_i + O_i])
                pending_d2h.clear()
                t0 = self._mark_host("read_s", t0)
            elif pipe and refs:
                if prior is None:
                    t0 = self._mark_host("prod_s", t0)
                else:
                    t0 = self._mark("prod_s", t0, (rows, nb, self.Kp, True, bool(hifi4), bool(rmin_exact)), len(refs))
            for t in (tAp if tAp is not tA else None, tA2p if tA2p is not tA2 else None, tA, tA2, Ad, A2d, tea, tea2):
                if t is not None:
                    ttnn.deallocate(t)
            if self._cq1_hold:
                _free(*self._cq1_hold)
                self._cq1_hold.clear()
            if rkey is None:
                for r in refs:
                    for v in r.values():
                        if isinstance(v, ttnn.Tensor):
                            ttnn.deallocate(v)
        if prior is not None:
            if skip_rmin:
                rmin_arr = None
            elif rmin_exact:
                rmin_arr = row_min_finish(rmin_items, dr)
                self._sub("rd_min_s", t0)
            elif t_rmin is not None:
                rmin_arr = ttnn.to_torch(t_rmin).double().numpy().reshape(-1)[dr]
                ttnn.deallocate(t_rmin)
                self._sub("rd_min_s", t0)
            else:
                rmin_arr = np.min(rmin, 0)
            out = self._candidates(kept, rmin_arr, plt, window, dr, pn, len(xr), rows,
                                   rmin_exact=rmin_exact, rmin_lazy=rmin_lazy,
                                   dense_compacted=(skip_rmin and not hifi4 and self.dev is not None))
            if PIPE_FINE and not SUB:
                self._mark_host("read_s", t0)
            else:
                self._mark("read_s", t0)
        for t in (t_nxh, t_nxl):
            ttnn.deallocate(t)
        c = self.c
        c["dev_s"] += time.time() - t1
        c["batches"], c["rows"], c["rows_padded"] = c["batches"] + 1, c["rows"] + R, c["rows_padded"] + rows
        return out

    def _pack_multi2d_refs(self, B_chunk, hifi4=0):
        """Pack [O_c, self.K] float32 host projections into OCH-sized on-chip (B, B2) dicts."""
        out = []
        half_b2 = (hifi4 == 1)
        och = OCH_HIFI4 if half_b2 else OCH
        for o0 in range(0, len(B_chunk), och):
            bc = B_chunk[o0:o0 + och]
            Op = -(-len(bc) // OBLK) * OBLK
            if Op > len(bc):
                bp = np.empty((Op, self.K), np.float32)
                bp[:len(bc)] = bc
                bp[len(bc):] = bc[0]
            else:
                bp = bc
            tB = self._put_tile_fast(bp)
            if half_b2:
                b4 = bp.reshape(Op, self.NC, 2, self.W)
                b2h = (b4[:, :, 0, :] * b4[:, :, 0, :] + b4[:, :, 1, :] * b4[:, :, 1, :]).reshape(Op, self.K // 2)
                tB2 = self._put_tile_fast(np.ascontiguousarray(b2h, np.float32))
            else:
                tB2 = ttnn.multiply(tB, tB)
            out.append(dict(O=len(bc), B=tB, B2=tB2))
        return out

    def d2_multi2d(self, ref_key, mdls, eul, cls_counts, X, Y, initY, maxR2, pf,
                   xr, xi, w, tx, ty, pn, x, y, out=None, prior=None):
        """Batched multi-class 2D coarse diff2: float32 [R, sum(cls_counts)] or candidates when prior is set.

        Projects all K 2D classes into one [K * O_psi, K_chip] reference set once per iteration
        (cached in self.multi2d_cache, isolated from single-model self.models so fine passes never
        evict it), then scores all R particle-translation rows in one Resident.d2 call.
        """
        self.flush_pending()
        eul = np.asarray(eul, np.float32).reshape(-1, 9)
        O, R = len(eul), len(tx)
        if prior is None:
            out = np.empty((R, O), np.float32) if out is None else out
            if O == 0 or R == 0:
                return out
        elif O == 0 or R == 0:
            return (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32),
                    np.full(xr.shape[0], np.inf, np.float64))
        if self.free is None:
            self.free = self._dram_free()
        hifi4 = MULTI2D_HIFI4
        n, n2 = (self.nc, self.nc2) if prior is not None else (self.n, self.n2)
        rkey = (ref_key, n, n2, hifi4) if ref_key is not None else None
        ref_bytes = (2 * 4 * self.K) if hifi4 == 1 else (4 * self.K + 2 * n2 * self.Kp if hifi4 == 2 else 2 * (n + n2) * self.Kp)
        omax = max(OBLK, int(self.free * REF_FRAC) // ref_bytes // OBLK * OBLK)
        can_cache = rkey is not None and O <= omax
        saved = (self.refs, self.bal, self.ref_key)
        if can_cache:
            if self.multi2d_cache is not None and self.multi2d_cache[0] == rkey:
                refs, bal = self.multi2d_cache[1], self.multi2d_cache[2]
                pre = None
            else:
                assert mdls is not None, "multi2d cache miss without models"
                t0 = time.time()
                pre = self._d2_operands(xr, xi, w, tx, ty, pn, x, y, need_m=True, hifi4=hifi4, tight_rows=True)
                _, _, _, _, ops, A0, A20, _, _ = pre
                if ops is not None:
                    U0, V0, M0, A20 = ops[:4]
                    if M0 is None:
                        M0 = np.hypot(U0, V0)
                ma, ma2 = _amax(A0 if ops is None else M0, 0), _amax(A20, 0)
                ref_r, ref_i = project_2d_multi_host(mdls, eul, cls_counts, x, y, X, Y, initY, maxR2, pf)
                refs = self._pack_multi2d_refs(self._kchip(ref_r, ref_i), hifi4=hifi4)
                t0 = self._mark("proj_s", t0, (self.NC,), -(-O // OBLK))
                bal = self._balance(refs, ma, ma2, n, n2, hifi4=hifi4)
                self._mark("refdig_s", t0, (self.Kp,), -(-O // OBLK))
                self._drop_multi2d()
                self.multi2d_cache = (rkey, refs, bal)
            try:
                self.refs, self.bal, self.ref_key = refs, bal, rkey
                return self.d2(eul, xr, xi, w, tx, ty, pn, x, y, ref_key=ref_key, out=out, prior=prior, pre=pre, tight_rows=True)
            finally:
                self.refs, self.bal, self.ref_key = saved
        # Uncached / oversized fallback (O > omax or ref_key is None): stream in omax chunks.
        assert mdls is not None, "multi2d uncached path requires models"
        pre = self._d2_operands(xr, xi, w, tx, ty, pn, x, y, need_m=True, hifi4=hifi4, tight_rows=True)
        _, _, _, _, ops, A0, A20, _, _ = pre
        if ops is not None:
            U0, V0, M0, A20 = ops[:4]
            if M0 is None:
                M0 = np.hypot(U0, V0)
        ma, ma2 = _amax(A0 if ops is None else M0, 0), _amax(A20, 0)
        ref_r, ref_i = project_2d_multi_host(mdls, eul, cls_counts, x, y, X, Y, initY, maxR2, pf)
        B_all = self._kchip(ref_r, ref_i)
        tmp_key = "_multi2d_tmp"
        tmp_rkey = (tmp_key, self.n, self.n2, hifi4)
        try:
            for o0 in range(0, O, omax):
                o1 = min(O, o0 + omax)
                refs = self._pack_multi2d_refs(B_all[o0:o1], hifi4=hifi4)
                bal = self._balance(refs, ma, ma2, self.n, self.n2, hifi4=hifi4)
                try:
                    self.refs, self.bal, self.ref_key = refs, bal, tmp_rkey
                    self.d2(eul[o0:o1], xr, xi, w, tx, ty, pn, x, y, ref_key=tmp_key,
                            out=out[:, o0:o1], pre=pre if o0 == 0 else None, tight_rows=True)
                finally:
                    for r in refs:
                        for v in r.values():
                            if isinstance(v, ttnn.Tensor):
                                ttnn.deallocate(v)
        finally:
            self.refs, self.bal, self.ref_key = saved
        return out

    @staticmethod
    def _own_block(src, take, at, rows, mbx):
        """A program's image operand in the own form, balanced against its references: (A [rows, K] fp32, the
        balance exponents e [K], the row exponents ea [rows]). Rows `take` of src go to device rows `at`, the rest
        of the block is zero. A particle brings 9 translations to a block of 32 rows, so the maxima and the scaling
        run on the rows in use only: a zero row adds nothing to a column's maximum and its own exponent is 0."""
        U = src[take]
        ma = _amax(U, 0)
        ok = (ma > 0) & (mbx > 0)
        e = np.where(ok, np.round(0.5 * (np.log2(np.where(ok, mbx, 1)) - np.log2(np.where(ok, ma, 1)))), 0).astype(int)
        # a pixel no reference of the program reaches adds nothing, but would set its row's exponent: zero it
        U *= (np.ldexp(1.0, e) * (mbx > 0)).astype(np.float32)
        ea = np.zeros(rows, np.int32)
        ea[at] = _exp(_amax(U, 1))
        A = np.zeros((rows, src.shape[1]), np.float32)
        A[at] = U
        return A, e, ea

    def _get_g_rm_buf(self, n_pad, NC, pix_i32=None, dst_flat=None, P=0):
        """2-slot ping-pong prezeroed [n_pad, NC, 3, 1024] fp32 buffer (safe with OVERLAP ahead prep)."""
        bufs = getattr(self, "_g_rm_bufs", None)
        if bufs is None:
            bufs = [None, None]
            self._g_rm_bufs = bufs
            self._g_rm_slot = 0
        slot = self._g_rm_slot
        self._g_rm_slot = slot ^ 1
        entry = bufs[slot]
        if entry is not None:
            buf, e_NC, e_pix, e_dst, e_P = entry
            if e_NC == NC and buf.shape[0] >= n_pad and e_pix is pix_i32 and e_dst is dst_flat and e_P == P:
                return buf[:n_pad], True
        cap = max(n_pad, 40)
        buf = np.zeros((cap, NC, 3, 1024), dtype=np.float32)
        bufs[slot] = (buf, NC, pix_i32, dst_flat, P)
        return buf[:n_pad], True

    def _direct_operands(self, xr, xi, w):
        """g, g re X, g im X in linear tile-face order [N, NC, 3, 1024] for PAGE_KERN, else [N, NC, 32, 96]."""
        if PAGE_KERN:
            n_pad = -(-len(xr) // 8) * 8
            buf, prezeroed = self._get_g_rm_buf(n_pad, self.NC, P=xr.shape[1])
            fast = direct_operands_rm_fast(xr, xi, w, self.NC, n_pad=n_pad, out=buf, prezeroed=prezeroed)
            if fast is not None:
                return fast
        dk = (self.P, self.NC)
        dst = self._dst_plain.get(dk)
        if dst is None:
            dst = slot_to_dst_flat(np.arange(self.P, dtype=np.int32))
            self._dst_plain[dk] = dst
        fast = direct_operands_fast(xr, xi, w, self.NC, dst)
        if fast is not None:
            return fast
        g = np.sqrt(w.astype(np.float64))
        z = np.zeros((3, len(xr), self.NC * 1024), np.float32)
        z[:, :, :self.P] = g, g * xr, g * xi
        return z.reshape(3, len(xr), self.NC, 1024)[..., _FACE]

    def _direct_operands_lanes(self, xr, xi, w, pix_i32, dst_flat, NC):
        """Fused lane-layout scatter + _direct_operands (linear tile-face [N, NC, 3, 1024] for PAGE_KERN)."""
        if PAGE_KERN:
            n_pad = -(-len(xr) // 8) * 8
            buf, prezeroed = self._get_g_rm_buf(n_pad, NC, pix_i32=pix_i32, dst_flat=dst_flat)
            fast = direct_operands_rm_fast(xr, xi, w, NC, dst_rm=dst_flat, pix=pix_i32,
                                           n_pad=n_pad, out=buf, prezeroed=prezeroed)
            if fast is not None:
                return fast
        fast = direct_operands_fast(xr, xi, w, NC, dst_flat, pix=pix_i32)
        if fast is not None:
            return fast
        return None

    def _get_bal_layout(self, key, x, y):
        """Split P pixels evenly across the 2*NC half-chunks (0..511 reader, 512..1023 writer)
        so proj_rot dual-RISC-V trilinear gather is 50/50 balanced in every chunk."""
        bxy = self._bal_xy.get(key)
        if bxy is not None:
            return bxy
        P = len(x)
        NC = -(-P // 1024)
        nh = 2 * NC
        q, rem = divmod(P, nh)
        slots = []
        for h in range(nh):
            cnt = q + (1 if h < rem else 0)
            if cnt:
                slots.append(np.arange(h * 512, h * 512 + cnt, dtype=np.int32))
        slot = np.concatenate(slots)
        pix_i32 = np.arange(P, dtype=np.int32)
        dst_flat = slot_to_dst_rm(slot) if PAGE_KERN else slot_to_dst_flat(slot)
        ord_d = np.argsort(dst_flat, kind="stable")
        pix_i32 = np.ascontiguousarray(pix_i32[ord_d], dtype=np.int32)
        dst_flat = np.ascontiguousarray(dst_flat[ord_d], dtype=np.int32)
        bx_far = np.full(NC * 1024, FAR, np.float32); bx_far[slot] = x
        by_far = np.full(NC * 1024, FAR, np.float32); by_far[slot] = y
        bx = np.zeros(NC * 1024, np.float32); bx[slot] = x
        by = np.zeros(NC * 1024, np.float32); by[slot] = y
        bxy = (bx_far, by_far, bx, by, pix_i32, dst_flat, NC)
        self._bal_xy[key] = bxy
        return bxy

    def prep_own(self, pkey, xr, xi, w, x, y):
        if not (OWN_DIRECT and SHIFT) or pkey not in self.pixsets or self.pixsets[pkey][1] != len(x):
            return None
        if pkey in self._bal_xy and ("bal", pkey) in self.pixsets and self.phase.get(("bal", pkey)) is not None:
            _, _, _, _, pix_i32, dst_flat, NC = self._bal_xy[pkey]
            return self._direct_operands_lanes(xr, xi, w, pix_i32, dst_flat, NC)
        if self.phase.get(pkey) is None:
            return None
        with self._on(pkey):
            return self._direct_operands(xr, xi, w)

    def prep_own_shells(self, pkey, xr, xi, w, x, y, ires, shells):
        """_d2_own_direct's lane-laid host operands for a later fused-wavg fine call (OVERLAP)."""
        if (not (OWN_DIRECT and SHIFT) or pkey not in self._lane_xy
                or pkey not in self.pixsets or self.pixsets[pkey][1] != len(x)
                or ("lanes", pkey) not in self.pixsets or self.phase.get(("lanes", pkey)) is None):
            return None
        _, _, _, _, pix_i32, dst_flat, NC = self._lane_xy[pkey]
        return self._direct_operands_lanes(xr, xi, w, pix_i32, dst_flat, NC)

    def _d2_own_direct(self, eul, on, nt, r0, e0, xr, xi, w, tx, ty, pn, x, y, t0,
                       pre=None, shells=None, out_rows=None, out_d2=None, defer_rpc=None):
        """d2_own as one program for the whole batch: the core that projects an orientation also takes its squared
        differences.

        The expanded form needs two exact products because the norm and the cross term cancel to a part in 1e7.
        sum w |ref - S_t X|^2 itself is a sum of positive float32 terms: with g = sqrt(w) the core forms
        d = g ref - (g S_t X) per chunk and adds d_re^2 + d_im^2 into 1,024 lane sums per (orientation, translation).
        No projection, digit plane or product reaches DRAM. The program takes the particles' orientations as one
        list, each naming its particle, so a particle costs its own set and no padding to the largest of the batch.

        shells = (lane map on the chip, SP, S): the pixel set is a lane layout (_lane_layout) and the writer adds the
        lanes per shell. A particle then runs one more image, all zero, after its translations, and the call
        returns (out, rows): rows[i] float64 [on_i, nt_i + 1, S], the shell sums of sum w |ref - S_t X|^2 whose
        total is out[i], and in the last column those of sum w |ref|^2.
        """
        N = len(xr)
        eul = np.asarray(eul, np.float32).reshape(-1, 9)
        chip = SHIFT and self._turns_ok(x, y)   # the chip makes the translated pages (_direct_pages)
        if chip:
            G = self._direct_operands(xr, xi, w) if pre is None else pre
        else:
            A, G, _ = self._operands(xr, xi, np.sqrt(w.astype(np.float64)), tx, ty, pn, x, y, sel=np.arange(N))   # g S_t X [R, K], g [N, K]
            W = self.W
            A, G = A.reshape(-1, self.NC, 2, W), G.reshape(N, self.NC, 2, W)
        t0 = t1 = self._mark_host("host_s", t0) if (PIPE_FINE and not SUB) else self._mark("host_s", t0)
        out = None
        d2_filled = False
        ni = nt + (shells is not None)                  # images a particle runs: its translations, then the zero image
        rows = None
        rows_filled = False
        direct_d2 = (out_d2 is not None and (shells is not None or OWN_FOLD))
        direct_rows = (shells is not None and out_rows is not None)
        caller_direct_rows = direct_rows
        d2_off = np.concatenate([[0], np.cumsum(nt * on)]) if direct_d2 else None
        row_off = np.concatenate([[0], np.cumsum(on * ni * shells[2])]) if direct_rows else None
        c = self.c
        s0 = 0
        tG_cache = {}
        pending = None

        def _unpack_pass(arr, ids_p, n_oi_p, s0_p, NG_p, T_p, uff_p, ufast_p):
            nonlocal out, rows, d2_filled, rows_filled
            sh = None
            v = None
            if shells:      # uint64 sums are exact: a lane is under 2^53 units, 1,024 of them under 2^63
                u = np.ascontiguousarray(arr)
                assert u.itemsize == 4, "the writer's words are 32 bits"
                u32 = u.view(np.uint32).reshape(n_oi_p, NG_p * T_p, -1)
                v_fast = unpack_shells_fast(
                    u32, on[ids_p], ni[ids_p], NG_p * T_p, shells[1], shells[2],
                    rows_out=out_rows if direct_rows else None,
                    nt=nt[ids_p] if direct_d2 else None,
                    d2_out=out_d2 if direct_d2 else None,
                    s0=s0_p,
                    d2_off=d2_off[ids_p] if direct_d2 else None,
                    row_off=row_off[ids_p] if direct_rows else None,
                    f32=SHELL_F32,
                    bf16=SHELL_BF16,
                ) if (direct_rows or direct_d2) else None
                if v_fast is True:
                    d2_filled = True
                    if direct_rows:
                        rows_filled = True
                elif v_fast is not None:
                    v = v_fast
                    if direct_rows:
                        rows_filled = True
                elif SHELL_BF16:
                    assert not u32[:, :, -1].any(), "a lane sum outside the range of the chip's fold"
                    tot = (u32[:, :, -2].astype(np.uint64) << 32) | u32[:, :, -3].astype(np.uint64)
                    v = tot * 2.0 ** -40
                    u16 = u32.view(np.uint16)[:, :, :shells[2]]
                    sh = (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                elif SHELL_F32:
                    assert not u32[:, :, -1].any(), "a lane sum outside the range of the chip's fold"
                    tot = (u32[:, :, -2].astype(np.uint64) << 32) | u32[:, :, -3].astype(np.uint64)
                    v = tot * 2.0 ** -40
                    sh = u32[:, :, :shells[2]].view(np.float32).astype(np.float64)
                else:
                    assert not u32[:, :, -1].any(), "a lane sum outside the range of the chip's fold"
                    u64 = u32.view("<u8")   # (low, high) words: no pass over the 256 words an (orientation, image) brings
                    v, sh = u64.sum(-1) * 2.0 ** -40, u64[:, :, :shells[2]] * 2.0 ** -40
            elif uff_p or ufast_p:
                if uff_p and direct_d2 and unpack_fused_d2_fast(
                        arr, on[ids_p], nt[ids_p], d2_off[ids_p], s0_p, NG_p * T_p, out_d2):
                    d2_filled = True
                    v = None
                else:
                    if uff_p:
                        v = np.ascontiguousarray(arr)[:, :NG_p * T_p]
                    else:
                        v = np.ascontiguousarray(arr).reshape(-1)[:n_oi_p * NG_p * T_p].reshape(n_oi_p, NG_p * T_p)
                    if direct_d2:
                        if unpack_fused_d2_fast(v, on[ids_p], nt[ids_p], d2_off[ids_p], s0_p, NG_p * T_p, out_d2):
                            d2_filled = True
                            v = None
                        else:
                            off_p = 0
                            for i, doff in zip(ids_p, d2_off[ids_p]):
                                on_i, nt_i = int(on[i]), int(nt[i])
                                k = min(nt_i - s0_p, NG_p * T_p)
                                if k > 0:
                                    out_d2[doff:doff + nt_i * on_i].reshape(nt_i, on_i)[s0_p:s0_p + k] = v[off_p:off_p + on_i, :k].T
                                off_p += on_i
                            d2_filled = True
                            v = None
            elif OWN_FOLD:
                u = np.ascontiguousarray(arr)
                u32 = (u.view(np.uint32) if u.itemsize == 4 else u.astype(np.uint32)).reshape(n_oi_p, NG_p, 64)
                if direct_d2 and unpack_fold_fast(u32, on[ids_p], nt[ids_p], NG_p, T_p, out_d2, s0=s0_p, d2_off=d2_off[ids_p]):
                    d2_filled = True
                else:
                    u64 = u32.astype(np.int64)
                    assert not u64[:, :, 63].any(), "a lane sum outside the range of the chip's fold"
                    v = ((u64[:, :, 1:2 * T_p:2] * 4294967296.0 + u64[:, :, 0:2 * T_p:2]) * 2.0 ** -40).reshape(n_oi_p, NG_p * T_p)
            else:
                v = np.asarray(arr, dtype=np.float64).reshape(n_oi_p, NG_p * T_p, 1024).sum(-1)
            if v is not None:
                if out is None:
                    out = [np.empty((nt[i], on[i]), np.float32) for i in range(N)]
                for i, vi in zip(ids_p, np.split(v, np.cumsum(on[ids_p])[:-1])):          # [on_i, NG T] each
                    k = min(int(nt[i]) - s0_p, NG_p * T_p)
                    if k > 0:
                        out[i][s0_p:s0_p + k] = vi[:, :k].T
            if sh is not None:
                if rows is None:
                    rows = [np.empty((on[i], ni[i], shells[2])) for i in range(N)]
                for i, si in zip(ids_p, np.split(sh, np.cumsum(on[ids_p])[:-1])):
                    k = min(int(ni[i]) - s0_p, NG_p * T_p)
                    rows[i][:, s0_p:s0_p + k] = si[:, :k]

        try:
            while s0 < ni.max():                            # images s0 .. s0 + NG T of the particles that have them
                sel = np.flatnonzero(ni > s0)
                T = min(int(ni[sel].max()) - s0, T_MAX)
                # chip pages: one program takes the page groups that at least half of its orientations still need, so
                # an orientation is projected once for them; a few particles with many more translations go on alone
                need = -(-(ni[sel] - s0) // T_MAX)
                NG = max(g for g in range(1, GROUPS + 1) if 2 * on[sel][need >= g].sum() >= on[sel].sum()) if chip else 1
                T = T_MAX if NG > 1 else T
                T_page = T if (PAGE_KERN and NG == 1) else (T_MAX if chip else T)
                page = self.NC * (2 * T_page + 1) * 4096 * NG             # a particle's image tiles
                qmax = max(1, min(self.free // (16 if chip else 2),
                                  (1 << 30) if PAGE_KERN else (1 << 28)) // page)     # PAGE_KERN: single output tensor
                if not direct_d2 and out is None:
                    out = [np.empty((nt[i], on[i]), np.float32) for i in range(N)]
                if shells is not None and not direct_rows and rows is None:
                    _row_off_loc = np.concatenate([[0], np.cumsum(on * ni * shells[2])])
                    _rows_flat = np.empty(int(_row_off_loc[-1]), np.float64)
                    rows = [_rows_flat[_row_off_loc[i]:_row_off_loc[i + 1]].reshape(on[i], ni[i], shells[2]) for i in range(N)]
                    out_rows = _rows_flat
                    row_off = _row_off_loc
                    direct_rows = True
                for p0 in range(0, len(sel), qmax):
                    ids = sel[p0:p0 + qmax]
                    if len(ids) == N and ids[0] == 0 and ids[-1] == N - 1:
                        n_oi = len(eul)
                        e_src = eul
                        on_sel = on
                    elif len(ids) > 0 and int(ids[-1]) - int(ids[0]) == len(ids) - 1:
                        i0, i1 = int(ids[0]), int(ids[-1]) + 1
                        e_src = eul[int(e0[i0]):int(e0[i1])]
                        n_oi = len(e_src)
                        on_sel = on[i0:i1]
                    else:
                        oi = np.concatenate([np.arange(e0[i], e0[i + 1]) for i in ids])
                        n_oi = len(oi)
                        e_src = eul[oi]
                        on_sel = on[ids]
                    rbuf = getattr(self, "_rot_buf", None)
                    if rbuf is None or rbuf.shape[0] < n_oi:
                        rbuf = np.empty((max(n_oi, 4096), 8), np.float32)
                        self._rot_buf = rbuf
                    rot = rbuf[:n_oi]
                    is_2d = bool((getattr(self, "geom", None) or {}).get("is_2d"))
                    if not pack_rot_fast(e_src, on_sel, self.pf, is_2d, rot):
                        pf = np.float32(self.pf)
                        np.multiply(e_src[:, 0], pf, out=rot[:, 0])
                        np.multiply(e_src[:, 1], pf, out=rot[:, 1])
                        np.multiply(e_src[:, 3], pf, out=rot[:, 2])
                        np.multiply(e_src[:, 4], pf, out=rot[:, 3])
                        if is_2d:
                            rot[:, 4:6] = 0.0
                        else:
                            np.multiply(e_src[:, 6], pf, out=rot[:, 4])
                            np.multiply(e_src[:, 7], pf, out=rot[:, 5])
                        rot[:, 6] = np.repeat(np.arange(len(ids), dtype=np.float32), on_sel)
                        rot[:, 7] = 0.0
                    if not chip:
                        img = np.zeros((len(ids), self.NC, 2 * T + 1, 1024), np.float32)
                        for j, i in enumerate(ids):
                            img[j, :, 0, :W] = G[i, :, 0]
                            a = A[r0[i] + s0:min(r0[i] + s0 + T, r0[i + 1])]              # [<= T, NC, 2, W]
                            img[j, :, 1:1 + 2 * len(a), :W] = a.transpose(1, 0, 2, 3).reshape(self.NC, 2 * len(a), W)
                    t0 = self._mark_host("host_s", t0) if (PIPE_FINE and not SUB) else self._mark("host_s", t0)
                    t_rot = self._put(rot, ttnn.ROW_MAJOR_LAYOUT)
                    n = min(-(-len(ids) // 8) * 8, qmax)
                    zero = shells is not None
                    keep_tG = (s0 + NG * T_MAX < ni.max()) or (not WIDE and NG > 1)
                    t_img = ([self._direct_pages(G, n, ids, r0, s0, tx, ty, x, y, NG, zero, T_req=T,
                                                 tG_cache=tG_cache, keep_tG=keep_tG)] if chip and WIDE else
                             [self._direct_pages(G, n, ids, r0, s0 + g * T_MAX, tx, ty, x, y, zero=zero,
                                                 tG_cache=tG_cache, keep_tG=keep_tG) for g in range(NG)] if chip
                             else [self._put(img.reshape(-1, 1024), ttnn.ROW_MAJOR_LAYOUT)])
                    # the image upload, where the digit path books its image digits; the chip's part of a page build is
                    # slept through like the other phases instead of spun through
                    W_eff = NG * (T if (PAGE_KERN and NG == 1) else T_MAX)
                    if PIPE_FINE and not SUB:
                        t0 = self._mark_host("imgdig_s", t0)
                    else:
                        t0 = self._mark("imgdig_s", t0, ("pages", self.pkey, n, W_eff, zero) if chip else None)
                    p_ni = np.minimum(np.maximum(ni[ids] - s0, 1), NG * T) if (direct_d2 or shells is None) else None
                    use_fused_fold = (
                        shells is None and OWN_FOLD and FAST_FOLD
                        and proj_rot is _proj_lerp.proj_rot
                    )
                    use_fast_fold = False
                    t_proj_cur = t0
                    use_blk16 = (
                        PROJ_BLK16 and self.tab_blk is not None
                        and not self.geom.get("is_2d")
                        and self.geom["X"] >= 100
                        and self.NC >= 8
                        and proj_rot is _proj_lerp.proj_rot
                    )
                    if use_blk16:
                        tb, bx, by = self.tab_blk
                        D = proj_rot_blk16(tb, bx, by, self.pix, t_rot, self.geom, img=t_img, T=T,
                                           fold=False if use_fused_fold else bool(OWN_FOLD), groups=NG,
                                           half=chip and HALF, shells=None if use_fused_fold else (shells and shells[:2]),
                                           part_counts=on[ids], part_ni=p_ni, shell_f32=SHELL_F32,
                                           shell_bf16=SHELL_BF16, fused_fold=use_fused_fold)
                    elif use_fused_fold:
                        D = proj_rot(self._ensure_tab(), self.pix, t_rot, self.geom, img=t_img, T=T,
                                     fold=False, groups=NG, half=chip and HALF, shells=None,
                                     part_counts=on[ids], part_ni=p_ni, shell_f32=SHELL_F32,
                                     shell_bf16=SHELL_BF16, fused_fold=True)
                    else:
                        D = proj_rot(self._ensure_tab(), self.pix, t_rot, self.geom, img=t_img, T=T,
                                     fold=bool(OWN_FOLD), groups=NG,
                                     half=chip and HALF, shells=shells and shells[:2], part_counts=on[ids], part_ni=p_ni,
                                     shell_f32=SHELL_F32, shell_bf16=SHELL_BF16)
                    proj_key = ("own_direct", T, NG, self.NC, shells is not None, use_blk16, getattr(proj_rot_blk16 if use_blk16 else proj_rot, "last_variant", None))
                    ncores = getattr(self, "_ncores", 0)
                    if not ncores:
                        if self.dev is not None and hasattr(self.dev, "compute_with_storage_grid_size"):
                            g = self.dev.compute_with_storage_grid_size()
                            ncores = max(1, int(g.x) * int(g.y))
                        else:
                            ncores = 110
                        self._ncores = ncores
                    per_core = max(1, -(-n_oi // ncores))
                    if getattr(self, "_pending_rpc", None) is not None:
                        t_after_p = self.flush_pending()
                        if t_after_p is not None:
                            t_proj_cur = max(t_proj_cur, t_after_p)
                    if pending is not None:
                        (d2h_p, ids_p, n_oi_p, s0_p, NG_p, T_p, uff_p, ufast_p,
                         t_rot_p, t_img_p, t_proj_p, pkey_p, per_core_p) = pending
                        pending = None
                        arr_p = self._d2h_finish_sleep(d2h_p, t_proj_p, ("proj_s",) + pkey_p, per_core_p)
                        t_after_p = time.time()
                        c["proj_s"] += t_after_p - t_proj_p
                        for t in (t_rot_p, *t_img_p):
                            ttnn.deallocate(t)
                        _unpack_pass(arr_p, ids_p, n_oi_p, s0_p, NG_p, T_p, uff_p, ufast_p)
                        t_read_end = time.time()
                        c["read_s"] += t_read_end - t_after_p
                        t_proj_cur = max(t_proj_cur, t_after_p)
                    has_more = (p0 + qmax < len(sel)) or (s0 + NG * T_MAX < ni.max())
                    if has_more and self.multi_cq and PIPE_FINE and not SUB and self.dev is not None:
                        d2h_item = self._d2h_enqueue(D)
                        pending = (d2h_item, ids, n_oi, s0, NG, T, use_fused_fold, use_fast_fold,
                                   t_rot, t_img, t_proj_cur, proj_key, per_core)
                        t0 = time.time()
                    elif (not has_more and defer_rpc is not None and PIPE_RPC and self.multi_cq
                          and PIPE_FINE and not SUB and self.dev is not None
                          and direct_d2 and (shells is None or caller_direct_rows)
                          and defer_rpc[0]()):
                        d2h_item = self._d2h_enqueue(D)
                        tG_keep = tG_cache
                        tG_cache = {}
                        self._pending_rpc = (
                            d2h_item, ids, n_oi, s0, NG, T, use_fused_fold, use_fast_fold,
                            t_rot, t_img, t_proj_cur, proj_key, per_core,
                            tG_keep, _unpack_pass, t1, len(pn), defer_rpc[1],
                        )
                        c["rows_padded"] += len(sel) * NG * T
                        return DEFERRED_RPC
                    else:
                        t0 = self._mark("proj_s", t_proj_cur, proj_key, per_core)
                        arr = ttnn.to_torch(D).numpy()
                        _unpack_pass(arr, ids, n_oi, s0, NG, T, use_fused_fold, use_fast_fold)
                        for t in (D, t_rot, *t_img):
                            ttnn.deallocate(t)
                        t0 = self._mark_host("read_s", t0) if (PIPE_FINE and not SUB) else self._mark("read_s", t0)
                c["rows_padded"] += len(sel) * NG * T
                s0 += NG * T_MAX
        finally:
            if pending is not None:
                d2h_p, _, _, _, _, _, _, _, t_rot_p, t_img_p, _, _, _ = pending
                _, ev1_p, dev_t_p = d2h_p
                if ev1_p is not None:
                    ttnn.event_synchronize(ev1_p)
                ttnn.deallocate(dev_t_p)
                for t in (t_rot_p, *t_img_p):
                    ttnn.deallocate(t)
                pending = None
            if tG_cache:
                _free(*tG_cache.values())
                tG_cache.clear()
        c["dev_s"] += time.time() - t1
        c["batches"], c["rows"] = c["batches"] + 1, c["rows"] + len(pn)
        res_out = None if d2_filled else out
        return (res_out, None if (rows_filled and caller_direct_rows) else rows) if shells else res_out

    @staticmethod
    def wavg_rows(rows, w, half_minv, x2):
        """RELION's wavg shell sums (parts, XA, AA) of a particle from its d2_own rows [O, T + 1, S]: w float64 [O, T]
        the normalised weights (0 where not significant), half_minv [S] = Minvsigma2 / 2 of a shell (the weight the
        rows carry; not 0), x2 [S] = sum_ot w sum |X|^2 over the shell. Float64 throughout."""
        o = np.flatnonzero(w.any(1))
        parts = np.einsum("ot,ots->s", w[o], rows[o, :-1]) / half_minv
        AA = w[o].sum(1) @ rows[o, -1] / half_minv
        return parts, (AA + x2 - parts) / 2, AA

    def _lane_layout(self, key, ires, shells, x=None, y=None):
        """The pixels of the shells laid out one shell per run of lanes: (pix, slot, NC, fold). Pixel pix[j] sits at
        slot[j] = chunk * 1024 + lane of NC chunks, a lane holds pixels of one shell, fold [1024, shells] says which.
        When x, y are provided, each shell is ordered by polar angle and split into NC contiguous angular wedges so
        every 1024-pixel chunk is a compact 2D pie slice with high 3D block-cache locality."""
        if key not in self.lanes:
            pix = np.flatnonzero(ires > -1)
            if x is not None and y is not None:
                pix = pix[np.lexsort((np.arctan2(y[pix], x[pix]), ires[pix]))]
            else:
                pix = pix[np.argsort(ires[pix], kind="stable")]
            first = np.flatnonzero(np.r_[True, ires[pix][1:] != ires[pix][:-1]])
            count = np.diff(np.r_[first, len(pix)])
            NC = next(n for n in range(-(-len(pix) // 1024), 4096) if (-(-count // n)).sum() <= 1024)
            k = np.arange(len(pix)) - np.repeat(first, count)
            lane0 = np.repeat(np.cumsum(np.r_[0, (-(-count // NC))[:-1]]), count)
            if x is not None and y is not None:
                cnt = np.repeat(count, count)
                q, r = cnt // NC, cnt % NC
                cut = r * (q + 1)
                hi = k < cut
                chunk = np.where(hi, k // np.maximum(q + 1, 1), r + (k - cut) // np.maximum(q, 1))
                sub = np.where(hi, k % np.maximum(q + 1, 1), (k - cut) % np.maximum(q, 1))
                lane = lane0 + sub
            else:
                chunk = k % NC
                lane = lane0 + k // NC
            fold = np.zeros((1024, shells))
            fold[lane, ires[pix]] = 1
            self.lanes[key] = (pix, chunk * 1024 + lane, NC, fold)
        return self.lanes[key]

    def wavg_shells(self, key, x, y, ires, shells, eul, on, w, xr, xi, g, tx, ty):
        """RELION's wavg sums folded into resolution shells, which is all it keeps of them: per particle
        (parts, XA, AA), float64 [shells] each. NOT yet run on a chip.

        x, y [P] the image's pixel coordinates and ires [P] each pixel's shell (-1: in none), named by key; eul
        [sum(on), 9] the particles' significant orientations in particle order; w a list of float64 [on_i, T_i], the
        normalised weights of orientation x translation (0 where not significant); xr, xi [N, P] the masked image,
        g [N, P] what multiplies the projection (the CTF, or the particle's scale); tx, ty lists of [T_i].

        The direct squared-difference program does the work. Its output row (orientation, translation) is 1,024
        lane sums over the chunks, so the pixels are laid out with one shell per run of lanes and a lane sum is a
        piece of a shell sum. With one zero image after the translations:
            parts = sum_ot w lanes(o, t)    AA = sum_o (sum_t w) lanes(o, zero)    XA = (AA + X2 - parts) / 2
        X2 = sum_ot w sum |X|^2 is the host's. Lane sums are float32 on the core; everything after is float64."""
        N = len(xr)
        pix, slot, NC, fold = self._lane_layout(key, ires, shells, x, y)
        if ("shells", key) not in self.pixsets:
            pxy = np.full((2, NC * 1024), FAR, np.float32)
            pxy[0, slot], pxy[1, slot] = x[pix], y[pix]
            t = self._put(pxy.reshape(2, NC, 1024).transpose(1, 0, 2).reshape(2 * NC, 1024), ttnn.ROW_MAJOR_LAYOUT)
            self.pixsets[("shells", key)] = (t, len(pix), NC)
        t_pix = self.pixsets[("shells", key)][0]
        eul = np.asarray(eul, np.float32).reshape(-1, 9)
        e0 = np.r_[0, np.cumsum(on)]
        nt = np.array([len(t) + 1 for t in tx])             # the particle's translations and the zero image
        Xr, Xi = np.asarray(xr, np.float64)[:, pix], np.asarray(xi, np.float64)[:, pix]
        (xu, xj), (yu, yj) = (np.unique(a[pix].astype(np.float64), return_inverse=True) for a in (x, y))
        # the image and its coordinates in lane order, once per call: a translated image is then written where it
        # goes (the empty slots hold 0, so their coordinate is anyone's)
        Xc, xs, ys = np.zeros((N, NC * 1024), np.complex128), np.zeros(NC * 1024, np.intp), np.zeros(NC * 1024, np.intp)
        Xc[:, slot], xs[slot], ys[slot] = Xr + 1j * Xi, xj, yj
        # per particle two lane vectors, weighted on the host in float64: sum_ot w lanes(o, t) and sum_o sw_o lanes(o, zero)
        Lp, La = np.zeros((N, 1024)), np.zeros((N, 1024))
        ph = self.wavg_phase = [0.0] * 4                    # seconds of this call: image build, upload, kernel + read, fold
        tp = time.time()
        # a program runs every orientation it is given against T images, so the particles go by their own image
        # count: none is padded to the longest of the request
        for s0 in range(0, int(nt.max()), T_MAX):
            left = np.minimum(nt - s0, T_MAX)
            for T in np.unique(left[left > 0]):
                sel = np.flatnonzero(left == T)
                qmax = max(1, min(self.free // 2, 1 << 28) // (NC * (2 * T + 1) * 4096))
                for p0 in range(0, len(sel), qmax):
                    ids = sel[p0:p0 + qmax]
                    oi = np.concatenate([np.arange(e0[i], e0[i + 1]) for i in ids])
                    rot = np.zeros((len(oi), 8), np.float32)
                    rot[:, :6] = self._rot6(eul[oi])
                    rot[:, 6] = np.repeat(np.arange(len(ids)), on[ids])
                    flat = np.zeros((len(ids), 2 * T + 1, NC * 1024), np.float32)       # per particle: g, then re, im per image
                    for j, i in enumerate(ids):
                        flat[j, 0, slot] = g[i][pix]
                        n = min(s0 + T, nt[i] - 1) - s0                                  # the zero image stays zero
                        if n > 0:                    # S_t X = e^{i (tx x + ty y)} X, the sines per distinct coordinate as in _operands
                            z = (np.exp(1j * np.asarray(tx[i][s0:s0 + n], np.float64)[:, None] * xu)[:, xs]
                                 * np.exp(1j * np.asarray(ty[i][s0:s0 + n], np.float64)[:, None] * yu)[:, ys] * Xc[i])
                            flat[j, 1:1 + 2 * n:2], flat[j, 2:2 + 2 * n:2] = z.real, z.imag
                    img = flat.reshape(len(ids), 2 * T + 1, NC, 1024).transpose(0, 2, 1, 3)
                    ph[0], tp = ph[0] + time.time() - tp, time.time()
                    t_rot = self._put(rot, ttnn.ROW_MAJOR_LAYOUT)
                    t_img = self._put(img.reshape(-1, 1024), ttnn.ROW_MAJOR_LAYOUT)
                    ph[1], tp = ph[1] + time.time() - tp, time.time()
                    D = proj_rot(self._ensure_tab(), t_pix, t_rot, self.geom, img=t_img, T=T)
                    v = ttnn.to_torch(D).numpy().reshape(len(oi), T, 1024)
                    for t in (D, t_img, t_rot):
                        ttnn.deallocate(t)
                    ph[2], tp = ph[2] + time.time() - tp, time.time()
                    for i, vi in zip(ids, np.split(v, np.cumsum(on[ids])[:-1])):
                        n = min(int(nt[i]) - s0, T)                                      # this group's images of the particle
                        last = s0 + n == nt[i]                                           # its last one is the zero image
                        k = n - 1 if last else n
                        if k > 0:
                            Lp[i] += np.einsum("ot,otl->l", w[i][:, s0:s0 + k], vi[:, :k].astype(np.float64))
                        if last:
                            La[i] += w[i].sum(1) @ vi[:, n - 1].astype(np.float64)
                    ph[3], tp = ph[3] + time.time() - tp, time.time()
        shell = ires[pix]
        out = []
        for i in range(N):
            parts, AA = Lp[i] @ fold, La[i] @ fold
            X2 = np.bincount(shell, Xr[i] * Xr[i] + Xi[i] * Xi[i], shells) * w[i].sum()
            out.append((parts, (AA + X2 - parts) / 2, AA))
        return out

    def _own_window_cut(self, blocks, lo, lt, on, nt, window):
        """Candidate window over per-particle d2_own blocks [nt_i, on_i]: (rr, oo, dl, best)."""
        fast = own_window_cut_fast(blocks, lo, lt, on, nt, window)
        if fast is not None:
            self.c["cand"] = self.c.get("cand", 0) + len(fast[0])
            return fast
        lo64 = np.asarray(lo, np.float64)
        lt64 = np.asarray(lt, np.float64)
        r0, e0 = 0, 0
        rrs, oos, dls, bests = [], [], [], np.empty(len(blocks), np.float64)
        for i, blk in enumerate(blocks):
            nt_i, on_i = int(nt[i]), int(on[i])
            e = blk.astype(np.float64) + lo64[e0:e0 + on_i][None, :] + lt64[r0:r0 + nt_i][:, None]
            b = float(e.min())
            assert np.isfinite(b), ("a particle's window missed its own best sample: i=%d nt=%d on=%d blk_finite=%d/%d "
                                    "lo_finite=%d lo_minmax=%s lt_finite=%d lt_minmax=%s" % (
                                        i, nt_i, on_i, np.isfinite(blk).sum(), blk.size,
                                        np.isfinite(lo64[e0:e0 + on_i]).sum(), (lo64[e0:e0 + on_i].min(), lo64[e0:e0 + on_i].max()) if on_i else None,
                                        np.isfinite(lt64[r0:r0 + nt_i]).sum(), (lt64[r0:r0 + nt_i].min(), lt64[r0:r0 + nt_i].max()) if nt_i else None))
            bests[i] = b
            dl = e - b
            r, o = np.nonzero(dl < window)
            rrs.append(r.astype(np.int32) + np.int32(r0))
            oos.append(o.astype(np.int32))
            dls.append(dl[r, o].astype(np.float32))
            r0 += nt_i
            e0 += on_i
        rr = np.concatenate(rrs) if rrs else np.empty(0, np.int32)
        oo = np.concatenate(oos) if oos else np.empty(0, np.int32)
        dl = np.concatenate(dls) if dls else np.empty(0, np.float32)
        self.c["cand"] = self.c.get("cand", 0) + len(rr)
        return rr, oo, dl, bests

    def d2_own(self, eul, on, xr, xi, w, tx, ty, pn, x, y, ires=None, shells=0, pre=None, out_rows=None, out_d2=None, prior=None, defer_rpc=None):
        """Every particle against its own orientations: a list of float32 [T_i, on_i]. eul [sum(on), 9] in particle
        order, on [N] the particles' set sizes; xr, xi, w, tx, ty, pn as in d2.

        d2 scores every row of a batch against every orientation the call brings, so a batch of N particles with
        their own sets (a local search, the last iteration) pays N times the products it needs. Here a particle is
        one small product of its own, [T pad 32, K] by [K, on pad 32], and q of them run as one program. Per
        particle the image digits, the reference digits and the product are those of its own rows only. The two
        exact sums come back as (hi, lo) for the particle's rows alone and are added in float64 on the host.

        ires [P] (each pixel's shell, -1: in none; w must be 0 there) with the direct program: the same sums by
        shell as well, (out, rows) as _d2_own_direct says. RELION's wavg sums follow from the rows (wavg_rows), so
        the particle needs no second pass over its significant orientations.
        """
        N, t0 = len(xr), time.time()
        on = np.asarray(on, np.int64)
        nt = np.bincount(pn, minlength=N)
        r0 = np.concatenate([[0], np.cumsum(nt)])
        e0 = np.concatenate([[0], np.cumsum(on)])
        assert (np.diff(pn) >= 0).all() and nt.min() > 0 and on.min() > 0
        if OWN_DIRECT and ires is not None:
            key = self.pkey
            pix, slot, NC, fold = self._lane_layout(key, ires, shells, x, y)

            def lay(a, fill=0):                 # [.., P] in pixel order -> [.., NC 1024] in lane order
                b = np.full(a.shape[:-1] + (NC * 1024,), fill, a.dtype)
                b[..., slot] = a[..., pix]
                return b

            lxy = self._lane_xy.get(key)
            if lxy is None:
                pix_i32 = pix.astype(np.int32)
                dst_flat = slot_to_dst_rm(slot) if PAGE_KERN else slot_to_dst_flat(slot)
                ord_d = np.argsort(dst_flat, kind="stable")
                pix_i32 = np.ascontiguousarray(pix_i32[ord_d], dtype=np.int32)
                dst_flat = np.ascontiguousarray(dst_flat[ord_d], dtype=np.int32)
                lxy = (lay(x, FAR), lay(y, FAR), lay(x), lay(y), pix_i32, dst_flat, NC)
                self._lane_xy[key] = lxy
            lx_far, ly_far, lx, ly, pix_i32, dst_flat, _ = lxy
            self.set_pixels(("lanes", key), lx_far, ly_far)
            if ("map", key) not in self.pixsets:
                m = ttnn.from_torch(torch.from_numpy(fold.argmax(1).astype(np.int32)[None]), dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                sp = (-(-((shells + 1) // 2 + 3) // 4) * 4 if SHELL_BF16 else
                      -(-(shells + 3) // 4) * 4 if SHELL_F32 else -(-(shells + 1) // 8) * 8)
                self.pixsets[("map", key)] = (m, shells, sp)
            m, _, SP = self.pixsets[("map", key)]
            try:
                if pre is None and SHIFT and self._turns_ok(lx, ly):
                    pre = self._direct_operands_lanes(xr, xi, w, pix_i32, dst_flat, NC)
                if pre is not None:
                    return self._d2_own_direct(eul, on, nt, r0, e0, xr, xi, w, tx, ty, pn, lx, ly, t0,
                                               pre=pre, shells=(m, SP, shells), out_rows=out_rows, out_d2=out_d2,
                                               defer_rpc=defer_rpc)
                if xr.dtype == np.uint16:
                    xr = (xr.astype(np.uint32) << 16).view(np.float32)
                    xi = (xi.astype(np.uint32) << 16).view(np.float32)
                    w = (w.astype(np.uint32) << 16).view(np.float32)
                elif xr.dtype == np.float16:
                    xr = xr.astype(np.float32)
                    xi = xi.astype(np.float32)
                return self._d2_own_direct(eul, on, nt, r0, e0, lay(xr), lay(xi), lay(w), tx, ty, pn, lx, ly, t0,
                                           shells=(m, SP, shells), out_rows=out_rows, out_d2=out_d2,
                                           defer_rpc=defer_rpc)
            finally:
                self.set_pixels(key, None, None)
        if OWN_DIRECT:
            d2_target, defer_use, cut = out_d2, defer_rpc, None
            if prior is not None:
                # The candidate window needs the whole batch. The blocks land in a buffer of this call, so the pass can
                # be left pending (PIPE_RPC, OWN_FOLD writes it there) and the window cut when its readback is done.
                d2_target = defer_use = None
                if defer_rpc is not None and OWN_FOLD:
                    d2_target = np.empty(int((nt * on).sum()), np.float32)
                    ends = np.cumsum(nt * on)
                    blocks = [b.reshape(int(t), int(o)) for b, t, o in zip(np.split(d2_target, ends[:-1]), nt, on)]
                    cut = lambda: self._own_window_cut(blocks, prior[0], prior[1], on, nt, prior[2])  # noqa: E731
                    defer_use = (defer_rpc[0], lambda: defer_rpc[1](cut()))
            if self.dev is not None and self.P < self.NC * 1024 - 64 and int(os.environ.get("TT_RELION_BAL", "1")):
                key = self.pkey
                bx_far, by_far, bx, by, pix_i32, dst_flat, NC = self._get_bal_layout(key, x, y)
                self.set_pixels(("bal", key), bx_far, by_far)
                try:
                    if pre is None and SHIFT and self._turns_ok(bx, by):
                        pre = self._direct_operands_lanes(xr, xi, w, pix_i32, dst_flat, NC)
                    got = self._d2_own_direct(eul, on, nt, r0, e0, xr, xi, w, tx, ty, pn, bx, by, t0, pre=pre, out_d2=d2_target, defer_rpc=defer_use)
                finally:
                    self.set_pixels(key, x, y)
            else:
                got = self._d2_own_direct(eul, on, nt, r0, e0, xr, xi, w, tx, ty, pn, x, y, t0, pre=pre, out_d2=d2_target, defer_rpc=defer_use)
            if prior is None or got is DEFERRED_RPC:
                return got
            return cut() if got is None else self._own_window_cut(got, prior[0], prior[1], on, nt, prior[2])
        self.flush_pending()
        R1 = -(-int(nt.max()) // 32) * 32
        assert R1 <= RBLK, "more translations per particle than a row block holds"
        On = -(-int(on.max()) // 32) * 32
        On = On if On <= OBLK else -(-On // OBLK) * OBLK       # one column block, or whole ones
        # particles per program: the digit planes of both products get a third of what the table left (as in d2),
        # and a projection call takes OCH orientations. A power of two, so a rank compiles few shapes.
        qmax = max(1, min(self.free // 3 // (2 * (self.n + self.n2) * self.Kp), OCH) // On)
        qmax = min(32, 1 << (qmax.bit_length() - 1))            # 32: the norm rows of a program share one row block
        eul = np.asarray(eul, np.float32).reshape(-1, 9)
        A0, A20, nx = self._operands(xr, xi, w, tx, ty, pn, x, y, sel=np.arange(N))     # [R, K], [N, K], [N]
        t0 = t1 = self._mark("host_s", t0)
        out = []
        for p0 in range(0, N, qmax):
            m = min(qmax, N - p0)
            q = 1 << (m - 1).bit_length()       # the last program of a call is padded with its first particle
            idx = np.concatenate([np.arange(p0, p0 + m), np.full(q - m, p0)])
            rot = np.zeros((q, On, 8), np.float32)
            for j, i in enumerate(idx):
                e = eul[e0[i]:e0[i + 1]]
                rot[j, :len(e), :6] = self._rot6(e)
                rot[j, len(e):] = rot[j, 0]     # pad with one of its own, so the maxima are the set's
            t_rot = self._put(rot.reshape(q * On, 8), ttnn.ROW_MAJOR_LAYOUT)
            B = self._kref(proj_rot(self._ensure_tab(), self.pix, t_rot, self.geom), q * On)
            ttnn.deallocate(t_rot)
            B2 = ttnn.multiply(B, B)
            t0 = self._mark("proj_s", t0, ("own", q, On, self.NC))
            mb = self._colmax(B)                # the K-diagonal balance of d2, per program
            t0 = self._mark("refdig_s", t0, ("own_m", q, On, self.Kp))     # the read waits for the projection: not host time
            res = []
            # the cross term: a block of R1 rows per particle against its own columns, q blocks to one program.
            # The norm term has one row per particle: all q rows share one 32-row block against every column of the
            # program (the product d2 runs), and a particle reads its row at its own columns.
            for X, mbx, norm, n in ((B, mb, False, self.n), (B2, mb * mb, True, self.n2)):
                rr, nq = (32, 1) if norm else (R1, q)
                if norm:
                    take, at = idx, np.arange(q)
                else:                           # a particle's rows lead its block
                    take = np.concatenate([np.arange(r0[i], r0[i + 1]) for i in idx])
                    at = np.concatenate([j * rr + np.arange(nt[i]) for j, i in enumerate(idx)])
                A, e, ea = self._own_block(A20 if norm else A0, take, at, nq * rr, mbx)
                t0 = self._mark("host_s", t0)
                ts = self._put(np.ldexp(1.0, -e).reshape(1, -1))
                Xb = ttnn.multiply(X, ts)
                eb = _exp(self._rowmax(Xb))
                Bd = self._digits(Xb, eb, q * On, n)                # [n, q On, Kp]
                for t in (ts, Xb, X):
                    ttnn.deallocate(t)
                t0 = self._mark("refdig_s", t0, ("own_d", norm, q, On, self.Kp))
                tA = self._put(A)
                Ad = self._digits(tA, ea, nq * rr, n)               # [n, nq rr, Kp]
                ttnn.deallocate(tA)
                t0 = self._mark("imgdig_s", t0, ("own", norm, nq, rr, self.Kp))
                assert int(ea.min()) + int(eb.min()) - 2 * n > -126 and int(ea.max()) + int(eb.max()) < 127
                t_ea, t_eb = self._ti(ea, nq * rr), self._ti(eb, q * On)
                if norm:
                    S = oz_fused(Ad, Bd, n, rb=1, nb=_nb(q * On // 32, OBLK // 32 if q * On % OBLK == 0 else On // 32), bt=True)
                    hi, lo = oz_combine(S, t_ea, t_eb, n)
                else:
                    S = oz_fused(ttnn.reshape(Ad, (n * q, rr, self.Kp)), ttnn.reshape(Bd, (n * q, On, self.Kp)), n,
                                 rb=rr // 32, nb=_nb(On // 32, min(On, OBLK) // 32), bt=True, q=q, adm=True, bdm=True)
                    hi, lo = oz_combine(S, t_ea, t_eb, n, q=q)
                for t in (S, Ad, Bd):
                    if t.is_allocated():
                        ttnn.deallocate(t)
                t0 = self._mark("prod_s", t0, (norm, q, rr, On, self.Kp))
                keep = q if norm else int(nt[idx].max())            # only the rows in use come back
                got = 0.0
                for v in (hi, lo):
                    v3 = ttnn.reshape(v, (nq, rr, q * On if norm else On))
                    v_ = ttnn.to_layout(ttnn.slice(v3, [0, 0, 0], [nq, keep, int(v3.shape[2])]), ttnn.ROW_MAJOR_LAYOUT)
                    got = got + ttnn.to_torch(v_).double().numpy().reshape(nq, keep, -1)
                    for t in (v_, v3, v):
                        if t.is_allocated():
                            ttnn.deallocate(t)
                res.append(got)
                t0 = self._mark("read_s", t0)
            C, Nn = res[0], np.stack([res[1][0, j, j * On:(j + 1) * On] for j in range(q)])[:, None]
            for j in range(m):
                i = p0 + j
                out.append((nx[i] + Nn[j, :1, :on[i]] - 2.0 * C[j, :nt[i], :on[i]]).astype(np.float32))
        c = self.c
        c["dev_s"] += time.time() - t1
        c["batches"], c["rows"], c["rows_padded"] = c["batches"] + 1, c["rows"] + len(pn), c["rows_padded"] + N * R1
        return self._own_window_cut(out, prior[0], prior[1], on, nt, prior[2]) if prior is not None else out
