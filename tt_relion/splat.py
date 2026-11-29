"""Host side of the chip back-projection (kernels/splat_cube).

The volume lives on the chip as cubes of C^3 voxels (+1 halo on the upper faces), three exact integer sums a voxel.
A batch is a set of orientations, each RELION's rotation matrix and its weighted image (real, imag, weight a pixel,
fp32, rows y = -r..r of r + 1 pixels). The cores find each plane's pixels in their cubes themselves, so the host
sends only what is below: 20 words a half plane and a unit normal an orientation. At the end of an iteration the
cores turn the sums into float64 and volume() lays the cubes back into RELION's array.
"""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

CUBE = 24


def planes(eul, pf, page):
    """eul [O, 9] RELION's matrices (fp32), pf the padding factor, page [O] the first image row of each orientation
    -> (hdr uint32 [2 O, 20], nrm uint32 [O, 3]). Half plane 2 o is orientation o where x' >= 0, 2 o + 1 its mirror
    (x' > 0 after negation, values conjugated). hdr: a0[3], a1[3] = pf times the matrix's first two columns in Q40
    (int64 as lo, hi), 1 / |a0[i]| as m 2^-e (the cores have no divide), the mirror flag, the page."""
    e = np.asarray(eul, np.float64).reshape(-1, 9)
    a = np.rint(e[:, [0, 3, 6, 1, 4, 7]] * (pf * 2.0**40)).astype(np.int64)
    a = np.stack([a, -a], 1).reshape(-1, 6)
    hdr = np.zeros((len(a), 20), np.uint32)
    hdr[:, 0:12:2] = a & 0xffffffff
    hdr[:, 1:12:2] = (a >> 32) & 0xffffffff
    fr, ex = np.frexp(1.0 / np.maximum(1, np.abs(a[:, :3])))
    hdr[:, 12:15] = np.minimum(2.0**32 - 1, np.floor(fr * 2.0**32))
    hdr[:, 15:18] = 32 - ex
    hdr[1::2, 18] = 1
    hdr[:, 19] = np.repeat(np.asarray(page, np.int64), 2)
    n = np.cross(e[:, [0, 3, 6]], e[:, [1, 4, 7]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return hdr, (np.rint(n * 2.0**30).astype(np.int64) & 0xffffffff).astype(np.uint32)


def cubes(r, pf=2, C=CUBE):
    """Origins (x, y, z) [n, 3] of every cube the half sphere x >= 0 of radius pf r touches."""
    nc = pf * r // C + 1
    g = np.array([(x, y, z) for x in range(nc) for y in range(-nc, nc) for z in range(-nc, nc)])
    near = np.where(g >= 0, g, -(g + 1)).astype(float)      # the corner nearest the origin, in cubes
    return g[(near**2).sum(1) <= (pf * r / C) ** 2] * C


def deal(org, ncores, C=CUBE):
    """Cubes to cores -> (table int32 [n, 4]: page, origin, grouped by core; per core its first entry and count; per
    core its cubes). Heaviest first to the lightest core, a cube's load taken as 1 / its distance from the origin
    (planes through the origin fill a shell of cubes evenly)."""
    org = np.asarray(org, np.int64)
    w = 1 / np.sqrt(((org / C + .5) ** 2).sum(1))
    mine, load = [[] for _ in range(ncores)], np.zeros(ncores)
    for j in np.argsort(-w, kind="stable"):
        k = int(np.argmin(load))
        load[k] += w[j]
        mine[k].append(int(j))
    flat = [j for m in mine for j in m]
    tab = np.concatenate([np.array(flat, np.int64)[:, None], org[flat]], 1).astype(np.int32)
    first = np.cumsum([0] + [len(m) for m in mine[:-1]])
    return tab, [(int(f), len(m)) for f, m in zip(first, mine)], mine


def volume(sums, org, shape, init, C=CUBE):
    """sums float64 [n, S^3 * 3] as the cores return them (voxel (z S + y) S + x of the cube at org[i]; real, imag,
    weight) -> [Z, Y, X, 3] in RELION's layout, voxel (x, y, z) at [z - init[0], y - init[1], x]. The halos are
    added to their neighbours here; what a cube holds beyond the array is zero (no pixel lands there)."""
    S = C + 1
    out = np.zeros((*shape, 3))
    for (x, y, z), c in zip(np.asarray(org), np.asarray(sums).reshape(-1, S, S, S, 3)):
        z0, y0 = int(z) - init[0], int(y) - init[1]
        a, b = (max(0, -z0), max(0, -y0)), (min(S, shape[0] - z0), min(S, shape[1] - y0), min(S, shape[2] - int(x)))
        if a[0] < b[0] and a[1] < b[1] and b[2] > 0:
            out[z0 + a[0]:z0 + b[0], y0 + a[1]:y0 + b[1], x:x + b[2]] += c[a[0]:b[0], a[1]:b[1], :b[2]]
    return out


def words(n, r):
    """float32 words of a "splat" request: eul [n, 9], then rows [n, 2 r + 1, r + 1, 3]."""
    return n * 9 + n * (2 * r + 1) * (r + 1) * 3


def serve(vol, req, mem, make):
    """device_server's two ops on the request's shared memory `mem`. "splat", dims [n, r, pf, capacity]: a batch into
    the resident volume. "splat_read", dims [Z, Y, X, init z, init y]: the volume as float64 [Z, Y, X, 3] into the
    segment, and the resident volume starts again from zero. vol is the Chip (or Host) so far; make(r, pf, capacity)
    builds one on the first batch of a radius. Returns vol."""
    if req["op"] == "splat":
        n, r, pf, cap = req["dims"]
        if vol is None or (vol.r, vol.pf) != (r, pf):
            vol = make(r, pf, cap)
        buf = np.ndarray((words(n, r),), np.float32, mem)
        vol.batch(buf[:9 * n].reshape(n, 9), buf[9 * n:].reshape(n, 2 * r + 1, r + 1, 3))
    else:
        Z, Y, X, iz, iy = req["dims"]
        out = np.ndarray((Z, Y, X, 3), np.float64, mem)
        out[:] = 0 if vol is None else vol.read((Z, Y, X), (iz, iy))
    return vol


class Host:
    """The chip's two programs on the host, from the kernel's own source (kernels/splat_cube/host.cpp): batch() is a
    batch of orientations into the resident volume, read() the volume as float64. For tests and the float64 gate."""

    def __init__(self, r, pf=2, C=CUBE, build=None):
        src = Path(__file__).resolve().parent / "kernels" / "splat_cube"
        out = Path(build or Path.home() / ".cache" / "tt-relion" / "host")     # never beside the sources: kdir hashes that directory
        out.mkdir(parents=True, exist_ok=True)
        so = out / "splat_cube_host.so"
        if not so.exists() or so.stat().st_mtime < max((src / f).stat().st_mtime for f in ("host.cpp", "reader.cpp")):
            subprocess.run(["g++", "-O2", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(src / "host.cpp"), "-o", str(so)], check=True)
        self.lib = ctypes.CDLL(str(so))
        self.r, self.pf, self.C, self.S = r, pf, C, C + 1
        self.org = cubes(r, pf, C)
        self.tab = np.ascontiguousarray(deal(self.org, 1, C)[0])
        self.sums = np.zeros((len(self.org), self.S**3 * 9), np.uint32)

    def batch(self, eul, rows):
        """eul [O, 9] fp32, rows fp32 [O, 2 r + 1, r + 1, 3] (y = -r..r; real, imag, weight)."""
        O, W = len(eul), self.r + 1
        hdr, nrm = planes(eul, self.pf, np.arange(O) * (2 * self.r + 1))
        rows = np.ascontiguousarray(rows, np.float32)
        assert rows.shape == (O, 2 * self.r + 1, W, 3)
        p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        hdr, nrm = np.ascontiguousarray(hdr), np.ascontiguousarray(nrm)
        self.lib.splat_cube_batch(p(self.sums), p(self.tab), ctypes.c_uint32(len(self.org)), p(hdr), p(nrm), ctypes.c_uint32(2 * O),
                                  p(rows), ctypes.c_uint32(W), ctypes.c_uint32(self.S), ctypes.c_int32(self.r))

    def read(self, shape, init):
        """The volume in RELION's layout (volume()); the resident sums are zero afterwards."""
        out = np.zeros(self.sums.size // 3, np.uint64)
        self.lib.splat_cube_flt(self.sums.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(out.size))
        self.sums[:] = 0
        return volume(out.view(np.float64).reshape(len(self.org), -1), self.org, shape, init, self.C)


class Chip:
    """The two programs on a chip (kernels/splat_cube/reader.cpp, MODE 2 and 3), the interface of Host. The volume
    stays in the chip's DRAM from batch to batch; a batch holds up to `orientations` (fewer cost no rebuild)."""

    def __init__(self, dev, r, pf=2, C=CUBE, orientations=2048):
        import ttnn
        from tt_bio import core_split

        from tt_relion.kdir import kernel_dir
        self.ttnn, self.dev, self.r, self.pf, self.C, self.S, self.O = ttnn, dev, r, pf, C, C + 1, orientations
        g = dev.compute_with_storage_grid_size()
        ncores, self.grid, cg1, cg2, _, _ = core_split.split_work_to_cores(g, g.x * g.y, 0)
        self.cores = [(x, y) for group in (cg1, cg2) for cr in group.ranges()
                      for x in range(cr.start.x, cr.end.x + 1) for y in range(cr.start.y, cr.end.y + 1)]
        assert len(self.cores) == ncores
        self.org = cubes(r, pf, C)
        tab, self.share, _ = deal(self.org, ncores, C)
        self.tab = self._put(tab.reshape(1, -1))
        self.vol = self._put(np.zeros((len(self.org), self.S**3 * 9), np.uint32))
        self.out = self._put(np.zeros((len(self.org), self.S**3 * 6), np.uint32))
        self.head, self.norm = self._put(np.zeros((2 * orientations, 20), np.uint32)), self._put(np.zeros((1, orientations * 3), np.uint32))
        self.src = str(kernel_dir("splat_cube") / "reader.cpp")
        self.t = (0.0, 0.0)                                 # the last batch's upload and run seconds

    def _put(self, a):
        import torch
        ttnn = self.ttnn
        return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a).view(np.int32)), dtype=ttnn.int32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)

    def _run(self, mode, nh, second):
        ttnn = self.ttnn
        rt = ttnn.RuntimeArgs()
        for (x, y), (first, n) in zip(self.cores, self.share):
            rt[x][y] = [first, n, nh]
        io = [self.vol, second, self.head, self.norm, self.tab]
        ob = int(self.tab.shape[-1]) * 4
        args = sum((list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in io), [])
        k = ttnn.KernelDescriptor(kernel_source=self.src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=self.grid,
                                  compile_time_args=args + [self.S, 8, mode, self.r, self.O * 12, ob], runtime_args=rt,
                                  common_runtime_args=[t.buffer_address() for t in io], config=ttnn.ReaderConfigDescriptor())

        def cb(i, page):
            fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=page)
            return ttnn.CBDescriptor(total_size=page, core_ranges=self.grid, format_descriptors=[fmt])

        cbs = [cb(0, self.S**3 * 36), cb(1, (self.r + 1) * 12 + 64), cb(2, 80), cb(3, self.O * 12), cb(4, ob)]
        ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
        ttnn.synchronize_device(self.dev)

    def batch(self, eul, rows):
        """eul [n, 9] fp32, rows fp32 [n, 2 r + 1, r + 1, 3] (y = -r..r; real, imag, weight), n <= orientations."""
        import time
        n, R, W = len(eul), 2 * self.r + 1, self.r + 1
        assert n <= self.O and np.shape(rows) == (n, R, W, 3)
        t0 = time.perf_counter()
        hdr, nrm = np.zeros((2 * self.O, 20), np.uint32), np.zeros((1, self.O * 3), np.uint32)
        hdr[:2 * n], nrm[0, :3 * n] = (a.reshape(b) for a, b in zip(planes(eul, self.pf, np.arange(n) * R), ((2 * n, 20), (3 * n,))))
        img = np.asarray(rows, np.float32).reshape(n * R, W * 3)
        if n < self.O:                                      # the program is built for O images: a short batch is padded
            img = np.concatenate([img, np.zeros(((self.O - n) * R, W * 3), np.float32)])
        self.head, self.norm, img = self._put(hdr), self._put(nrm), self._put(img.view(np.uint32))
        t1 = time.perf_counter()
        self._run(2, 2 * n, img)
        self.t = (t1 - t0, time.perf_counter() - t1)

    def words(self):
        """The integer sums as they are on the chip, uint32 [cubes, S^3 * 9] (Host.sums)."""
        return np.ascontiguousarray(self.ttnn.to_torch(self.vol).numpy()).view(np.uint32).reshape(len(self.org), -1)

    def read(self, shape, init):
        """The volume in RELION's layout (volume()); the resident sums are zero afterwards."""
        self._run(3, 0, self.out)
        f = np.ascontiguousarray(self.ttnn.to_torch(self.out).numpy()).view(np.float64).reshape(len(self.org), -1)
        return volume(f, self.org, shape, init, self.C)
