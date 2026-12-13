"""Open one Blackhole chip, and read its clock.

    from tt_cryo.primitives.device import open_device, aiclk, scan_devices
    dev = open_device(0)

A p300 board carries two chips. ttnn opens one of them alone only when it is the single visible
chip and a 1x1 mesh descriptor is set; without both it either brings up every chip in the host or
stops with "Custom fabric mesh graph descriptor path must be specified". `open_device` sets both
for the chip you name. A p150 opens the same way and needs neither.
"""
from __future__ import annotations

import glob
import importlib.util
import os
from pathlib import Path
from typing import Any

P300_SUBSYSTEMS = {"0x0044", "0x0045", "0x0046"}
SYSFS = Path("/sys/class/tenstorrent")


def _sysfs(chip: int | str, attr: str) -> str:
    return (SYSFS / f"tenstorrent!{chip}" / attr).read_text().strip()


def aiclk(chip: int = 0) -> int:
    """The chip's AI clock in MHz, as the kernel driver reports it right now."""
    return int(_sysfs(chip, "tt_aiclk"))


def scan_devices(dev_glob: str = "/dev/tenstorrent/*") -> list[dict[str, Any]]:
    """Inspect Tenstorrent devices via /dev and sysfs without opening any card."""
    devs = [d for d in glob.glob(dev_glob) if Path(d).name.isdigit()]
    devs.sort(key=lambda d: int(Path(d).name))
    result: list[dict[str, Any]] = []
    for dev in devs:
        idx = Path(dev).name
        try:
            clk: int | None = int(_sysfs(idx, "tt_aiclk"))
        except (OSError, ValueError):
            clk = None
        result.append({"device": dev, "index": idx, "aiclk_mhz": clk})
    return result


def _mesh_descriptor() -> str | None:
    """The 1x1 Blackhole descriptor shipped with ttnn (wheel or source checkout)."""
    spec = importlib.util.find_spec("ttnn")
    if spec is None or not spec.submodule_search_locations:
        return None
    root = Path(next(iter(spec.submodule_search_locations)))
    roots = [root, *root.parents[:2]]
    if os.environ.get("TT_METAL_HOME"):
        roots.append(Path(os.environ["TT_METAL_HOME"]))
    for r in roots:
        p = r / "tt_metal" / "fabric" / "mesh_graph_descriptors" / "p150_mesh_graph_descriptor.textproto"
        if p.is_file():
            return str(p)
    return None


def pin(chip: int, env=None) -> None:
    """Make `chip` the only chip the next device open sees. Explicit environment settings win."""
    env = os.environ if env is None else env
    env.setdefault("TT_VISIBLE_DEVICES", str(chip))
    try:
        p300 = _sysfs(chip, "device/subsystem_device").lower() in P300_SUBSYSTEMS
    except OSError:
        p300 = False
    if p300 and not env.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _mesh_descriptor()
        if mgd:
            env["TT_MESH_GRAPH_DESC_PATH"] = mgd


def guard_concat(ttnn) -> None:
    """Make ``ttnn.concat`` lift parts below rank 4 here, at their real rank-4 axis.

    ttnn lifts such parts itself but keys the program cache on the dim it was given, so
    ``[N, U]`` parts at dim 1 and ``[1, 1, N, U]`` parts at dim 1 share one entry and whichever
    spelling runs second in a process returns garbage (relative rms 1.4 against ``torch.cat``).
    Two rank-4 calls at different dims never share an entry. The lift is the view ttnn takes
    anyway, so the program and its output do not change.
    """
    if getattr(ttnn.concat, "_tt_cryo_rank4", False):
        return
    raw = ttnn.concat

    def concat(tensors, dim=0, **kw):
        rank = len(tensors[0].shape)
        if rank >= 4:
            return raw(tensors, dim, **kw)
        out = raw([ttnn.unsqueeze_to_4D(t) for t in tensors], dim % rank + 4 - rank, **kw)
        return ttnn.reshape(out, tuple(out.shape)[4 - rank:])

    concat._tt_cryo_rank4 = True
    ttnn.concat = concat


def wide_row_major_shape(
    shape: tuple[int, ...],
    *,
    min_row_elems: int = 256,
    max_row_elems: int = 4096,
) -> tuple[int, int] | None:
    """Return a wide 2D `(rows, cols)` shape with the same element count and C-order, or None.

    Avoids the ttnn ROW_MAJOR H2D/D2H cliff where narrow last dimensions (e.g. C=1 or C=4)
    issue hundreds of thousands of 2-8 byte row transfers instead of a few wide rows.
    """
    if not shape:
        return None
    numel = 1
    for d in shape:
        numel *= int(d)
    if numel <= 0:
        return None
    last = int(shape[-1])
    if last >= min_row_elems:
        return None
    if numel <= max_row_elems:
        return (1, numel) if numel > last else None

    # 1. Merge trailing dimensions up to max_row_elems
    cols = 1
    for d in reversed(shape):
        cand = cols * int(d)
        if cand <= max_row_elems:
            cols = cand
        else:
            break
    if cols >= min_row_elems and cols > last and cols % 2 == 0:
        return (numel // cols, cols)

    # 2. Largest even divisor in [min_row_elems, max_row_elems]
    hi = min(max_row_elems, numel)
    if hi % 2 == 1:
        hi -= 1
    lo = max(min_row_elems, last + 1)
    for cand in range(hi, lo - 1, -2):
        if numel % cand == 0:
            return (numel // cand, cand)

    # 3. Fallback: merged trailing dims if still wider than last
    if cols > last:
        return (numel // cols, cols)
    return None


def to_device_row_major_wide(
    tensor: Any,
    device: Any,
    *,
    dtype: Any = None,
    target_shape: tuple[int, ...] | None = None,
    min_row_elems: int = 256,
    max_row_elems: int = 4096,
) -> Any:
    """Upload a host torch.Tensor to `device` in ROW_MAJOR_LAYOUT via wide rows.

    When the target last dimension is narrow (< `min_row_elems`), reshapes on host to a wide
    2D `(rows, cols)` view, uploads once in ROW_MAJOR_LAYOUT, and reshapes on device back to
    `target_shape` (default: `tuple(tensor.shape)`).
    """
    import ttnn

    if dtype is None:
        dtype = ttnn.bfloat16
    shape = tuple(int(d) for d in (target_shape if target_shape is not None else tensor.shape))
    wide = wide_row_major_shape(shape, min_row_elems=min_row_elems, max_row_elems=max_row_elems)
    t_contig = tensor.contiguous()
    if wide is None:
        if tuple(t_contig.shape) != shape:
            t_contig = t_contig.reshape(shape)
        return ttnn.from_torch(t_contig, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    x_wide = ttnn.from_torch(
        t_contig.reshape(wide),
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    if wide == shape:
        return x_wide
    return ttnn.reshape(x_wide, shape)


def from_device_row_major_wide(
    tt_tensor: Any,
    *,
    target_shape: tuple[int, ...] | None = None,
    min_row_elems: int = 256,
    max_row_elems: int = 4096,
) -> Any:
    """Read a ROW_MAJOR_LAYOUT ttnn tensor to host torch.Tensor via wide rows.

    Reshapes narrow-last-dim tensors on device to a wide 2D `(rows, cols)` shape before
    `ttnn.to_torch`, then reshapes on host to `target_shape` (default: `tuple(tt_tensor.shape)`).
    """
    import ttnn

    orig_shape = tuple(int(d) for d in tt_tensor.shape)
    out_shape = tuple(int(d) for d in (target_shape if target_shape is not None else orig_shape))
    wide = None
    if orig_shape and orig_shape[-1] < min_row_elems:
        wide = wide_row_major_shape(out_shape, min_row_elems=min_row_elems, max_row_elems=max_row_elems)
        if wide is None:
            wide = wide_row_major_shape(orig_shape, min_row_elems=min_row_elems, max_row_elems=max_row_elems)

    if wide is not None and wide != orig_shape:
        t_wide = ttnn.reshape(tt_tensor, wide)
        host = ttnn.to_torch(t_wide)
    else:
        host = ttnn.to_torch(tt_tensor)

    if tuple(host.shape) != out_shape:
        host = host.reshape(out_shape)
    return host


_SIGNATURES: dict[int, dict[str, tuple[Any, Any]]] = {}     # id(device) -> owner -> (shape key, release)


def program_cache_for(dev, owner: str, key, release=None) -> bool:
    """Run `owner`'s next device work on a program cache filled only under the current shape signatures.

    ttnn 0.68.0 keys its program cache on a 64-bit hash of op attributes and shapes with no
    equality check behind it (tt-metal #45821, fixed in ttnn 0.74.0), so a program compiled for
    one shape can be handed to a nearby one and return garbage. Within one input the set of
    shapes is fixed and validated; a new input shape brings programs nobody checked against the
    ones already cached. So the cache is cleared whenever any owner sharing this device (MotionCor3,
    denoise, Topaz and the ranker share one in the live pipeline) brings a key it did not run under
    last time. Warm repeats keep their programs. A clear frees the binaries a captured trace
    replays, so every owner's `release` (its trace release) runs first. Returns True on a clear.
    """
    sig = _SIGNATURES.setdefault(id(dev), {})
    last = sig.get(owner)
    sig[owner] = (key, release)
    if last is not None and last[0] == key:
        return False
    for _, rel in sig.values():
        if rel is not None:
            rel()
    import ttnn
    ttnn.synchronize_device(dev)
    dev.disable_and_clear_program_cache()
    dev.enable_program_cache()
    return True


def open_device(chip: int = 0, *, l1_small_size: int = 0, trace_region_size: int = 0):
    """Open chip number `chip` (its /dev/tenstorrent index) on its own."""
    pin(chip)
    import ttnn
    guard_concat(ttnn)
    kw: dict[str, Any] = {}
    if l1_small_size > 0:
        kw["l1_small_size"] = l1_small_size
    if trace_region_size > 0:
        kw["trace_region_size"] = trace_region_size
    return ttnn.open_device(device_id=0, **kw)
