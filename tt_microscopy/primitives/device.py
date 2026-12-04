"""Open one Blackhole chip, and read its clock.

    from tt_microscopy.primitives.device import open_device, aiclk, scan_devices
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
    if getattr(ttnn.concat, "_tt_microscopy_rank4", False):
        return
    raw = ttnn.concat

    def concat(tensors, dim=0, **kw):
        rank = len(tensors[0].shape)
        if rank >= 4:
            return raw(tensors, dim, **kw)
        out = raw([ttnn.unsqueeze_to_4D(t) for t in tensors], dim % rank + 4 - rank, **kw)
        return ttnn.reshape(out, tuple(out.shape)[4 - rank:])

    concat._tt_microscopy_rank4 = True
    ttnn.concat = concat


def open_device(chip: int = 0, *, l1_small_size: int = 0):
    """Open chip number `chip` (its /dev/tenstorrent index) on its own."""
    pin(chip)
    import ttnn
    guard_concat(ttnn)
    if l1_small_size > 0:
        return ttnn.open_device(device_id=0, l1_small_size=l1_small_size)
    return ttnn.open_device(device_id=0)
