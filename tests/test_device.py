"""Host-only sysfs tests for tt_cryo.primitives.device (never opens a card)."""

from __future__ import annotations

import sys
from pathlib import Path

from tt_cryo.primitives import device


def test_scan_devices_reads_sysfs_without_opening_cards(monkeypatch, tmp_path: Path):
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    (dev_dir / "0").write_text("")
    (dev_dir / "2").write_text("")
    (dev_dir / "10").write_text("")
    (dev_dir / "by-id").mkdir()

    sysfs = tmp_path / "sysfs"
    (sysfs / "tenstorrent!0").mkdir(parents=True)
    (sysfs / "tenstorrent!0" / "tt_aiclk").write_text("1350\n")
    (sysfs / "tenstorrent!2").mkdir(parents=True)
    (sysfs / "tenstorrent!2" / "tt_aiclk").write_text("1200\n")
    (sysfs / "tenstorrent!10").mkdir(parents=True)
    (sysfs / "tenstorrent!10" / "tt_aiclk").write_text("1300\n")

    monkeypatch.setattr(device, "SYSFS", sysfs)
    had_ttnn = "ttnn" in sys.modules

    devs = device.scan_devices(str(dev_dir / "*"))
    assert [d["index"] for d in devs] == ["0", "2", "10"]
    assert [d["aiclk_mhz"] for d in devs] == [1350, 1200, 1300]
    assert device.aiclk(0) == 1350
    if not had_ttnn:
        assert "ttnn" not in sys.modules


def test_pin_sets_visible_devices_and_mesh_for_p300(monkeypatch, tmp_path: Path):
    sysfs = tmp_path / "sysfs"
    (sysfs / "tenstorrent!2" / "device").mkdir(parents=True)
    (sysfs / "tenstorrent!2" / "device" / "subsystem_device").write_text("0x0045\n")
    monkeypatch.setattr(device, "SYSFS", sysfs)
    monkeypatch.setattr(device, "_mesh_descriptor", lambda: "/fake/p150_mesh_graph_descriptor.textproto")

    env: dict[str, str] = {}
    device.pin(2, env=env)
    assert env["TT_VISIBLE_DEVICES"] == "2"
    assert env["TT_MESH_GRAPH_DESC_PATH"] == "/fake/p150_mesh_graph_descriptor.textproto"


def test_wide_row_major_shape_cases():
    assert device.wide_row_major_shape((1, 768, 768, 1)) == (768, 768)
    assert device.wide_row_major_shape((64, 64, 64, 1)) == (64, 4096)
    assert device.wide_row_major_shape((1, 515, 499, 4)) == (515, 1996)
    assert device.wide_row_major_shape((4, 274, 266, 4)) == (1096, 1064)
    assert device.wide_row_major_shape((1, 1, 589824, 1)) == (144, 4096)
    assert device.wide_row_major_shape((1, 1, 55680, 1)) == (15, 3712)
    # Already wide -> no reshape needed
    assert device.wide_row_major_shape((1, 64, 2, 4096)) is None
    assert device.wide_row_major_shape((4, 256)) is None
    # Small tensor -> single row
    assert device.wide_row_major_shape((4, 10, 10, 1)) == (1, 400)


def test_wide_row_major_h2d_d2h_roundtrip(monkeypatch):
    import types
    import torch

    calls: list[tuple[str, tuple[int, ...]]] = []

    class FakeTT:
        def __init__(self, t: torch.Tensor):
            self.t = t
            self.shape = tuple(t.shape)

    fake_ttnn = types.SimpleNamespace(
        bfloat16="bf16",
        ROW_MAJOR_LAYOUT="RM",
        from_torch=lambda t, dtype=None, layout=None, device=None: (
            calls.append(("from_torch", tuple(t.shape))) or FakeTT(t.clone())
        ),
        reshape=lambda x, shape: (
            calls.append(("reshape", tuple(shape))) or FakeTT(x.t.reshape(shape))
        ),
        to_torch=lambda x: (
            calls.append(("to_torch", tuple(x.shape))) or x.t.clone()
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    src = torch.arange(1 * 64 * 64, dtype=torch.float32).reshape(1, 64, 64)
    dev_t = device.to_device_row_major_wide(src, device="dev", target_shape=(1, 64, 64, 1))
    assert dev_t.shape == (1, 64, 64, 1)
    assert calls[:2] == [("from_torch", (1, 4096)), ("reshape", (1, 64, 64, 1))]

    # Narrow flattened conv2d output (1, 1, 589824, 1) -> wide readback -> (1, 768, 768)
    calls.clear()
    flat = FakeTT(torch.arange(768 * 768, dtype=torch.float32).reshape(1, 1, 589824, 1))
    got = device.from_device_row_major_wide(flat, target_shape=(1, 768, 768))
    assert tuple(got.shape) == (1, 768, 768)
    assert calls[0] == ("reshape", (144, 4096))
    assert calls[1] == ("to_torch", (144, 4096))
    assert torch.equal(got.reshape(-1), flat.t.reshape(-1))



def test_program_cache_for_clears_on_a_new_shape_and_keeps_warm_repeats(monkeypatch):
    import types

    log = []
    fake = types.SimpleNamespace(synchronize_device=lambda d: log.append("sync"))
    monkeypatch.setitem(sys.modules, "ttnn", fake)

    class Dev:
        def disable_and_clear_program_cache(self):
            log.append("clear")

        def enable_program_cache(self):
            log.append("enable")

    dev = Dev()
    released = []
    assert device.program_cache_for(dev, "mc", (40, 4096, 4096))
    assert log == ["sync", "clear", "enable"]
    rel = lambda: released.append("topaz")                                # noqa: E731
    assert device.program_cache_for(dev, "topaz", ("strided", 2, 1024, 1024), rel)
    assert not device.program_cache_for(dev, "mc", (40, 4096, 4096))      # warm repeat, both owners
    assert not device.program_cache_for(dev, "topaz", ("strided", 2, 1024, 1024), rel)
    assert released == ["topaz"]                                          # its own first clear
    log.clear()
    assert device.program_cache_for(dev, "mc", (40, 4096, 4092))          # another owner's traces go too
    assert log == ["sync", "clear", "enable"] and released == ["topaz", "topaz"]
    assert device.program_cache_for(Dev(), "mc", (40, 4096, 4092))        # devices are tracked apart
