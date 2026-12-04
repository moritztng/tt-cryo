"""Host-only sysfs tests for tt_microscopy.primitives.device (never opens a card)."""

from __future__ import annotations

import sys
from pathlib import Path

from tt_microscopy.primitives import device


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
