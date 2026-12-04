"""Shared Blackhole compute primitives, kernel cache, and safe device helpers."""

from .device import P300_SUBSYSTEMS, aiclk, open_device, pin, scan_devices
from .kdir import kernel_dir

__all__ = [
    "P300_SUBSYSTEMS",
    "aiclk",
    "kernel_dir",
    "open_device",
    "pin",
    "scan_devices",
]
