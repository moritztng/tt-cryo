"""Shared Blackhole compute primitives, kernel cache, and safe device helpers."""

from .device import P300_SUBSYSTEMS, aiclk, open_device, pin, scan_devices
from .fft2d_fp32 import FFT2DFP32, factor_length, find_subpixel_peak, next_fast_fft_size, phase_correlation_shift
from .kdir import kernel_dir

__all__ = [
    "FFT2DFP32",
    "P300_SUBSYSTEMS",
    "aiclk",
    "factor_length",
    "find_subpixel_peak",
    "kernel_dir",
    "next_fast_fft_size",
    "open_device",
    "phase_correlation_shift",
    "pin",
    "scan_devices",
]
