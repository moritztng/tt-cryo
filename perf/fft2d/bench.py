#!/usr/bin/env python3
"""Throughput and accuracy of the fused FFT at box 256 bf16, data resident on device.

    python perf/fft2d/bench.py [--device 0] [--images-per-core 16]

Throughput scales with the chip clock, so the record carries the AICLK sampled during the timed
runs. Quote the two together.
"""
import argparse
import json
import statistics
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tt_relion.device import aiclk, open_device  # noqa: E402
from tt_relion.fft2d import FFT2D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", type=int, default=0)
ap.add_argument("--images-per-core", type=int, default=16)
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()

clock, done = [], threading.Event()


def sample():
    while not done.wait(0.02):
        clock.append(aiclk(a.device))


dev = open_device(a.device)
import ttnn  # noqa: E402

try:
    fft = FFT2D(dev, box=256, images_per_core=a.images_per_core)
    fft.benchmark(reps=1)                      # compile and warm before the clock is sampled
    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        rec = fft.benchmark(reps=a.reps)
    finally:
        done.set()
        sampler.join()
    rec["aiclk_mhz"] = {"min": min(clock), "median": statistics.median(clock), "max": max(clock),
                        "samples": len(clock)}
    print(json.dumps(rec, indent=1))
finally:
    ttnn.close_device(dev)
