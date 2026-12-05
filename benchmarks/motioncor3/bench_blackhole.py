"""Benchmark Blackhole FP32 2D FFT and MotionCor3 backend with active AICLK sampling.

Usage (on qb2 with leased card):
    TT_VISIBLE_DEVICES=<card> /home/ttuser/bcx_e2e_venv/bin/python \
        benchmarks/motioncor3/bench_blackhole.py --chip <card> \
        --out benchmarks/motioncor3/results_blackhole.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from tt_microscopy.primitives.device import aiclk, open_device
from tt_microscopy.primitives.fft2d_fp32 import FFT2DFP32, phase_correlation_shift
from tt_microscopy.preprocess.motioncorr import (
    MotionCor3Engine,
    MotionCorrConfig,
    fourier_shift_rfft2,
)


def _sample_aiclk_during(chip: int, stop_ev: threading.Event, samples: list[float]) -> None:
    while not stop_ev.is_set():
        try:
            samples.append(float(aiclk(chip)))
        except Exception:
            pass
        stop_ev.wait(0.05)


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float64).ravel() - float(np.mean(a))
    b0 = b.astype(np.float64).ravel() - float(np.mean(b))
    return float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))


def bench_fft2d(
    dev: Any,
    chip: int,
    sizes: list[tuple[int, int]],
    warmup: int,
    iters: int,
    *,
    precision: str = "fp32",
) -> list[dict[str, Any]]:
    import ttnn

    fft = FFT2DFP32(device=dev, precision=precision)
    results: list[dict[str, Any]] = []

    for h, w in sizes:
        rng = np.random.default_rng(h * 10007 + w)
        img = rng.standard_normal((h, w)).astype(np.float32)

        # Parity check vs NumPy
        spec_bh = fft.rfft2(img)
        spec_ref = np.fft.rfft2(img)
        rel_fwd = float(np.linalg.norm(spec_bh - spec_ref) / np.linalg.norm(spec_ref))

        rec_bh = fft.irfft2(spec_bh, s=(h, w))
        rel_inv = float(np.linalg.norm(rec_bh - img) / np.linalg.norm(img))

        # Sub-pixel phase-correlation shift check on square sizes <= 2048
        shift_err_px: float | None = None
        if h == w and h <= 2048:
            fy = np.fft.fftfreq(h)[:, None]
            fx = np.fft.rfftfreq(w)[None, :]
            clean = np.fft.rfft2(img) * np.exp(-30.0 * (fx * fx + fy * fy))
            a = np.fft.irfft2(clean, s=(h, w)).astype(np.float32)
            b = np.fft.irfft2(clean * np.exp(-2j * np.pi * (2.4 * fx - 1.6 * fy)), s=(h, w)).astype(np.float32)
            dx, dy = phase_correlation_shift(a, b, fft=fft, bfactor=50.0)
            shift_err_px = float(np.hypot(dx + 2.4, dy - 1.6))

        # Device-resident rfft2 timing
        xr = fft._to_tt(img, tile=True)
        for _ in range(warmup):
            yr, yi = fft.rfft2_device(xr, h, w)
            ttnn.synchronize_device(dev)
            ttnn.deallocate(yr)
            ttnn.deallocate(yi)

        clks: list[float] = []
        stop = threading.Event()
        sampler = threading.Thread(target=_sample_aiclk_during, args=(chip, stop, clks), daemon=True)
        sampler.start()

        times_ms: list[float] = []
        for _ in range(iters):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            yr, yi = fft.rfft2_device(xr, h, w)
            ttnn.synchronize_device(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            ttnn.deallocate(yr)
            ttnn.deallocate(yi)

        stop.set()
        sampler.join(timeout=1.0)
        ttnn.deallocate(xr)

        med_ms = float(statistics.median(times_ms))
        bytes_rw = float(h * w * 4 + h * (w // 2 + 1) * 8)
        eff_gbs = (bytes_rw / (med_ms * 1e-3)) / 1e9
        med_clk = float(statistics.median(clks)) if clks else float(aiclk(chip))

        rec = {
            "shape": [h, w],
            "precision": precision,
            "rfft2_device_ms_median": round(med_ms, 3),
            "rfft2_device_ms_min": round(min(times_ms), 3),
            "effective_gb_s": round(eff_gbs, 2),
            "rel_l2_rfft2": rel_fwd,
            "rel_l2_irfft2": rel_inv,
            "shift_err_px": shift_err_px,
            "aiclk_mhz_median": round(med_clk, 1),
            "aiclk_mhz_min": round(min(clks), 1) if clks else round(med_clk, 1),
        }
        print(f"FFT2DFP32[{precision}] {h}x{w}: {med_ms:.2f} ms ({eff_gbs:.1f} GB/s) rel_fwd={rel_fwd:.2e} rel_inv={rel_inv:.2e} clk={med_clk:.0f} MHz")
        results.append(rec)

    return results


def _make_movie(n_frames: int, h: int, w: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
    fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
    clean_spec = (np.fft.rfft2(raw) * np.exp(-30.0 * (fx * fx + fy * fy))).astype(np.complex64)
    t = np.arange(n_frames, dtype=np.float64)
    drift = np.stack([0.35 * t, -0.25 * t], axis=1)
    movie = np.empty((n_frames, h, w), dtype=np.float32)
    for i in range(n_frames):
        s = fourier_shift_rfft2(clean_spec, drift[i, 0], drift[i, 1], h, w)
        movie[i] = np.fft.irfft2(s, s=(h, w)).astype(np.float32) + rng.normal(0.0, 0.2, (h, w)).astype(np.float32)
    return movie


def bench_motioncor3(dev: Any, chip: int, n_frames: int, h: int, w: int, patch: int) -> dict[str, Any]:
    movie = _make_movie(n_frames, h, w)
    cfg_bh = MotionCorrConfig(
        patch_x=patch,
        patch_y=patch,
        bfactor=150.0,
        xcf_bin=2 if min(h, w) >= 1024 else 1,
        bin_factor=1,
        dose_per_frame=1.2,
        pixel_size_angstrom=1.06,
        backend="blackhole",
        device_id=chip,
    )
    cfg_cpu = MotionCorrConfig(
        patch_x=patch,
        patch_y=patch,
        bfactor=150.0,
        xcf_bin=cfg_bh.xcf_bin,
        bin_factor=1,
        dose_per_frame=1.2,
        pixel_size_angstrom=1.06,
        backend="cpu",
    )

    with MotionCor3Engine(cfg_bh, device=dev) as eng:
        # Warmup
        _ = eng.correct(movie)

        clks: list[float] = []
        stop = threading.Event()
        sampler = threading.Thread(target=_sample_aiclk_during, args=(chip, stop, clks), daemon=True)
        sampler.start()
        t0 = time.perf_counter()
        res_bh = eng.correct(movie)
        elapsed_s = time.perf_counter() - t0
        stop.set()
        sampler.join(timeout=1.0)

    with MotionCor3Engine(cfg_cpu) as cpu_eng:
        res_cpu = cpu_eng.correct(movie)

    shift_rms = float(np.sqrt(np.mean((res_bh.global_shifts - res_cpu.global_shifts) ** 2)))
    pcc_unw = _pcc(res_bh.sum_unweighted, res_cpu.sum_unweighted)
    pcc_dw = _pcc(res_bh.sum_dose_weighted, res_cpu.sum_dose_weighted) if (res_bh.sum_dose_weighted is not None and res_cpu.sum_dose_weighted is not None) else None
    med_clk = float(statistics.median(clks)) if clks else float(aiclk(chip))

    rec = {
        "movie_shape": [n_frames, h, w],
        "patch": f"{patch}x{patch}",
        "elapsed_s": round(elapsed_s, 3),
        "movies_per_hour_1chip": round(3600.0 / elapsed_s, 1),
        "movies_per_hour_4chip_qb2": round(4.0 * 3600.0 / elapsed_s, 1),
        "cpu_elapsed_s": round(res_cpu.elapsed_s, 3),
        "shift_rms_vs_cpu_px": round(shift_rms, 5),
        "pcc_unweighted": round(pcc_unw, 6),
        "pcc_dose_weighted": round(pcc_dw, 6) if pcc_dw is not None else None,
        "aiclk_mhz_median": round(med_clk, 1),
        "aiclk_mhz_min": round(min(clks), 1) if clks else round(med_clk, 1),
    }
    print(
        f"MotionCor3 {n_frames}x{h}x{w} patch={patch}x{patch}: "
        f"BH={elapsed_s:.2f}s ({rec['movies_per_hour_4chip_qb2']:.0f} mov/hr on QB2) "
        f"CPU={res_cpu.elapsed_s:.2f}s shift_rms={shift_rms:.4f}px pcc_dw={pcc_dw:.6f} clk={med_clk:.0f} MHz"
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", type=int, default=int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("benchmarks/motioncor3/results_blackhole.json"))
    ap.add_argument("--skip-motioncor", action="store_true")
    args = ap.parse_args()

    import ttnn

    dev = open_device(args.chip)
    try:
        sizes = [(512, 512), (1024, 1024), (2048, 2048), (4096, 4096), (4092, 5760)]
        fft_res_fp32 = bench_fft2d(dev, args.chip, sizes, args.warmup, args.iters, precision="fp32")
        fft_res_fast = bench_fft2d(dev, args.chip, sizes, args.warmup, args.iters, precision="fast")
        mc_res: list[dict[str, Any]] = []
        if not args.skip_motioncor:
            mc_res.append(bench_motioncor3(dev, args.chip, 40, 4096, 4096, patch=1))
            mc_res.append(bench_motioncor3(dev, args.chip, 40, 4096, 4096, patch=5))

        payload = {
            "host": os.uname().nodename,
            "chip": args.chip,
            "fft2d_fp32": fft_res_fp32,
            "fft2d_fast": fft_res_fast,
            "motioncor3": mc_res,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
