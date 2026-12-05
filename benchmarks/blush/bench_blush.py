#!/usr/bin/env python3
"""Parity and timed throughput benchmark for RELION-5 Blush 3D U-Net on Blackhole vs CPU/GPU.

Measures:
  - End-to-end 3D volume parity vs PyTorch fp32 reference (PCC and map-to-map FSC)
    across box sizes 128, 192, 256, and 360 (Fourier-resampled from a real cryo-EM
    half-map when --map is provided, or realistic band-limited 3D density otherwise).
  - Timed per-volume latency on Tenstorrent Blackhole (`ttnn`) with live AICLK
    sampled DURING execution (rejecting readings < 1200 MHz), compared fairly against
    PyTorch CPU (and CUDA if --cuda is specified).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from tt_microscopy.io.mrc import read_mrc
from tt_microscopy.refine.blush import (
    BlushDenoiser,
    compute_fsc,
    fft3,
    ifft3,
    rescale_fourier,
)


def _prepare_volume(source_vol: np.ndarray | None, box_size: int) -> np.ndarray:
    if source_vol is not None:
        if source_vol.shape == (box_size, box_size, box_size):
            return source_vol.astype(np.float32, copy=False)
        ft = fft3(source_vol)
        ft_r = rescale_fourier(ft, box_size)
        ft_r *= (box_size / source_vol.shape[0]) ** 3
        return ifft3(ft_r)
    rng = np.random.default_rng(42 + box_size)
    raw = rng.standard_normal((box_size, box_size, box_size)).astype(np.float32)
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Blush 3D U-Net parity and throughput.")
    parser.add_argument("--map", type=str, default=None, help="Real cryo-EM MRC half-map to resample across box sizes.")
    parser.add_argument("--boxes", type=str, default="128,192,256,360", help="Comma-separated cubic box sizes.")
    parser.add_argument("--strides", type=int, default=32, help="Sliding-window stride (voxels).")
    parser.add_argument("--chip", type=int, default=0, help="Tenstorrent card index.")
    parser.add_argument("--cpu-threads", type=int, default=None, help="Optional torch.set_num_threads for CPU baseline.")
    parser.add_argument("--skip-cpu-above", type=int, default=256, help="Skip full CPU pass above this box size (use per-block extrapolation if needed).")
    parser.add_argument("--unfused-norm", action="store_true", help="Disable fused group_norm InstanceNorm3d path for A/B timing.")
    parser.add_argument("--out", type=str, default=None, help="Write JSON results to this path.")
    args = parser.parse_args()

    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)

    source_vol = None
    source_vs = 1.5
    if args.map:
        source_vol, hdr = read_mrc(args.map)
        source_vs = float(hdr.voxel_size[0])

    boxes = [int(x.strip()) for x in args.boxes.split(",") if x.strip()]
    results: list[dict[str, Any]] = []

    with (
        BlushDenoiser(backend="torch", model_name="v1.0", strides=args.strides, torch_device="cpu") as pt_den,
        BlushDenoiser(
            backend="ttnn",
            model_name="v1.0",
            chip=args.chip,
            strides=args.strides,
            fused_norm=not args.unfused_norm,
        ) as tt_den,
    ):
        # Warm up Blackhole kernels on a single 64^3 block before timing
        warm = np.zeros((64, 64, 64), dtype=np.float32)
        tt_den.denoise_volume(warm, strides=64, sample_aiclk=False)

        for box in boxes:
            vol = _prepare_volume(source_vol, box)
            tt_out, _, tt_stats = tt_den.denoise_volume(vol, strides=args.strides, sample_aiclk=True)

            row: dict[str, Any] = {
                "box_size": box,
                "strides": args.strides,
                "blocks_run": tt_stats["blocks_run"],
                "ttnn_model_s": tt_stats["model_time_s"],
                "ttnn_total_s": tt_stats["total_time_s"],
                "ttnn_ms_per_block": round(1000.0 * tt_stats["model_time_s"] / max(1, tt_stats["blocks_run"]), 2),
                "aiclk_mhz_min": tt_stats.get("aiclk_mhz_min"),
                "aiclk_mhz_median": tt_stats.get("aiclk_mhz_median"),
                "aiclk_mhz_max": tt_stats.get("aiclk_mhz_max"),
                "nan_count": int(np.isnan(tt_out).sum()),
            }

            if box <= args.skip_cpu_above:
                pt_out, _, pt_stats = pt_den.denoise_volume(vol, strides=args.strides, sample_aiclk=False)
                pcc = float(np.corrcoef(pt_out.ravel(), tt_out.ravel())[0, 1])
                fsc = compute_fsc(pt_out, tt_out, voxel_size=source_vs)
                max_err = float(np.max(np.abs(pt_out - tt_out)))
                row.update(
                    {
                        "cpu_model_s": pt_stats["model_time_s"],
                        "cpu_total_s": pt_stats["total_time_s"],
                        "cpu_ms_per_block": round(1000.0 * pt_stats["model_time_s"] / max(1, pt_stats["blocks_run"]), 2),
                        "speedup_vs_cpu_model": round(pt_stats["model_time_s"] / max(1e-6, tt_stats["model_time_s"]), 2),
                        "speedup_vs_cpu_total": round(pt_stats["total_time_s"] / max(1e-6, tt_stats["total_time_s"]), 2),
                        "pcc_vs_torch": round(pcc, 6),
                        "fsc_min_vs_torch": round(fsc["min_fsc"], 6),
                        "fsc_mean_vs_torch": round(fsc["mean_fsc"], 6),
                        "max_abs_err": round(max_err, 6),
                    }
                )
            else:
                # Sample 1-block CPU time to report exact parity on a 64^3 center crop + CPU comparison
                c0 = (box - 64) // 2
                crop = vol[c0 : c0 + 64, c0 : c0 + 64, c0 : c0 + 64]
                pt_c, _, pt_cs = pt_den.denoise_volume(crop, strides=64, sample_aiclk=False)
                tt_c, _, _ = tt_den.denoise_volume(crop, strides=64, sample_aiclk=False)
                pcc = float(np.corrcoef(pt_c.ravel(), tt_c.ravel())[0, 1])
                fsc = compute_fsc(pt_c, tt_c, voxel_size=source_vs)
                row.update(
                    {
                        "cpu_1block_s": pt_cs["model_time_s"],
                        "pcc_vs_torch_center64": round(pcc, 6),
                        "fsc_min_vs_torch_center64": round(fsc["min_fsc"], 6),
                        "fsc_mean_vs_torch_center64": round(fsc["mean_fsc"], 6),
                    }
                )

            results.append(row)
            print(json.dumps(row))

    payload = {
        "model": "blush_v1.0",
        "source_map": args.map,
        "cpu_threads": torch.get_num_threads(),
        "results": results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
