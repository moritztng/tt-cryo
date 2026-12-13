#!/usr/bin/env python3
"""Reproducible parity & throughput benchmark for Topaz, Topaz-Denoise, and ClassRanker on Blackhole.

Usage:
  TT_METAL_LOGGER_LEVEL=Warning TT_VISIBLE_DEVICES=2 \\
    python3 benchmarks/pick/benchmark_pick_denoise_rank.py \\
    --micrograph /path/to/micrograph.mrc \\
    --select-dir /path/to/Select/job009 \\
    --chip 2 --out results/pick_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tt_cryo.io.mrc import read_mrc
from tt_cryo.io.star import read_star
from tt_cryo.pick._common import (
    DEFAULT_L1_SMALL_SIZE,
    DEFAULT_TRACE_REGION_SIZE,
    AiclkSampler,
    compute_pcc,
    open_device,
)
from tt_cryo.pick.class_ranker import (
    TTNNClassRanker,
    load_torch_class_ranker,
    score_classes_torch,
)
from tt_cryo.pick.denoise import (
    TTNNTopazDenoiser,
    compute_psnr_ssim,
    denoise_micrograph,
    load_torch_denoiser,
)
from tt_cryo.pick.topaz import (
    TTNNTopazPicker,
    downsample_micrograph,
    load_torch_topaz,
    nms_2d,
    normalize_micrograph,
)


def _match_f1_iou(xy_a: np.ndarray, xy_b: np.ndarray, tol: float) -> tuple[float, float]:
    if len(xy_a) == 0 and len(xy_b) == 0:
        return 1.0, 1.0
    if len(xy_a) == 0 or len(xy_b) == 0:
        return 0.0, 0.0
    d2 = ((xy_a[:, None, :] - xy_b[None, :, :]) ** 2).sum(-1)
    matched: set[int] = set()
    tp = 0
    for i in range(len(xy_a)):
        j = int(np.argmin(d2[i]))
        if d2[i, j] <= tol * tol and j not in matched:
            matched.add(j)
            tp += 1
    f1 = 2.0 * tp / (len(xy_a) + len(xy_b))
    iou = tp / (len(xy_a) + len(xy_b) - tp)
    return float(f1), float(iou)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Topaz, Topaz-Denoise, and ClassRanker on Blackhole.")
    ap.add_argument("--micrograph", required=True, help="Real cryo-EM micrograph (.mrc).")
    ap.add_argument("--select-dir", required=True, help="RELION Select/job* directory with images.npy, features.npy, rank_model.star.")
    ap.add_argument("--chip", type=int, default=0, help="Blackhole chip index (default: 0).")
    ap.add_argument("--out", help="Optional JSON output path.")
    args = ap.parse_args()

    import ttnn

    img, hdr = read_mrc(args.micrograph)
    sel_dir = Path(args.select_dir)
    imgs_cr = np.load(sel_dir / "images.npy").astype(np.float32)
    feats_cr = np.load(sel_dir / "features.npy").astype(np.float32)

    results: dict[str, Any] = {
        "chip": args.chip,
        "micrograph": Path(args.micrograph).name,
        "micrograph_shape": list(img.shape),
        "voxel_size_angstrom": list(hdr.voxel_size),
    }

    dev = open_device(args.chip, l1_small_size=DEFAULT_L1_SMALL_SIZE, trace_region_size=DEFAULT_TRACE_REGION_SIZE)
    try:
        # 1. Topaz ResNet8 (dense scale=8 & strided scale=4)
        down8 = normalize_micrograph(downsample_micrograph(img, scale=8))
        down4 = normalize_micrograph(downsample_micrograph(img, scale=4))
        top_pt = load_torch_topaz("resnet8_u64")
        with torch.no_grad():
            t0 = time.perf_counter()
            sm_pt_d8 = top_pt(torch.from_numpy(down8)[None, None], mode="dense")[0, 0].numpy()
            cpu_d8_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            sm_pt_s4 = top_pt(torch.from_numpy(down4)[None, None], mode="strided")[0, 0].numpy()
            cpu_s4_s = time.perf_counter() - t0

        top_tt = TTNNTopazPicker(dev, model_name="resnet8_u64")
        # Dense s=8 warmup + parity + timed
        sm_tt_d8 = top_tt.score_micrograph(down8, mode="dense", phase_batch=2)
        ttnn.synchronize_device(dev)
        thr_d8 = float(np.percentile(sm_pt_d8, 99.5))
        xy_pt_d8, _ = nms_2d(sm_pt_d8, radius=8, threshold=thr_d8)
        xy_tt_d8, _ = nms_2d(sm_tt_d8, radius=8, threshold=thr_d8)
        f1_d8, iou_d8 = _match_f1_iou(xy_pt_d8, xy_tt_d8, tol=2.0)
        m8_batch = [down8, np.flip(down8, 0).copy(), np.flip(down8, 1).copy(), np.flip(down8, (0, 1)).copy()] * 2
        with AiclkSampler(args.chip) as clk:
            t0 = time.perf_counter()
            for _ in range(5):
                _ = top_tt.score_micrograph(down8, mode="dense", phase_batch=2)
            ttnn.synchronize_device(dev)
            tt_d8_s = (time.perf_counter() - t0) / 5
            _ = top_tt.score_batch(m8_batch, mode="dense")
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            for _ in range(5):
                _ = top_tt.score_batch(m8_batch, mode="dense")
            ttnn.synchronize_device(dev)
            tt_d8_b8_s = (time.perf_counter() - t1) / (5 * len(m8_batch))
        clk_d8 = clk.summary

        # Strided s=4 warmup + parity + timed
        sm_tt_s4 = top_tt.score_micrograph(down4, mode="strided")
        ttnn.synchronize_device(dev)
        thr_s4 = float(np.percentile(sm_pt_s4, 99.0))
        xy_pt_s4, _ = nms_2d(sm_pt_s4, radius=3, threshold=thr_s4)
        xy_tt_s4, _ = nms_2d(sm_tt_s4, radius=3, threshold=thr_s4)
        f1_s4, iou_s4 = _match_f1_iou(xy_pt_s4, xy_tt_s4, tol=1.5)
        with AiclkSampler(args.chip) as clk:
            t0 = time.perf_counter()
            for _ in range(10):
                _ = top_tt.score_micrograph(down4, mode="strided")
            ttnn.synchronize_device(dev)
            tt_s4_s = (time.perf_counter() - t0) / 10
            m4_batch = [down4, np.flip(down4, 0).copy(), np.flip(down4, 1).copy(), np.flip(down4, (0, 1)).copy()] * 2
            _ = top_tt.score_batch(m4_batch, mode="strided")
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            for _ in range(10):
                _ = top_tt.score_batch(m4_batch, mode="strided")
            ttnn.synchronize_device(dev)
            tt_s4_b8_s = (time.perf_counter() - t1) / (10 * len(m4_batch))
        clk_s4 = clk.summary
        top_tt.release_traces()

        results["topaz_resnet8_u64"] = {
            "dense_scale8": {
                "input_shape": list(down8.shape),
                "pcc": round(compute_pcc(sm_tt_d8, sm_pt_d8), 6),
                "pick_f1": round(f1_d8, 4),
                "pick_iou": round(iou_d8, 4),
                "picks_pt": int(len(xy_pt_d8)),
                "picks_tt": int(len(xy_tt_d8)),
                "ttnn_ms_per_mic": round(tt_d8_s * 1000, 2),
                "ttnn_mic_per_sec": round(1.0 / tt_d8_s, 2),
                "ttnn_batch8_ms_per_mic": round(tt_d8_b8_s * 1000, 2),
                "ttnn_batch8_mic_per_sec": round(1.0 / tt_d8_b8_s, 2),
                "cpu_ms_per_mic": round(cpu_d8_s * 1000, 2),
                "cpu_mic_per_sec": round(1.0 / cpu_d8_s, 2),
                "speedup_vs_cpu": round(cpu_d8_s / tt_d8_s, 2),
                "aiclk_mhz": clk_d8,
            },
            "strided_scale4": {
                "input_shape": list(down4.shape),
                "pcc": round(compute_pcc(sm_tt_s4, sm_pt_s4), 6),
                "pick_f1": round(f1_s4, 4),
                "pick_iou": round(iou_s4, 4),
                "picks_pt": int(len(xy_pt_s4)),
                "picks_tt": int(len(xy_tt_s4)),
                "ttnn_ms_per_mic": round(tt_s4_s * 1000, 2),
                "ttnn_mic_per_sec": round(1.0 / tt_s4_s, 2),
                "ttnn_batch8_ms_per_mic": round(tt_s4_b8_s * 1000, 2),
                "ttnn_batch8_mic_per_sec": round(1.0 / tt_s4_b8_s, 2),
                "cpu_ms_per_mic": round(cpu_s4_s * 1000, 2),
                "cpu_mic_per_sec": round(1.0 / cpu_s4_s, 2),
                "speedup_vs_cpu": round(cpu_s4_s / tt_s4_s, 2),
                "aiclk_mhz": clk_s4,
            },
        }

        # 2. Topaz-Denoise (unet & unet-small)
        crop = img[:777, :733].astype(np.float32)
        den_results: dict[str, Any] = {}
        for mname in ("unet", "unet-small"):
            net_d = load_torch_denoiser(mname)
            t0 = time.perf_counter()
            ref_c = denoise_micrograph(crop, net_d, patch_size=512, padding=96)
            cpu_4p_s = time.perf_counter() - t0

            eng_d = TTNNTopazDenoiser(dev, model_name=mname)
            tt_c = denoise_micrograph(crop, eng_d, patch_size=512, padding=96)
            ttnn.synchronize_device(dev)
            pcc_d = compute_pcc(tt_c, ref_c)
            psnr_d, ssim_d = compute_psnr_ssim(ref_c, tt_c)

            # Warmup 2-CQ traces for default 1280+96 tile before timing steady-state micrograph
            _ = denoise_micrograph(img, eng_d, patch_size=1280, padding=96)
            ttnn.synchronize_device(dev)
            with AiclkSampler(args.chip) as clk:
                t0 = time.perf_counter()
                for _ in range(3):
                    _ = denoise_micrograph(img, eng_d, patch_size=1280, padding=96)
                ttnn.synchronize_device(dev)
                tt_full_s = (time.perf_counter() - t0) / 3
            clk_1024 = clk.summary
            _ = denoise_micrograph(img, eng_d, patch_size=512, padding=96)
            ttnn.synchronize_device(dev)
            with AiclkSampler(args.chip) as clk512:
                t0 = time.perf_counter()
                _ = denoise_micrograph(img, eng_d, patch_size=512, padding=96)
                ttnn.synchronize_device(dev)
                tt_full_512_s = time.perf_counter() - t0
            eng_d.release_traces()
            den_results[mname] = {
                "crop_shape": list(crop.shape),
                "pcc": round(pcc_d, 6),
                "psnr_db": round(psnr_d, 2),
                "ssim": round(ssim_d, 6),
                "full_shape": list(img.shape),
                "patch_size": 1280,
                "padding": 96,
                "ttnn_full_s": round(tt_full_s, 3),
                "ttnn_mic_per_sec": round(1.0 / tt_full_s, 3),
                "ttnn_full_512_s": round(tt_full_512_s, 3),
                "ttnn_mic_per_sec_512": round(1.0 / tt_full_512_s, 3),
                "cpu_est_full_s": round(cpu_4p_s * 16.0, 2),
                "speedup_vs_cpu": round((cpu_4p_s * 16.0) / tt_full_s, 2),
                "aiclk_mhz": clk_1024,
                "aiclk_mhz_512": clk512.summary,
            }
        results["topaz_denoise"] = den_results

        # 3. RELION ClassRanker v1.0
        net_cr = load_torch_class_ranker()
        t0 = time.perf_counter()
        cr_pt = score_classes_torch(imgs_cr, feats_cr, model=net_cr)
        cpu_cr_s = time.perf_counter() - t0

        eng_cr = TTNNClassRanker(dev)
        cr_tt = eng_cr.score_batch(imgs_cr, feats_cr)
        ttnn.synchronize_device(dev)

        rm_path = sel_dir / "rank_model.star"
        relion_pcc = None
        if rm_path.is_file():
            rm = read_star(rm_path)["model_classes"]
            rel_s = np.array([float(r["_rlnClassScore"]) for r in rm.rows if float(r["_rlnClassScore"]) > -900.0])
            if len(rel_s) == len(cr_tt):
                relion_pcc = round(compute_pcc(cr_tt, rel_s), 6)

        imgs64 = np.concatenate([imgs_cr, imgs_cr[: max(0, 64 - len(imgs_cr))]], axis=0)[:64]
        feats64 = np.concatenate([feats_cr, feats_cr[: max(0, 64 - len(feats_cr))]], axis=0)[:64]
        imgs64_stream = np.concatenate([imgs64] * 30, axis=0)
        feats64_stream = np.concatenate([feats64] * 30, axis=0)
        imgs128_stream = np.concatenate([imgs64] * 60, axis=0)
        feats128_stream = np.concatenate([feats64] * 60, axis=0)
        imgs256_stream = np.concatenate([imgs64] * 80, axis=0)
        feats256_stream = np.concatenate([feats64] * 80, axis=0)

        _ = eng_cr.score_batch(imgs64_stream[:128], feats64_stream[:128], chunk_size=64)
        ttnn.synchronize_device(dev)
        with AiclkSampler(args.chip) as clk:
            t0 = time.perf_counter()
            for _ in range(3):
                _ = eng_cr.score_batch(imgs64_stream, feats64_stream, chunk_size=64)
            ttnn.synchronize_device(dev)
            tt_cr_batch_s = (time.perf_counter() - t0) / 90

            _ = eng_cr.score_batch(imgs128_stream[:256], feats128_stream[:256], chunk_size=128)
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            for _ in range(3):
                _ = eng_cr.score_batch(imgs128_stream, feats128_stream, chunk_size=128)
            ttnn.synchronize_device(dev)
            tt_cr_b128_s = (time.perf_counter() - t1) / 90

            _ = eng_cr.score_batch(imgs256_stream[:512], feats256_stream[:512], chunk_size=256)
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            for _ in range(3):
                _ = eng_cr.score_batch(imgs256_stream, feats256_stream, chunk_size=256)
            ttnn.synchronize_device(dev)
            tt_cr_b256_s = (time.perf_counter() - t2) / 60
        eng_cr.release_traces()
        results["class_ranker_v1"] = {
            "num_classes_eval": int(len(imgs_cr)),
            "pcc_vs_pytorch": round(compute_pcc(cr_tt, cr_pt), 6),
            "pcc_vs_relion_golden": relion_pcc,
            "max_abs_diff": round(float(np.abs(cr_tt - cr_pt).max()), 6),
            "sel_match_0_5": bool(([i for i, s in enumerate(cr_pt) if s >= 0.5]) == ([i for i, s in enumerate(cr_tt) if s >= 0.5])),
            "sel_match_0_15": bool(([i for i, s in enumerate(cr_pt) if s >= 0.15]) == ([i for i, s in enumerate(cr_tt) if s >= 0.15])),
            "ttnn_ms_per_64_classes": round(tt_cr_batch_s * 1000, 2),
            "ttnn_classes_per_sec": round(64.0 / tt_cr_batch_s, 1),
            "ttnn_ms_per_128_classes": round(tt_cr_b128_s * 1000, 2),
            "ttnn_classes_per_sec_b128": round(128.0 / tt_cr_b128_s, 1),
            "ttnn_ms_per_256_classes": round(tt_cr_b256_s * 1000, 2),
            "ttnn_classes_per_sec_b256": round(256.0 / tt_cr_b256_s, 1),
            "cpu_classes_per_sec": round(len(imgs_cr) / cpu_cr_s, 1),
            "speedup_vs_cpu": round((64.0 / tt_cr_batch_s) / (len(imgs_cr) / cpu_cr_s), 2),
            "aiclk_mhz": clk.summary,
        }
    finally:
        ttnn.close_device(dev)

    # Direct A100 SXM4 (1410 MHz) comparison & per-dollar ratios (DGX A100/QB2 = 8.75x, A100 PCIe/QB2 = 4.00x; $2,500/chip in a $10,000 QuietBox)
    dgx_ratio = 8.75
    pcie_ratio = 4.0
    s4_bh = results["topaz_resnet8_u64"]["strided_scale4"]["ttnn_batch8_mic_per_sec"]
    d8_bh = results["topaz_resnet8_u64"]["dense_scale8"]["ttnn_batch8_mic_per_sec"]
    den_u_bh = results["topaz_denoise"]["unet"]["ttnn_full_s"]
    den_s_bh = results["topaz_denoise"]["unet-small"]["ttnn_full_s"]
    cr_b64_bh = results["class_ranker_v1"]["ttnn_classes_per_sec"]
    cr_b128_bh = results["class_ranker_v1"]["ttnn_classes_per_sec_b128"]
    cr_b256_bh = results["class_ranker_v1"]["ttnn_classes_per_sec_b256"]
    results["a100_comparison"] = {
        "pricing_anchors": {"dgx_a100_over_qb2_chip": 8.75, "a100_pcie_over_qb2_chip": 4.0},
        "topaz_strided_s4": {
            "bh_wave1_mic_s": 43.32, "bh_wave2_b8_mic_s": s4_bh,
            "a100_stock_mic_s": 70.04, "a100_best_fp16_b8_mic_s": 312.43,
            "raw_vs_a100_stock": round(s4_bh / 70.04, 3),
            "raw_vs_a100_best": round(s4_bh / 312.43, 3),
            "perf_per_dollar_dgx_vs_a100_best": round((s4_bh / 312.43) * dgx_ratio, 2),
            "perf_per_dollar_pcie_vs_a100_stock": round((s4_bh / 70.04) * pcie_ratio, 2),
        },
        "topaz_dense_s8": {
            "bh_wave1_mic_s": 8.83, "bh_wave2_mic_s": d8_bh,
            "a100_stock_mic_s": 22.93, "a100_best_bf16_b8_mic_s": 132.43,
            "raw_vs_a100_stock": round(d8_bh / 22.93, 3),
            "raw_vs_a100_best": round(d8_bh / 132.43, 3),
            "perf_per_dollar_dgx_vs_a100_stock": round((d8_bh / 22.93) * dgx_ratio, 2),
            "perf_per_dollar_dgx_vs_a100_best": round((d8_bh / 132.43) * dgx_ratio, 2),
        },
        "topaz_denoise_unet": {
            "bh_wave1_s": 1.541, "bh_wave2_s": den_u_bh,
            "a100_stock_s": 1.864, "a100_best_fullframe_fp16_s": 0.373,
            "raw_vs_a100_stock": round(1.864 / den_u_bh, 2),
            "raw_vs_a100_best": round(0.373 / den_u_bh, 3),
            "perf_per_dollar_dgx_vs_a100_best": round((0.373 / den_u_bh) * dgx_ratio, 2),
            "perf_per_dollar_pcie_vs_a100_best": round((0.373 / den_u_bh) * pcie_ratio, 2),
        },
        "topaz_denoise_unet_small": {
            "bh_wave1_s": 1.539, "bh_wave2_s": den_s_bh,
            "a100_stock_s": 1.814, "a100_best_fullframe_fp16_s": 0.359,
            "raw_vs_a100_stock": round(1.814 / den_s_bh, 2),
            "raw_vs_a100_best": round(0.359 / den_s_bh, 3),
            "perf_per_dollar_dgx_vs_a100_best": round((0.359 / den_s_bh) * dgx_ratio, 2),
            "perf_per_dollar_pcie_vs_a100_best": round((0.359 / den_s_bh) * pcie_ratio, 2),
        },
        "class_ranker_v1": {
            "bh_wave1_b64_cls_s": 22324.0, "bh_wave2_b64_cls_s": cr_b64_bh,
            "bh_wave2_b128_cls_s": cr_b128_bh, "bh_wave2_b256_cls_s": cr_b256_bh,
            "a100_stock_b64_cls_s": 52133.0, "a100_best_b64_cls_s": 67955.0, "a100_best_b256_cls_s": 139125.0,
            "raw_vs_a100_best_b64": round(cr_b64_bh / 67955.0, 3),
            "perf_per_dollar_dgx_vs_a100_best_b64": round((cr_b64_bh / 67955.0) * dgx_ratio, 2),
            "perf_per_dollar_pcie_vs_a100_best_b64": round((cr_b64_bh / 67955.0) * pcie_ratio, 2),
            "perf_per_dollar_dgx_vs_a100_best_b256": round((cr_b256_bh / 139125.0) * dgx_ratio, 2),
        },
    }
    payload = json.dumps(results, indent=2)
    print(payload)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
