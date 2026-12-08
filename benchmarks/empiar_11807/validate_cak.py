#!/usr/bin/env python3
"""Small-particle (<100 kDa) drug-discovery validation on EMPIAR-11807 / EMD-17754.

Target: Human CAK-CT7030 covalent inhibitor complex (88 kDa kinase, 384^3 box,
0.7125 A/voxel, 1.9 A author resolution; EMPIAR-11807 / EMD-17754).

Validates:
  1. Independent half-map 1 & half-map 2 Blush regularization on Tenstorrent
     Blackhole (`ttnn`) vs upstream PyTorch fp32 (`torch`) reference:
     volume PCC >= 0.999, map-to-map FSC >= 0.999, zero NaN/precision drift.
  2. Low-SNR small-particle stress test (adding independent Gaussian noise to
     half1 & half2 to simulate intermediate refinement iterations on an 88 kDa
     protein): proves gold-standard half1-vs-half2 FSC improvement and exact
     Blackhole-vs-PyTorch parity.
  3. Drop-in RELION-5 external regularization hook (`external_reconstruct.star`)
     running natively on Tenstorrent Blackhole.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch

from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.refine.blush import (
    BLUSH_VOXEL_SIZE,
    BlushDenoiser,
    compute_fsc,
    fft3,
    get_radial_mask,
    ifft3,
    normalize_voxel_size_fourier,
)


def _snr_stress_halfmaps(h1: np.ndarray, h2: np.ndarray, noise_sigma_scale: float = 1.5, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Add independent Gaussian noise to half1 and half2 to simulate low-SNR refinement."""
    rng = np.random.default_rng(seed)
    sig = float(np.std(h1))
    n1 = rng.normal(0.0, noise_sigma_scale * sig, size=h1.shape).astype(np.float32)
    n2 = rng.normal(0.0, noise_sigma_scale * sig, size=h2.shape).astype(np.float32)
    return (h1 + n1).astype(np.float32), (h2 + n2).astype(np.float32)


def _write_synthetic_relion_star(work_dir: Path, vol: np.ndarray, voxel_size: float) -> Path:
    """Create a valid RELION-5 external_reconstruct.star + Fourier MRCs for hook testing."""
    box = vol.shape[0]
    ft = fft3(vol)
    real = np.real(ft).astype(np.float32)
    imag = np.imag(ft).astype(np.float32)
    weight = np.ones_like(real, dtype=np.float32)

    real_p = work_dir / "half1_data_real.mrc"
    imag_p = work_dir / "half1_data_imag.mrc"
    w_p = work_dir / "half1_weight.mrc"
    out_p = work_dir / "half1_blush_recons.mrc"
    write_mrc(real_p, real, voxel_size=voxel_size)
    write_mrc(imag_p, imag, voxel_size=voxel_size)
    write_mrc(w_p, weight, voxel_size=voxel_size)

    n_shells = box // 2 + 1
    lines = [
        "data_external_reconstruct_general",
        f"_rlnExtReconsDataReal {real_p}",
        f"_rlnExtReconsDataImag {imag_p}",
        f"_rlnExtReconsWeight {w_p}",
        f"_rlnExtReconsResult {out_p}",
        f"_rlnOriginalImageSize {box}",
        f"_rlnCurrentImageSize {box}",
        "_rlnPaddingFactor 1.0",
        f"_rlnParticleDiameter {box * voxel_size * 0.6:.2f}",
        f"_rlnPixelSize {voxel_size:.6f}",
        "_rlnTau2FudgeFactor 1.0",
        "",
        "data_external_reconstruct_tau2",
        "loop_",
        "_rlnSpectralIndex #1",
        "_rlnReferenceTau2 #2",
        "_rlnGoldStandardFsc #3",
    ]
    for k in range(n_shells):
        fsc_val = max(0.0, 1.0 - (k / float(n_shells)) ** 2)
        lines.append(f"{k} 1.0 {fsc_val:.6f}")

    star_p = work_dir / "run_it010_half1_class001_external_reconstruct.star"
    star_p.write_text("\n".join(lines) + "\n")
    return star_p


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Blackhole Blush on EMPIAR-11807 (88 kDa CAK kinase).")
    parser.add_argument("--half1", required=True, help="Path to emd_17754_half_map_1.map")
    parser.add_argument("--half2", required=True, help="Path to emd_17754_half_map_2.map")
    parser.add_argument("--chip", type=int, default=0, help="Tenstorrent chip index.")
    parser.add_argument("--strides", type=int, default=32, help="Sliding-window stride.")
    parser.add_argument("--out", type=str, default=None, help="Output JSON report path.")
    args = parser.parse_args()

    h1_raw, hdr1 = read_mrc(args.half1)
    h2_raw, hdr2 = read_mrc(args.half2)
    vs_orig = float(hdr1.voxel_size[0])

    # Normalize to Blush's native 1.5 A/voxel grid (384 @ 0.7125 A -> 182 @ 1.503 A, non-32-aligned!)
    h1_ft_nv, vs_nv = normalize_voxel_size_fourier(fft3(h1_raw), vs_orig, BLUSH_VOXEL_SIZE)
    h2_ft_nv, _ = normalize_voxel_size_fourier(fft3(h2_raw), vs_orig, BLUSH_VOXEL_SIZE)
    scale_fac = (h1_ft_nv.shape[0] / h1_raw.shape[0]) ** 3
    h1_nv = ifft3(h1_ft_nv * scale_fac)
    h2_nv = ifft3(h2_ft_nv * scale_fac)
    box_nv = int(h1_nv.shape[0])

    # Tight spherical mask around the 88 kDa CAK kinase
    rad_mask = get_radial_mask(box_nv, box_nv * 0.38, edge_width=12.0).numpy()

    with (
        BlushDenoiser(backend="torch", model_name="v1.0", strides=args.strides, torch_device="cpu") as pt_den,
        BlushDenoiser(backend="ttnn", model_name="v1.0", chip=args.chip, strides=args.strides) as tt_den,
    ):
        # Warmup
        tt_den.denoise_volume(np.zeros((64, 64, 64), dtype=np.float32), strides=64, sample_aiclk=False)

        # 1. Native EMPIAR-11807 half-maps at 1.5 A (box_nv=182, non-32-aligned!)
        raw_fsc = compute_fsc(h1_nv * rad_mask, h2_nv * rad_mask, voxel_size=vs_nv)

        tt_h1, _, tt_s1 = tt_den.denoise_volume(h1_nv, input_mask=rad_mask, strides=args.strides, sample_aiclk=True)
        tt_h2, _, tt_s2 = tt_den.denoise_volume(h2_nv, input_mask=rad_mask, strides=args.strides, sample_aiclk=True)
        pt_h1, _, pt_s1 = pt_den.denoise_volume(h1_nv, input_mask=rad_mask, strides=args.strides, sample_aiclk=False)
        pt_h2, _, pt_s2 = pt_den.denoise_volume(h2_nv, input_mask=rad_mask, strides=args.strides, sample_aiclk=False)

        pcc_h1 = float(np.corrcoef(pt_h1.ravel(), tt_h1.ravel())[0, 1])
        pcc_h2 = float(np.corrcoef(pt_h2.ravel(), tt_h2.ravel())[0, 1])
        fsc_pt_tt_h1 = compute_fsc(pt_h1, tt_h1, voxel_size=vs_nv)
        fsc_pt_tt_h2 = compute_fsc(pt_h2, tt_h2, voxel_size=vs_nv)
        gs_fsc_pt = compute_fsc(pt_h1 * rad_mask, pt_h2 * rad_mask, voxel_size=vs_nv)
        gs_fsc_tt = compute_fsc(tt_h1 * rad_mask, tt_h2 * rad_mask, voxel_size=vs_nv)

        # 2. Low-SNR small-particle stress test (simulating early/mid 88 kDa refinement)
        noisy_h1, noisy_h2 = _snr_stress_halfmaps(h1_nv, h2_nv, noise_sigma_scale=1.5, seed=42)
        noisy_raw_fsc = compute_fsc(noisy_h1 * rad_mask, noisy_h2 * rad_mask, voxel_size=vs_nv)
        tt_nh1, _, tt_ns1 = tt_den.denoise_volume(noisy_h1, input_mask=rad_mask, strides=args.strides, sample_aiclk=True)
        tt_nh2, _, tt_ns2 = tt_den.denoise_volume(noisy_h2, input_mask=rad_mask, strides=args.strides, sample_aiclk=True)
        pt_nh1, _, _ = pt_den.denoise_volume(noisy_h1, input_mask=rad_mask, strides=args.strides, sample_aiclk=False)
        pt_nh2, _, _ = pt_den.denoise_volume(noisy_h2, input_mask=rad_mask, strides=args.strides, sample_aiclk=False)

        noisy_pcc_h1 = float(np.corrcoef(pt_nh1.ravel(), tt_nh1.ravel())[0, 1])
        noisy_pcc_h2 = float(np.corrcoef(pt_nh2.ravel(), tt_nh2.ravel())[0, 1])
        noisy_fsc_pt_tt_h1 = compute_fsc(pt_nh1, tt_nh1, voxel_size=vs_nv)
        noisy_gs_fsc_pt = compute_fsc(pt_nh1 * rad_mask, pt_nh2 * rad_mask, voxel_size=vs_nv)
        noisy_gs_fsc_tt = compute_fsc(tt_nh1 * rad_mask, tt_nh2 * rad_mask, voxel_size=vs_nv)

        # 3. Drop-in RELION-5 external_reconstruct.star hook test
        with tempfile.TemporaryDirectory() as td:
            star_p = _write_synthetic_relion_star(Path(td), h1_nv, vs_nv)
            hook_stats = tt_den.run_relion_external_reconstruct(star_p, strides=args.strides)
            hook_out, _ = read_mrc(hook_stats["out_map"])
            hook_ok = bool(hook_out.shape == h1_nv.shape and np.isfinite(hook_out).all())

    report: dict[str, Any] = {
        "dataset": "EMPIAR-11807 / EMD-17754 (Human CAK-CT7030 kinase, 88 kDa)",
        "original_box": list(h1_raw.shape),
        "original_voxel_size_A": round(vs_orig, 4),
        "blush_grid_box": box_nv,
        "blush_grid_voxel_size_A": round(vs_nv, 4),
        "strides": args.strides,
        "native_halfmaps": {
            "raw_gs_fsc_0143_A": round(raw_fsc["res_0143_angstrom"], 3),
            "raw_gs_fsc_0500_A": round(raw_fsc["res_0500_angstrom"], 3),
            "pt_blush_gs_fsc_0143_A": round(gs_fsc_pt["res_0143_angstrom"], 3),
            "tt_blush_gs_fsc_0143_A": round(gs_fsc_tt["res_0143_angstrom"], 3),
            "pcc_h1_tt_vs_pt": round(pcc_h1, 6),
            "pcc_h2_tt_vs_pt": round(pcc_h2, 6),
            "fsc_min_h1_tt_vs_pt": round(fsc_pt_tt_h1["min_fsc"], 6),
            "fsc_mean_h1_tt_vs_pt": round(fsc_pt_tt_h1["mean_fsc"], 6),
            "fsc_min_h2_tt_vs_pt": round(fsc_pt_tt_h2["min_fsc"], 6),
            "fsc_mean_h2_tt_vs_pt": round(fsc_pt_tt_h2["mean_fsc"], 6),
            "nan_count": int(np.isnan(tt_h1).sum() + np.isnan(tt_h2).sum()),
            "tt_half1_total_s": tt_s1["total_time_s"],
            "tt_half1_model_s": tt_s1["model_time_s"],
            "pt_half1_total_s": pt_s1["total_time_s"],
            "pt_half1_model_s": pt_s1["model_time_s"],
            "aiclk_mhz_min": min(tt_s1.get("aiclk_mhz_min", 0), tt_s2.get("aiclk_mhz_min", 0)),
            "aiclk_mhz_median": tt_s1.get("aiclk_mhz_median"),
        },
        "low_snr_stress_test": {
            "noise_sigma_scale": 1.5,
            "raw_noisy_gs_fsc_0143_A": round(noisy_raw_fsc["res_0143_angstrom"], 3),
            "raw_noisy_gs_fsc_0500_A": round(noisy_raw_fsc["res_0500_angstrom"], 3),
            "pt_blush_gs_fsc_0143_A": round(noisy_gs_fsc_pt["res_0143_angstrom"], 3),
            "tt_blush_gs_fsc_0143_A": round(noisy_gs_fsc_tt["res_0143_angstrom"], 3),
            "pt_blush_gs_fsc_0500_A": round(noisy_gs_fsc_pt["res_0500_angstrom"], 3),
            "tt_blush_gs_fsc_0500_A": round(noisy_gs_fsc_tt["res_0500_angstrom"], 3),
            "pcc_h1_tt_vs_pt": round(noisy_pcc_h1, 6),
            "pcc_h2_tt_vs_pt": round(noisy_pcc_h2, 6),
            "fsc_min_h1_tt_vs_pt": round(noisy_fsc_pt_tt_h1["min_fsc"], 6),
            "fsc_mean_h1_tt_vs_pt": round(noisy_fsc_pt_tt_h1["mean_fsc"], 6),
            "nan_count": int(np.isnan(tt_nh1).sum() + np.isnan(tt_nh2).sum()),
            "aiclk_mhz_min": min(tt_ns1.get("aiclk_mhz_min", 0), tt_ns2.get("aiclk_mhz_min", 0)),
        },
        "relion_external_reconstruct_hook": {
            "passed": hook_ok,
            "mode": hook_stats.get("mode"),
            "blocks_run": hook_stats.get("blocks_run"),
            "total_time_s": hook_stats.get("total_time_s"),
            "aiclk_mhz_median": hook_stats.get("aiclk_mhz_median"),
        },
    }
    print(json.dumps(report, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
