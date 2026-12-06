#!/usr/bin/env python3
"""Fair, reproducible 1x NVIDIA H100 benchmark suite for all tt-cryo algorithms.

Measures BOTH stock upstream (default fp32 / default flags) AND best fair GPU mode
(fp16/bf16 autocast, TF32, cuDNN benchmark, optimal batching, full-frame vs tiled,
RELION --gpu tuned) across all workloads plus native UCSF MotionCor3 CUDA on
synthetic MRC and real Falcon 4 EER movies (capturing CUDA trajectories and
dose-weighted MRC parity references):

  1. 2D FFT box=256 & large 2D FFT (512..5760x4092, rfft2/irfft2/c2c fp32 & fp16)
  2. RELION ClassRanker v1.0 (B=64/128/256)
  3. Topaz resnet8_u64 (strided scale=4 & dense scale=8 on 3838x3710 micrograph)
  4. Topaz-Denoise (unet & unet-small on full 3838x3710 micrograph)
  5. Blush 3D U-Net (128^3, 192^3, 256^3, 360^3, EMPIAR-11807 182^3 + external hook)
  6. Native UCSF MotionCor3 CUDA (synthetic K2/4k/K3 MRC + real Falcon 4 EMPIAR-10424 EER)
  7. RELION-5 CUDA (Class2D EM & VDAM, Class3D 40 A & 15 A, InitialModel, Refine3D MPI)
  8. Bayesian Polishing & CTF Refinement (host CPU timing on H100 node; RELION-5 has no CUDA kernel)

All timed loops run warm (n >= 3 steady runs), report median / min / max, verify
numerical parity (PCC >= 0.999 vs fp32 reference), and sample nvidia-smi clocks/power.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.pick._common import compute_pcc
from tt_cryo.pick.class_ranker import load_torch_class_ranker
from tt_cryo.pick.denoise import (
    compute_psnr_ssim,
    denoise_micrograph,
    load_torch_denoiser,
)
from tt_cryo.pick.topaz import (
    downsample_micrograph,
    load_torch_topaz,
    normalize_micrograph,
)
from tt_cryo.refine.blush import (
    BLUSH_VOXEL_SIZE,
    BlushDenoiser,
    compute_fsc,
    fft3,
    get_local_std,
    get_radial_mask,
    ifft3,
    make_weight_box,
    normalize_voxel_size_fourier,
    pad_volume_for_blocks,
    rescale_fourier,
    scanning_block_coords,
    slice_volume_from_pad,
)


class NvidiaSmiSampler:
    """Sample SM clock (MHz) and power draw (W) via nvidia-smi in a background thread."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.sm_clocks: list[float] = []
        self.powers_w: list[float] = []
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def __enter__(self) -> "NvidiaSmiSampler":
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=clocks.sm,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                ).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 2:
                    self.sm_clocks.append(float(parts[0]))
                    self.powers_w.append(float(parts[1]))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=3)

    @property
    def summary(self) -> dict[str, Any]:
        if not self.sm_clocks:
            return {"n_samples": 0}
        return {
            "n_samples": len(self.sm_clocks),
            "sm_clk_min_mhz": round(min(self.sm_clocks), 1),
            "sm_clk_med_mhz": round(statistics.median(self.sm_clocks), 1),
            "sm_clk_max_mhz": round(max(self.sm_clocks), 1),
            "power_min_w": round(min(self.powers_w), 1),
            "power_med_w": round(statistics.median(self.powers_w), 1),
            "power_max_w": round(max(self.powers_w), 1),
        }


def collect_system_info() -> dict[str, Any]:
    gpu_raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,memory.total,driver_version,pstate,clocks.max.sm,clocks.max.mem,power.limit",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in gpu_raw.splitlines()[0].split(",")]
    cpu_model = "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gb = 0.0
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                mem_gb = round(int(ln.split()[1]) / (1024 * 1024), 1)
                break
    except OSError:
        pass
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": parts[0] if len(parts) > 0 else "unknown",
        "gpu_vram": parts[1] if len(parts) > 1 else "unknown",
        "driver_version": parts[2] if len(parts) > 2 else "unknown",
        "pstate": parts[3] if len(parts) > 3 else "unknown",
        "max_sm_clock": parts[4] if len(parts) > 4 else "unknown",
        "max_mem_clock": parts[5] if len(parts) > 5 else "unknown",
        "power_limit": parts[6] if len(parts) > 6 else "unknown",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "ram_gb": mem_gb,
        "platform": platform.platform(),
    }


def _stats(times: list[float], unit_scale: float = 1.0) -> dict[str, float]:
    vals = [t * unit_scale for t in times]
    return {
        "median": round(statistics.median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "n": len(vals),
    }


def _set_fp32_strict(enabled: bool) -> None:
    """When enabled=True, match stock PyTorch fp32 (no TF32, no cudnn benchmark)."""
    torch.backends.cuda.matmul.allow_tf32 = not enabled
    torch.backends.cudnn.allow_tf32 = not enabled
    torch.backends.cudnn.benchmark = not enabled


def make_subset_star(src: Path, dst: Path, n_particles: int) -> None:
    lines = src.read_text().splitlines()
    out, in_part, count = [], False, 0
    for ln in lines:
        out.append(ln)
        s = ln.strip()
        if s == "data_particles":
            in_part = True
        elif in_part and s and not s.startswith(("_", "loop_", "#")):
            count += 1
            if count >= n_particles:
                break
    dst.write_text("\n".join(out) + "\n")


# ---------------------------------------------------------------------------
# 1-3. RELION-5 CUDA Benchmarks
# ---------------------------------------------------------------------------
def bench_relion(relion_bin: Path, tutorial_dir: Path, work_dir: Path, n_runs: int = 3) -> dict[str, Any]:
    out: dict[str, Any] = {}
    star_dir = work_dir / "relion_stars"
    star_dir.mkdir(parents=True, exist_ok=True)

    p200_256 = star_dir / "p200_box256.star"
    p400_256 = star_dir / "p400_box256.star"
    p1000_256 = star_dir / "p1000_box256.star"
    p500_c2d = star_dir / "p500_c2d_64.star"
    p500_3d = star_dir / "p500_3d_64.star"
    make_subset_star(tutorial_dir / "Extract/job018/particles.star", p200_256, 200)
    make_subset_star(tutorial_dir / "Extract/job018/particles.star", p400_256, 400)
    make_subset_star(tutorial_dir / "Extract/job018/particles.star", p1000_256, 1000)
    make_subset_star(tutorial_dir / "Extract/job007/particles.star", p500_c2d, 500)
    make_subset_star(tutorial_dir / "Select/job014/particles.star", p500_3d, 500)

    n_cpus = min(16, os.cpu_count() or 8)
    refine_exe = str(relion_bin / "relion_refine")
    refine_mpi_exe = str(relion_bin / "relion_refine_mpi")

    def run_relion_case(
        name: str,
        base_args: list[str],
        mode_flags: list[str],
        mpi_ranks: int = 1,
        runs: int = n_runs,
    ) -> dict[str, Any]:
        times: list[float] = []
        with NvidiaSmiSampler(0.5) as smi:
            # 1 warmup + `runs` timed runs (for fast jobs; reuse warmup if job > 45s)
            for idx in range(runs + 1):
                run_dir = work_dir / f"rl_{name}_{idx}"
                run_dir.mkdir(parents=True, exist_ok=True)
                if mpi_ranks > 1:
                    cmd = [
                        "mpirun",
                        "--allow-run-as-root",
                        "-np",
                        str(mpi_ranks),
                        refine_mpi_exe,
                        "--o",
                        str(run_dir / "run"),
                    ] + base_args + mode_flags
                else:
                    cmd = [refine_exe, "--o", str(run_dir / "run")] + base_args + mode_flags
                t0 = time.perf_counter()
                p = subprocess.run(
                    cmd,
                    cwd=str(tutorial_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=600,
                )
                dt = time.perf_counter() - t0
                if p.returncode != 0:
                    return {
                        "error": f"rc={p.returncode}",
                        "tail": p.stdout[-1000:],
                        "cmd": " ".join(cmd),
                    }
                if idx > 0:
                    times.append(dt)
                # Clean heavy iteration files immediately to keep disk small
                for f in run_dir.glob("*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                if idx == 0 and dt > 60.0 and runs > 3:
                    break
        st = _stats(times)
        st["smi"] = smi.summary
        st["flags"] = " ".join(mode_flags)
        print(f"[RELION {name}] med={st['median']:.2f}s (min={st['min']:.2f}, max={st['max']:.2f}) sm_clk={smi.summary.get('sm_clk_med_mhz')}", flush=True)
        return st

    # Sweep optimal --j for GPU on Class2D 256px 200ptcls (stock vs best tuned)
    c2d_200_base = [
        "--i", str(p200_256), "--iter", "2", "--K", "50", "--pad", "2", "--ctf",
        "--tau2_fudge", "2", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--psi_step", "6",
        "--offset_range", "5", "--offset_step", "2",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    stock_gpu = ["--gpu", "", "--j", str(min(4, n_cpus)), "--pool", "30"]
    # Test j=4 vs j=8 with --pool 100 --preread_images to pick best fair GPU config
    best_j = min(4, n_cpus)
    best_t = 1e9
    j_sweep: dict[str, float] = {}
    for j_cand in sorted({min(4, n_cpus), min(8, n_cpus), min(16, n_cpus)}):
        r = run_relion_case(
            f"sweep_j{j_cand}",
            c2d_200_base,
            ["--gpu", "", "--j", str(j_cand), "--pool", "100", "--preread_images"],
            runs=1,
        )
        if "median" in r:
            j_sweep[f"j{j_cand}"] = r["median"]
            if r["median"] < best_t:
                best_t = r["median"]
                best_j = j_cand
    tuned_gpu = ["--gpu", "", "--j", str(best_j), "--pool", "100", "--preread_images"]
    out["gpu_j_sweep_c2d_200"] = {"sweep_s": j_sweep, "best_j": best_j}

    # 1a. Class2D EM 256px K=50 200 ptcls 2 iters
    out["class2d_em_256_k50_200"] = {
        "stock_gpu": run_relion_case("c2d_em_200_stock", c2d_200_base, stock_gpu),
        "best_fair_gpu": run_relion_case("c2d_em_200_fair", c2d_200_base, tuned_gpu),
    }

    # 1b. Class2D EM 256px K=50 1,000 ptcls 2 iters
    c2d_1k_base = [
        "--i", str(p1000_256), "--iter", "2", "--K", "50", "--pad", "2", "--ctf",
        "--tau2_fudge", "2", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--psi_step", "6",
        "--offset_range", "5", "--offset_step", "2",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    out["class2d_em_256_k50_1000"] = {
        "stock_gpu": run_relion_case("c2d_em_1k_stock", c2d_1k_base, stock_gpu),
        "best_fair_gpu": run_relion_case("c2d_em_1k_fair", c2d_1k_base, tuned_gpu),
    }

    # 1c. Class2D VDAM 256px K=50 1,000 ptcls 10 iters
    c2d_vdam_1k_base = [
        "--i", str(p1000_256), "--grad", "--class_inactivity_threshold", "0.1",
        "--grad_write_iter", "10", "--iter", "10", "--K", "50", "--pad", "2", "--ctf",
        "--tau2_fudge", "2", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--psi_step", "6",
        "--offset_range", "5", "--offset_step", "2",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    out["class2d_vdam_256_k50_1000"] = {
        "stock_gpu": run_relion_case("c2d_vdam_1k_stock", c2d_vdam_1k_base, stock_gpu),
        "best_fair_gpu": run_relion_case("c2d_vdam_1k_fair", c2d_vdam_1k_base, tuned_gpu),
    }

    # 1d. Class2D VDAM 64px tutorial K=10 500 ptcls 20 iters
    c2d_vdam_64_base = [
        "--i", str(p500_c2d), "--grad", "--class_inactivity_threshold", "0.1",
        "--grad_write_iter", "10", "--iter", "20", "--K", "10", "--pad", "2", "--ctf",
        "--tau2_fudge", "2", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--psi_step", "12",
        "--offset_range", "5", "--offset_step", "2",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    out["class2d_vdam_64_k10_500"] = {
        "stock_gpu": run_relion_case("c2d_vdam_64_stock", c2d_vdam_64_base, stock_gpu),
        "best_fair_gpu": run_relion_case("c2d_vdam_64_fair", c2d_vdam_64_base, tuned_gpu),
    }

    # 2a. Class3D 256px K=3 40 A 200 ptcls 2 iters
    c3d_40a_base = [
        "--i", str(p200_256), "--ref", "Class3D/job016/run_it025_class002_box256.mrc",
        "--ini_high", "40", "--K", "3", "--iter", "2", "--pad", "1", "--ctf",
        "--tau2_fudge", "4", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--healpix_order", "2",
        "--offset_range", "5", "--offset_step", "2", "--sym", "C1",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    out["class3d_256_k3_40A_200"] = {
        "stock_gpu": run_relion_case("c3d_40a_stock", c3d_40a_base, stock_gpu),
        "best_fair_gpu": run_relion_case("c3d_40a_fair", c3d_40a_base, tuned_gpu),
    }

    # 2b. Class3D 256px K=3 15 A 400 ptcls 3 iters
    c3d_15a_base = [
        "--i", str(p400_256), "--ref", "Class3D/job016/run_it025_class002_box256.mrc",
        "--ini_high", "15", "--K", "3", "--iter", "3", "--pad", "1", "--ctf",
        "--tau2_fudge", "4", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--healpix_order", "2",
        "--offset_range", "5", "--offset_step", "2", "--sym", "C1",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    out["class3d_256_k3_15A_400"] = {
        "stock_gpu": run_relion_case("c3d_15a_stock", c3d_15a_base, stock_gpu),
        "best_fair_gpu": run_relion_case("c3d_15a_fair", c3d_15a_base, tuned_gpu),
    }

    # 3a. InitialModel VDAM 64px tutorial 500 ptcls 20 iters
    init_64_base = [
        "--i", str(p500_3d), "--grad", "--denovo_3dref", "--K", "1", "--sym", "C1",
        "--iter", "20", "--pad", "1", "--ctf", "--tau2_fudge", "4",
        "--particle_diameter", "200", "--flatten_solvent", "--zero_mask",
        "--oversampling", "1", "--healpix_order", "1", "--offset_range", "6",
        "--offset_step", "2", "--auto_sampling", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    out["initial_model_vdam_64_500"] = {
        "stock_gpu": run_relion_case("init_64_stock", init_64_base, stock_gpu),
        "best_fair_gpu": run_relion_case("init_64_fair", init_64_base, tuned_gpu),
    }

    # 3b. Refine3D MPI (-np 3, 64px tutorial 500 ptcls)
    ref3d_64_base = [
        "--auto_refine", "--split_random_halves",
        "--i", str(p500_3d), "--ref", "InitialModel/job015/initial_model.mrc",
        "--firstiter_cc", "--ini_high", "50", "--pad", "1", "--ctf",
        "--particle_diameter", "200", "--flatten_solvent", "--zero_mask",
        "--oversampling", "1", "--healpix_order", "1", "--auto_local_healpix_order", "2",
        "--offset_range", "5", "--offset_step", "2", "--sym", "D2",
        "--low_resol_join_halves", "40", "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    mpi_stock = ["--gpu", "", "--j", "4", "--pool", "30"]
    mpi_fair = ["--gpu", "", "--j", str(max(4, min(8, n_cpus // 2))), "--pool", "100", "--preread_images"]
    out["refine3d_mpi_64_500"] = {
        "stock_gpu": run_relion_case("ref3d_64_stock", ref3d_64_base, mpi_stock, mpi_ranks=3),
        "best_fair_gpu": run_relion_case("ref3d_64_fair", ref3d_64_base, mpi_fair, mpi_ranks=3),
    }
    return out


# ---------------------------------------------------------------------------
# 4. Blush 3D U-Net Benchmarks
# ---------------------------------------------------------------------------
def _blush_denoise_batched_gpu(
    model: torch.nn.Module,
    volume: np.ndarray,
    *,
    input_mask: np.ndarray | None = None,
    strides: int = 32,
    batch_size: int = 8,
    amp_dtype: torch.dtype | None = torch.float16,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fair GPU Blush path: pre-upload volume/blocks and run batched amp forward on CUDA."""
    t0 = time.perf_counter()
    vol_t = torch.from_numpy(volume.astype(np.float32, copy=False))
    mask_t = torch.from_numpy(np.asarray(input_mask, dtype=np.float32)) if input_mask is not None else None
    vol_t, mask_t, pad_offset, work_shape = pad_volume_for_blocks(vol_t, 64, strides, input_mask=mask_t)
    if mask_t is None:
        mask_t = get_radial_mask(vol_t.shape[0], vol_t.shape[0] / 2.0 + 1.0)
    in_std = get_local_std(vol_t, size=10)
    mean = torch.mean(vol_t)
    std = torch.std(vol_t)
    vol_norm = ((vol_t - mean) / (std + 1e-8)) * mask_t
    in_std = in_std * mask_t

    weight_block = torch.from_numpy(make_weight_box(64, margin=10))
    infer_grid = torch.zeros_like(vol_norm)
    count_grid = torch.zeros_like(vol_norm)
    coords = scanning_block_coords(tuple(int(s) for s in vol_norm.shape), 64, strides)
    active = [(z, y, x) for (z, y, x) in coords if float(torch.mean(mask_t[z : z + 64, y : y + 64, x : x + 64])) >= 0.3]

    torch.cuda.synchronize()
    t_m0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(active), batch_size):
            chunk = active[i : i + batch_size]
            g_b = torch.stack([vol_norm[z : z + 64, y : y + 64, x : x + 64] for z, y, x in chunk], dim=0).cuda(non_blocking=True)
            s_b = torch.stack([in_std[z : z + 64, y : y + 64, x : x + 64] for z, y, x in chunk], dim=0).cuda(non_blocking=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out_b, _ = model(g_b, s_b)
            else:
                out_b, _ = model(g_b, s_b)
            out_cpu = out_b.float().cpu()
            for j, (z, y, x) in enumerate(chunk):
                infer_grid[z : z + 64, y : y + 64, x : x + 64] += out_cpu[j] * weight_block
                count_grid[z : z + 64, y : y + 64, x : x + 64] += weight_block
    torch.cuda.synchronize()
    t_model = time.perf_counter() - t_m0

    nonzero = count_grid > 0
    infer_grid[nonzero] /= count_grid[nonzero]
    infer_grid[count_grid < 1e-1] = 0.0
    infer_grid = (infer_grid * mask_t) * (std + 1e-8) + mean
    out_np = slice_volume_from_pad(infer_grid, pad_offset, work_shape).numpy().astype(np.float32)
    t_total = time.perf_counter() - t0
    return out_np, {
        "blocks_run": len(active),
        "model_s": t_model,
        "total_s": t_total,
    }


def _write_synthetic_relion_star(work_dir: Path, vol: np.ndarray, voxel_size: float) -> Path:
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
        lines.append(f"{k} 1.0 {max(0.0, 1.0 - (k / float(n_shells)) ** 2):.6f}")
    star_p = work_dir / "run_it010_half1_class001_external_reconstruct.star"
    star_p.write_text("\n".join(lines) + "\n")
    return star_p


def bench_blush(half1_path: Path, n_runs: int = 3) -> dict[str, Any]:
    h1_raw, hdr = read_mrc(half1_path)
    vs_orig = float(hdr.voxel_size[0])
    results: dict[str, Any] = {}

    def prepare_box(box: int) -> np.ndarray:
        if h1_raw.shape == (box, box, box):
            return h1_raw.astype(np.float32, copy=False)
        ft = fft3(h1_raw)
        ft_r = rescale_fourier(ft, box)
        ft_r *= (box / h1_raw.shape[0]) ** 3
        return ifft3(ft_r)

    # Native EMPIAR-11807 182^3 grid
    h1_ft_nv, vs_nv = normalize_voxel_size_fourier(fft3(h1_raw), vs_orig, BLUSH_VOXEL_SIZE)
    h1_nv = ifft3(h1_ft_nv * ((h1_ft_nv.shape[0] / h1_raw.shape[0]) ** 3))
    rad_mask_182 = get_radial_mask(h1_nv.shape[0], h1_nv.shape[0] * 0.38, edge_width=12.0).numpy()

    with BlushDenoiser(backend="torch", model_name="v1.0", strides=32, torch_device="cuda") as den:
        model = den._model
        model.eval()

        # Sweep best fair mode (batch_size x dtype) on 192^3 (117 blocks)
        vol192 = prepare_box(192)
        _set_fp32_strict(True)
        ref192, _, _ = den.denoise_volume(vol192, strides=32, sample_aiclk=False)
        _set_fp32_strict(False)
        sweep: dict[str, Any] = {}
        best_cfg = (8, torch.float16)
        best_ms = 1e9
        for dt_name, dt in [("fp32_tf32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
            for bs in (4, 8, 16):
                try:
                    # warmup
                    _blush_denoise_batched_gpu(model, vol192, strides=32, batch_size=bs, amp_dtype=dt)
                    out_v, st = _blush_denoise_batched_gpu(model, vol192, strides=32, batch_size=bs, amp_dtype=dt)
                    pcc = compute_pcc(out_v, ref192)
                    ms_blk = 1000.0 * st["model_s"] / st["blocks_run"]
                    sweep[f"{dt_name}_b{bs}"] = {
                        "ms_per_block": round(ms_blk, 3),
                        "total_s": round(st["total_s"], 4),
                        "pcc": round(pcc, 6),
                    }
                    if pcc >= 0.999 and ms_blk < best_ms:
                        best_ms = ms_blk
                        best_cfg = (bs, dt)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    sweep[f"{dt_name}_b{bs}"] = {"error": "OOM"}
        results["fair_sweep_192"] = {
            "candidates": sweep,
            "chosen": {"batch_size": best_cfg[0], "dtype": str(best_cfg[1])},
        }

        # Benchmark all boxes: 128, 192, 256, 360 + native 182^3
        boxes_spec: list[tuple[str, np.ndarray, np.ndarray | None]] = [
            ("128", prepare_box(128), None),
            ("192", vol192, None),
            ("256", prepare_box(256), None),
            ("360", prepare_box(360), None),
            ("empiar_11807_182", h1_nv, rad_mask_182),
        ]
        for label, vol, mask in boxes_spec:
            # Stock upstream fp32 B=1
            _set_fp32_strict(True)
            ref_out, _, _ = den.denoise_volume(vol, input_mask=mask, strides=32, sample_aiclk=False)
            stock_tot, stock_mod = [], []
            blocks_run = 0
            with NvidiaSmiSampler(0.5) as smi_stock:
                for _ in range(n_runs):
                    torch.cuda.synchronize()
                    _, _, st = den.denoise_volume(vol, input_mask=mask, strides=32, sample_aiclk=False)
                    torch.cuda.synchronize()
                    stock_tot.append(st["total_time_s"])
                    stock_mod.append(st["model_time_s"])
                    blocks_run = st["blocks_run"]

            # Best fair GPU mode
            _set_fp32_strict(False)
            fair_out, _ = _blush_denoise_batched_gpu(
                model, vol, input_mask=mask, strides=32, batch_size=best_cfg[0], amp_dtype=best_cfg[1]
            )
            pcc_fair = compute_pcc(fair_out, ref_out)
            fair_tot, fair_mod = [], []
            with NvidiaSmiSampler(0.5) as smi_fair:
                for _ in range(n_runs):
                    _, st = _blush_denoise_batched_gpu(
                        model, vol, input_mask=mask, strides=32, batch_size=best_cfg[0], amp_dtype=best_cfg[1]
                    )
                    fair_tot.append(st["total_s"])
                    fair_mod.append(st["model_s"])

            results[f"box_{label}"] = {
                "box": list(vol.shape),
                "blocks": blocks_run,
                "stock_fp32_b1": {
                    "total_s": _stats(stock_tot),
                    "model_s": _stats(stock_mod),
                    "ms_per_block_med": round(1000.0 * statistics.median(stock_mod) / max(1, blocks_run), 3),
                    "smi": smi_stock.summary,
                },
                "best_fair_gpu": {
                    "batch_size": best_cfg[0],
                    "dtype": str(best_cfg[1]),
                    "pcc_vs_fp32": round(pcc_fair, 6),
                    "total_s": _stats(fair_tot),
                    "model_s": _stats(fair_mod),
                    "ms_per_block_med": round(1000.0 * statistics.median(fair_mod) / max(1, blocks_run), 3),
                    "smi": smi_fair.summary,
                },
            }
            print(
                f"[Blush {label}] blk={blocks_run} stock={statistics.median(stock_tot):.3f}s "
                f"({1000*statistics.median(stock_mod)/blocks_run:.2f} ms/blk) "
                f"fair={statistics.median(fair_tot):.3f}s "
                f"({1000*statistics.median(fair_mod)/blocks_run:.2f} ms/blk, pcc={pcc_fair:.6f})",
                flush=True,
            )

        # RELION external reconstruct hook (stock fp32 GPU)
        _set_fp32_strict(True)
        hook_times: list[float] = []
        with tempfile.TemporaryDirectory() as td:
            star_p = _write_synthetic_relion_star(Path(td), h1_nv, vs_nv)
            den.run_relion_external_reconstruct(star_p, strides=32)  # warmup
            for _ in range(n_runs):
                st = den.run_relion_external_reconstruct(star_p, strides=32)
                hook_times.append(st["total_time_s"])
        results["relion_external_reconstruct_hook_182"] = {
            "stock_fp32_b1_total_s": _stats(hook_times),
        }
    return results


# ---------------------------------------------------------------------------
# 5. Topaz resnet8_u64 Benchmarks
# ---------------------------------------------------------------------------
def bench_topaz(micrograph_path: Path, n_runs: int = 10) -> dict[str, Any]:
    img, _ = read_mrc(micrograph_path)
    down4 = normalize_micrograph(downsample_micrograph(img, scale=4))
    down8 = normalize_micrograph(downsample_micrograph(img, scale=8))
    model = load_torch_topaz("resnet8_u64").cuda().eval()

    results: dict[str, Any] = {}
    for label, arr, mode in [
        ("strided_scale4", down4, "strided"),
        ("dense_scale8", down8, "dense"),
    ]:
        # Stock fp32 B=1
        _set_fp32_strict(True)
        x1 = torch.from_numpy(arr)[None, None].cuda()
        with torch.no_grad():
            ref = model(x1, mode=mode)[0, 0].cpu().numpy()
            torch.cuda.synchronize()
            stock_t: list[float] = []
            with NvidiaSmiSampler(0.5) as smi_stock:
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    _ = model(x1, mode=mode)
                    torch.cuda.synchronize()
                    stock_t.append(time.perf_counter() - t0)

        # Best fair GPU: sweep dtype x batch size (1, 4, 8, 16)
        _set_fp32_strict(False)
        candidates: dict[str, Any] = {}
        best_mic_s = 0.0
        best_key = ""
        for dt_name, dt in [("fp32_tf32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            for bs in (1, 4, 8, 16):
                try:
                    xb = x1.repeat(bs, 1, 1, 1).contiguous()
                    with torch.no_grad():
                        if dt is not None:
                            with torch.amp.autocast("cuda", dtype=dt):
                                y = model(xb, mode=mode)
                        else:
                            y = model(xb, mode=mode)
                        torch.cuda.synchronize()
                        pcc = compute_pcc(y[0, 0].float().cpu().numpy(), ref)
                        ts: list[float] = []
                        for _ in range(n_runs):
                            t0 = time.perf_counter()
                            if dt is not None:
                                with torch.amp.autocast("cuda", dtype=dt):
                                    _ = model(xb, mode=mode)
                            else:
                                _ = model(xb, mode=mode)
                            torch.cuda.synchronize()
                            ts.append((time.perf_counter() - t0) / bs)
                    med_s = statistics.median(ts)
                    mic_s = 1.0 / med_s
                    candidates[f"{dt_name}_b{bs}"] = {
                        "ms_per_mic": _stats(ts, 1000.0),
                        "mic_per_sec": round(mic_s, 2),
                        "pcc": round(pcc, 6),
                    }
                    if pcc >= 0.999 and mic_s > best_mic_s:
                        best_mic_s = mic_s
                        best_key = f"{dt_name}_b{bs}"
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    candidates[f"{dt_name}_b{bs}"] = {"error": "OOM"}

        results[label] = {
            "input_shape": list(arr.shape),
            "stock_fp32_b1": {
                "ms_per_mic": _stats(stock_t, 1000.0),
                "mic_per_sec": round(1.0 / statistics.median(stock_t), 2),
                "smi": smi_stock.summary,
            },
            "best_fair_key": best_key,
            "best_fair_gpu": candidates[best_key],
            "b1_best_fair": candidates.get("fp16_b1") or candidates.get("bf16_b1"),
            "all_candidates": candidates,
        }
        print(
            f"[Topaz {label}] stock={1.0/statistics.median(stock_t):.2f} mic/s "
            f"best={best_key} {best_mic_s:.2f} mic/s",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# 6. Topaz-Denoise (unet & unet-small) Benchmarks
# ---------------------------------------------------------------------------
def _denoise_tiled_gpu(
    image: np.ndarray,
    model: torch.nn.Module,
    *,
    patch_size: int = 512,
    padding: int = 128,
    batch_size: int = 1,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape
    mean = float(np.mean(arr, dtype=np.float64))
    std = float(np.std(arr, dtype=np.float64))
    norm = ((arr - mean) / std).astype(np.float32)
    ny = max(1, (h + patch_size - 1) // patch_size)
    nx = max(1, (w + patch_size - 1) // patch_size)
    pad_bottom = ny * patch_size - h
    pad_right = nx * patch_size - w
    padded = np.pad(norm, ((padding, padding + pad_bottom), (padding, padding + pad_right)), mode="reflect")
    tile = patch_size + 2 * padding
    coords = [(iy * patch_size, ix * patch_size) for iy in range(ny) for ix in range(nx)]
    out_norm = np.empty((ny * patch_size, nx * patch_size), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            chunk = coords[i : i + batch_size]
            batch = np.stack([padded[y0 : y0 + tile, x0 : x0 + tile] for y0, x0 in chunk], axis=0)[:, None, :, :]
            xt = torch.from_numpy(batch).cuda(non_blocking=True)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    yt = model(xt)
            else:
                yt = model(xt)
            y_np = yt[:, 0, padding : padding + patch_size, padding : padding + patch_size].float().cpu().numpy()
            for j, (y0, x0) in enumerate(chunk):
                out_norm[y0 : y0 + patch_size, x0 : x0 + patch_size] = y_np[j]
    return (out_norm[:h, :w] * std + mean).astype(np.float32)


def _denoise_fullframe_gpu(
    image: np.ndarray,
    model: torch.nn.Module,
    *,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Upstream `topaz denoise -s -1`: single full-frame pass when VRAM allows."""
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape
    mean = float(np.mean(arr, dtype=np.float64))
    std = float(np.std(arr, dtype=np.float64))
    norm = ((arr - mean) / std).astype(np.float32)
    ph = ((h + 31) // 32) * 32 - h
    pw = ((w + 31) // 32) * 32 - w
    padded = np.pad(norm, ((0, ph), (0, pw)), mode="reflect")
    with torch.no_grad():
        xt = torch.from_numpy(padded)[None, None].cuda()
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                yt = model(xt)
        else:
            yt = model(xt)
        out_np = yt[0, 0, :h, :w].float().cpu().numpy()
    return (out_np * std + mean).astype(np.float32)


def bench_topaz_denoise(micrograph_path: Path, n_runs: int = 5) -> dict[str, Any]:
    img, _ = read_mrc(micrograph_path)
    results: dict[str, Any] = {}

    for mname in ("unet", "unet-small"):
        model = load_torch_denoiser(mname).cuda().eval()
        # Stock fp32 B=1 tiled 512+128
        _set_fp32_strict(True)
        ref = _denoise_tiled_gpu(img, model, batch_size=1, amp_dtype=None)
        torch.cuda.synchronize()
        stock_t: list[float] = []
        with NvidiaSmiSampler(0.5) as smi_stock:
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = _denoise_tiled_gpu(img, model, batch_size=1, amp_dtype=None)
                torch.cuda.synchronize()
                stock_t.append(time.perf_counter() - t0)

        # Best fair GPU: tiled batched (B=8, 16, 32) + full-frame (-s -1) across fp32/fp16/bf16
        _set_fp32_strict(False)
        candidates: dict[str, Any] = {}
        best_s = 1e9
        best_key = ""
        for dt_name, dt in [("fp32_tf32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            for bs in (8, 16, 32):
                key = f"tiled_{dt_name}_b{bs}"
                try:
                    out = _denoise_tiled_gpu(img, model, batch_size=bs, amp_dtype=dt)
                    torch.cuda.synchronize()
                    pcc = compute_pcc(out, ref)
                    psnr, ssim = compute_psnr_ssim(ref, out)
                    ts: list[float] = []
                    for _ in range(n_runs):
                        t0 = time.perf_counter()
                        _ = _denoise_tiled_gpu(img, model, batch_size=bs, amp_dtype=dt)
                        torch.cuda.synchronize()
                        ts.append(time.perf_counter() - t0)
                    med = statistics.median(ts)
                    candidates[key] = {
                        "sec_per_mic": _stats(ts),
                        "mic_per_sec": round(1.0 / med, 3),
                        "pcc": round(pcc, 6),
                        "psnr_db": round(psnr, 2),
                    }
                    if pcc >= 0.999 and med < best_s:
                        best_s = med
                        best_key = key
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    candidates[key] = {"error": "OOM"}

            # Full-frame un-tiled (-s -1)
            key = f"fullframe_{dt_name}"
            try:
                out = _denoise_fullframe_gpu(img, model, amp_dtype=dt)
                torch.cuda.synchronize()
                pcc = compute_pcc(out, ref)
                psnr, ssim = compute_psnr_ssim(ref, out)
                ts = []
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    _ = _denoise_fullframe_gpu(img, model, amp_dtype=dt)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                med = statistics.median(ts)
                candidates[key] = {
                    "sec_per_mic": _stats(ts),
                    "mic_per_sec": round(1.0 / med, 3),
                    "pcc": round(pcc, 6),
                    "psnr_db": round(psnr, 2),
                }
                if pcc >= 0.999 and med < best_s:
                    best_s = med
                    best_key = key
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                candidates[key] = {"error": "OOM"}

        results[mname] = {
            "full_shape": list(img.shape),
            "stock_fp32_tiled_b1": {
                "sec_per_mic": _stats(stock_t),
                "mic_per_sec": round(1.0 / statistics.median(stock_t), 3),
                "smi": smi_stock.summary,
            },
            "best_fair_key": best_key,
            "best_fair_gpu": candidates[best_key],
            "all_candidates": candidates,
        }
        print(
            f"[Topaz-Denoise {mname}] stock={statistics.median(stock_t):.3f}s/mic "
            f"best={best_key} {best_s:.3f}s/mic ({1.0/best_s:.2f} mic/s)",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# 7. RELION ClassRanker v1.0 Benchmarks
# ---------------------------------------------------------------------------
def bench_class_ranker(select_dir: Path, n_runs: int = 30) -> dict[str, Any]:
    imgs = np.load(select_dir / "images.npy").astype(np.float32)
    if imgs.ndim == 3:
        imgs = imgs[:, None, :, :]
    feats = np.load(select_dir / "features.npy").astype(np.float32)
    imgs64 = np.concatenate([imgs, imgs[: max(0, 64 - len(imgs))]], axis=0)[:64]
    feats64 = np.concatenate([feats, feats[: max(0, 64 - len(feats))]], axis=0)[:64]
    model = load_torch_class_ranker().cuda().eval()

    # Stock fp32 B=64
    _set_fp32_strict(True)
    x_i = torch.from_numpy(imgs64).cuda()
    x_f = torch.from_numpy(feats64).cuda()
    with torch.no_grad():
        ref = model(x_i, x_f).cpu().numpy()
        torch.cuda.synchronize()
        stock_t: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(x_i, x_f)
            torch.cuda.synchronize()
            stock_t.append(time.perf_counter() - t0)

    # Best fair GPU: B=64, B=128, and B=256 across fp32_tf32 / fp16 / bf16
    _set_fp32_strict(False)
    candidates: dict[str, Any] = {}
    for bs in (64, 128, 256):
        rep = (bs + 63) // 64
        xi_b = x_i.repeat(rep, 1, 1, 1)[:bs].contiguous()
        xf_b = x_f.repeat(rep, 1)[:bs].contiguous()
        for dt_name, dt in [("fp32_tf32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            with torch.no_grad():
                if dt is not None:
                    with torch.amp.autocast("cuda", dtype=dt):
                        y = model(xi_b, xf_b)
                else:
                    y = model(xi_b, xf_b)
                torch.cuda.synchronize()
                pcc = compute_pcc(y[:64].float().cpu().numpy(), ref)
                ts: list[float] = []
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    if dt is not None:
                        with torch.amp.autocast("cuda", dtype=dt):
                            _ = model(xi_b, xf_b)
                    else:
                        _ = model(xi_b, xf_b)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
            med_s = statistics.median(ts)
            candidates[f"{dt_name}_b{bs}"] = {
                "ms_per_batch": _stats(ts, 1000.0),
                "classes_per_sec": round(bs / med_s, 1),
                "pcc": round(pcc, 6),
            }

    best_b64_key = max(
        (k for k in candidates if k.endswith("_b64") and candidates[k]["pcc"] >= 0.999),
        key=lambda k: candidates[k]["classes_per_sec"],
    )
    print(
        f"[ClassRanker] stock B=64: {64.0/statistics.median(stock_t):.1f} cls/s ({statistics.median(stock_t)*1000:.3f} ms) "
        f"best B=64 ({best_b64_key}): {candidates[best_b64_key]['classes_per_sec']:.1f} cls/s",
        flush=True,
    )
    return {
        "stock_fp32_b64": {
            "ms_per_64": _stats(stock_t, 1000.0),
            "classes_per_sec": round(64.0 / statistics.median(stock_t), 1),
        },
        "best_fair_b64_key": best_b64_key,
        "best_fair_b64": candidates[best_b64_key],
        "all_candidates": candidates,
    }


# ---------------------------------------------------------------------------
# 8. Box-256 2D FFT Primitive (1,760 images on-device, cuFFT)
# ---------------------------------------------------------------------------
def bench_fft2d(n_images: int = 1760, box: int = 256, n_runs: int = 30) -> dict[str, Any]:
    results: dict[str, Any] = {"n_images": n_images, "box": box}
    rng = torch.Generator(device="cuda").manual_seed(42)
    xr_f32 = torch.randn((n_images, box, box), device="cuda", dtype=torch.float32, generator=rng)
    xc_f32 = torch.complex(xr_f32, torch.randn((n_images, box, box), device="cuda", dtype=torch.float32, generator=rng))

    def time_op(name: str, fn) -> dict[str, Any]:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts: list[float] = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        med_s = statistics.median(ts)
        res = {
            "ms_per_batch": _stats(ts, 1000.0),
            "images_per_sec": round(n_images / med_s, 1),
        }
        print(f"[FFT2D {name}] {res['images_per_sec']:.0f} img/s ({med_s*1000:.3f} ms for {n_images})", flush=True)
        return res

    results["cufft_c2c_fp32"] = time_op("c2c_fp32", lambda: torch.fft.fft2(xc_f32))
    results["cufft_r2c_fp32"] = time_op("r2c_fp32", lambda: torch.fft.rfft2(xr_f32))

    # fp16 cuFFT (power-of-2 256x256 supported in cuFFT!)
    xr_f16 = xr_f32.half()
    xc_f16 = xc_f32.to(torch.complex32)
    try:
        results["cufft_c2c_fp16"] = time_op("c2c_fp16", lambda: torch.fft.fft2(xc_f16))
    except Exception as exc:
        results["cufft_c2c_fp16"] = {"error": str(exc)}
    try:
        results["cufft_r2c_fp16"] = time_op("r2c_fp16", lambda: torch.fft.rfft2(xr_f16))
    except Exception as exc:
        results["cufft_r2c_fp16"] = {"error": str(exc)}
    return results


# ---------------------------------------------------------------------------
# 8b. Large-Frame FP32 2D FFT Primitive (cuFFT: 512..4096, K2 3838x3710, K3 5760x4092)
# ---------------------------------------------------------------------------
def bench_fft2d_4k(n_runs: int = 20) -> dict[str, Any]:
    shapes: list[tuple[str, int, int, int]] = [
        ("patch_512x512_b25", 25, 512, 512),
        ("frame_1024x1024_b16", 16, 1024, 1024),
        ("frame_2048x2048_b8", 8, 2048, 2048),
        ("frame_4096x4096_b1", 1, 4096, 4096),
        ("frame_4096x4096_b8", 8, 4096, 4096),
        ("k2_3838x3710_b1", 1, 3838, 3710),
        ("k2_3838x3710_b8", 8, 3838, 3710),
        ("k3_5760x4092_b1", 1, 5760, 4092),
        ("k3_5760x4092_b4", 4, 5760, 4092),
    ]
    out: dict[str, Any] = {}
    rng = torch.Generator(device="cuda").manual_seed(123)
    for label, b, h, w in shapes:
        entry: dict[str, Any] = {"batch": b, "shape": [h, w]}
        try:
            xr = torch.randn((b, h, w), device="cuda", dtype=torch.float32, generator=rng)
            for op_name, fn in [
                ("rfft2_fp32", lambda t=xr: torch.fft.rfft2(t)),
                ("irfft2_fp32", lambda t=torch.fft.rfft2(xr), s=(h, w): torch.fft.irfft2(t, s=s)),
            ]:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                ts: list[float] = []
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
                med_s = statistics.median(ts)
                entry[op_name] = {
                    "ms_per_batch": _stats(ts, 1000.0),
                    "ms_per_frame": round(med_s * 1000.0 / b, 4),
                    "frames_per_sec": round(b / med_s, 1),
                }
            # C2C fp32 (skip huge b*h*w if memory tight, fits easily on 40GB A100)
            xc = torch.complex(xr, torch.randn((b, h, w), device="cuda", dtype=torch.float32, generator=rng))
            for _ in range(3):
                torch.fft.fft2(xc)
            torch.cuda.synchronize()
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                torch.fft.fft2(xc)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            med_s = statistics.median(ts)
            entry["c2c_fp32"] = {
                "ms_per_batch": _stats(ts, 1000.0),
                "ms_per_frame": round(med_s * 1000.0 / b, 4),
                "frames_per_sec": round(b / med_s, 1),
            }
            # fp16 cuFFT (supported by cuFFT on power-of-2 dimensions)
            if (h & (h - 1)) == 0 and (w & (w - 1)) == 0:
                try:
                    xr16 = xr.to(torch.float16)
                    for op_name, fn in [
                        ("rfft2_fp16", lambda t=xr16: torch.fft.rfft2(t)),
                        ("irfft2_fp16", lambda t=torch.fft.rfft2(xr16), s=(h, w): torch.fft.irfft2(t, s=s)),
                    ]:
                        for _ in range(3):
                            fn()
                        torch.cuda.synchronize()
                        ts = []
                        for _ in range(n_runs):
                            t0 = time.perf_counter()
                            fn()
                            torch.cuda.synchronize()
                            ts.append(time.perf_counter() - t0)
                        med_s = statistics.median(ts)
                        entry[op_name] = {
                            "ms_per_batch": _stats(ts, 1000.0),
                            "ms_per_frame": round(med_s * 1000.0 / b, 4),
                            "frames_per_sec": round(b / med_s, 1),
                        }
                    xc16 = xc.to(torch.complex32)
                    for _ in range(3):
                        torch.fft.fft2(xc16)
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(n_runs):
                        t0 = time.perf_counter()
                        torch.fft.fft2(xc16)
                        torch.cuda.synchronize()
                        ts.append(time.perf_counter() - t0)
                    med_s = statistics.median(ts)
                    entry["c2c_fp16"] = {
                        "ms_per_batch": _stats(ts, 1000.0),
                        "ms_per_frame": round(med_s * 1000.0 / b, 4),
                        "frames_per_sec": round(b / med_s, 1),
                    }
                    del xr16, xc16
                except Exception as exc16:
                    entry["fp16_note"] = str(exc16)
            del xr, xc
            torch.cuda.empty_cache()
            print(
                f"[FFT2D-FP32 {label}] rfft2={entry['rfft2_fp32']['ms_per_frame']:.3f} ms/f "
                f"({entry['rfft2_fp32']['frames_per_sec']:.1f} f/s) "
                f"c2c={entry['c2c_fp32']['ms_per_frame']:.3f} ms/f",
                flush=True,
            )
        except Exception as exc:
            torch.cuda.empty_cache()
            entry["error"] = str(exc)
        out[label] = entry
    return out


# ---------------------------------------------------------------------------
# 9. MotionCor3 CUDA Benchmark (synthetic cryo-EM movies matching K2 / 4k / K3)
# ---------------------------------------------------------------------------
def _make_synthetic_movie_mrc(
    dst: Path,
    *,
    n_frames: int,
    ny: int,
    nx: int,
    voxel_size: float,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """Generate a deterministic float32 MRC movie stack with known smooth beam-induced drift."""
    rng = np.random.default_rng(seed)
    # Realistic cryo-EM-like base image (low-pass filtered random signal + blobs) on GPU for speed
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn((ny, nx), device="cuda", dtype=torch.float32, generator=g)
    # Smooth slightly in Fourier space so cross-correlation has realistic signal
    fy = torch.fft.fftfreq(ny, device="cuda")[:, None]
    fx = torch.fft.rfftfreq(nx, device="cuda")[None, :]
    r2 = fy * fy + fx * fx
    filt = torch.exp(-r2 / (2.0 * 0.08 * 0.08))
    base_ft = torch.fft.rfft2(base) * filt
    # Smooth curved drift trajectory (total ~6 px across movie)
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    shifts = [(float(4.5 * np.sqrt(ti) + 1.2 * ti), float(-3.0 * np.sqrt(ti) + 0.8 * ti * ti)) for ti in t]
    frames = np.empty((n_frames, ny, nx), dtype=np.float32)
    ky = (2.0 * np.pi * fy).to(torch.float32)
    kx = (2.0 * np.pi * fx).to(torch.float32)
    for i, (dx, dy) in enumerate(shifts):
        phase = -(ky * dy + kx * dx)
        shifted_ft = base_ft * torch.complex(torch.cos(phase), torch.sin(phase))
        sig = torch.fft.irfft2(shifted_ft, s=(ny, nx))
        noise = torch.randn((ny, nx), device="cuda", dtype=torch.float32, generator=g) * 0.5
        frames[i] = (sig + noise + 10.0).cpu().numpy()
    del base, base_ft, filt, fy, fx, r2, ky, kx
    torch.cuda.empty_cache()
    write_mrc(dst, frames, voxel_size=voxel_size)
    return shifts


def _parse_mc3_full_log(log_path: Path) -> list[list[float]]:
    """Parse UCSF MotionCor3 *-Full.log into [[frame_idx, dx, dy], ...]."""
    rows: list[list[float]] = []
    if not log_path.is_file():
        return rows
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 3:
            try:
                rows.append([int(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    return rows


def bench_motioncor3(
    motioncor3_bin: Path | None,
    work_dir: Path,
    eer_dir: Path | None = None,
    mc3_ref_dir: Path | None = None,
    n_runs: int = 3,
) -> dict[str, Any]:
    if motioncor3_bin is None or not motioncor3_bin.is_file():
        return {"error": f"MotionCor3 binary not available ({motioncor3_bin})"}

    mc_dir = work_dir / "motioncor3"
    mc_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        ("k2_3838x3710_24f", 24, 3710, 3838, 0.885, 1.277, 200, None),
        ("f4k_4096x4096_40f", 40, 4096, 4096, 0.83, 1.25, 300, None),
        ("k3_5760x4092_40f", 40, 4092, 5760, 0.83, 1.25, 300, "1.5"),
    ]
    out: dict[str, Any] = {"binary": str(motioncor3_bin)}
    for label, nf, ny, nx, pix, dose, kv, ftbin in cases:
        in_mrc = mc_dir / f"{label}.mrc"
        _make_synthetic_movie_mrc(in_mrc, n_frames=nf, ny=ny, nx=nx, voxel_size=pix, seed=42)
        case_res: dict[str, Any] = {
            "frames": nf,
            "shape": [ny, nx],
            "pix_size_a": pix,
            "fm_dose": dose,
            "kv": kv,
        }
        for mode_name, patch_args in [("global_only", []), ("patch_5x5", ["-Patch", "5", "5"])]:
            times: list[float] = []
            last_tail = ""
            err = None
            with NvidiaSmiSampler(0.5) as smi:
                for idx in range(n_runs + 1):
                    out_mrc = mc_dir / f"{label}_{mode_name}_{idx}.mrc"
                    cmd = [
                        str(motioncor3_bin),
                        "-InMrc", str(in_mrc),
                        "-OutMrc", str(out_mrc),
                        "-PixSize", str(pix),
                        "-FmDose", str(dose),
                        "-kV", str(kv),
                        "-Gpu", "0",
                        "-GpuMemUsage", "0.8",
                    ] + patch_args
                    if ftbin is not None:
                        cmd += ["-FtBin", ftbin]
                    t0 = time.perf_counter()
                    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
                    dt = time.perf_counter() - t0
                    last_tail = p.stdout[-600:]
                    if p.returncode != 0:
                        err = f"rc={p.returncode}"
                        break
                    if idx > 0:
                        times.append(dt)
                    for f in mc_dir.glob(f"{label}_{mode_name}_{idx}*"):
                        try:
                            f.unlink()
                        except OSError:
                            pass
            if err is not None:
                case_res[mode_name] = {"error": err, "tail": last_tail}
            else:
                st = _stats(times)
                st["movies_per_hour"] = round(3600.0 / st["median"], 1)
                st["smi"] = smi.summary
                case_res[mode_name] = st
                print(
                    f"[MotionCor3 {label} {mode_name}] med={st['median']:.3f}s "
                    f"({st['movies_per_hour']:.1f} movies/hr)",
                    flush=True,
                )
        try:
            in_mrc.unlink()
        except OSError:
            pass
        out[label] = case_res

    # Real public Falcon 4 EER movies (EMPIAR-10424) + native CUDA parity reference capture
    if eer_dir is not None and eer_dir.is_dir():
        movies = sorted((eer_dir / "Movies").glob("*.eer"))
        gain_8k_path = eer_dir / "gainImage_8k_defMasked.mrc"
        if movies:
            ref_root = mc3_ref_dir if mc3_ref_dir is not None else (work_dir / "motioncor3_cuda_ref")
            ref_logs = ref_root / "logs"
            ref_mrcs = ref_root / "mrc"
            ref_logs.mkdir(parents=True, exist_ok=True)
            ref_mrcs.mkdir(parents=True, exist_ok=True)

            # MotionCor3 mCheckGain() requires Gain dimensions to match EerSampling=1 (4096x4096).
            # Downsample 8192x8192 super-res gain via 2x2 block mean with zero-mask propagation.
            gain_path = gain_8k_path
            if gain_8k_path.is_file():
                g8, _ = read_mrc(gain_8k_path)
                if g8.ndim == 3:
                    g8 = g8[0]
                if g8.shape == (8192, 8192):
                    blocks = g8.astype(np.float32).reshape(4096, 2, 4096, 2)
                    zero_mask = (blocks <= 0.0).any(axis=(1, 3))
                    g4 = blocks.mean(axis=(1, 3), dtype=np.float32)
                    g4[zero_mask] = 0.0
                    gain_path = ref_root / "gainImage_4k_defMasked.mrc"
                    write_mrc(gain_path, g4, voxel_size=0.457)

            # EMPIAR-10424: 434 raw EER frames, 40.0 e-/A^2 total dose, group by 11 -> 39 integrated frames (429 raw)
            fmint_path = ref_root / "fmint.txt"
            fmint_text = "429 11 0.092166\n"
            fmint_path.write_text(fmint_text, encoding="utf-8")

            eer_out: dict[str, Any] = {
                "dataset": "EMPIAR-10424",
                "n_movies": len(movies),
                "movies": [m.name for m in movies],
                "gain": gain_path.name if gain_path.is_file() else None,
                "inv_gain": 1 if gain_path.is_file() else 0,
                "eer_sampling": 1,
                "pix_size_a": 0.457,
                "kv": 300,
                "bfactor": [150, 150],
                "fmint_txt": fmint_text.strip(),
            }
            manifest: dict[str, Any] = {
                "motioncor3_binary": str(motioncor3_bin),
                "dataset": "EMPIAR-10424",
                "pix_size_a": 0.457,
                "kv": 300,
                "eer_sampling": 1,
                "inv_gain": 1 if gain_path.is_file() else 0,
                "gain_file": gain_path.name if gain_path.is_file() else None,
                "bfactor": [150, 150],
                "iter": 15,
                "tol": 0.1,
                "fmint_txt": fmint_text.strip(),
                "modes": {},
            }

            for mode_name, patch_args in [("global_only", []), ("patch_5x5", ["-Patch", "5", "5"])]:
                mode_log_dir = ref_logs / mode_name
                mode_mrc_dir = ref_mrcs / mode_name
                mode_log_dir.mkdir(parents=True, exist_ok=True)
                mode_mrc_dir.mkdir(parents=True, exist_ok=True)

                per_movie: list[dict[str, Any]] = []
                times_all: list[float] = []
                err = None
                last_tail = ""
                t_wall0 = time.perf_counter()
                with NvidiaSmiSampler(0.5) as smi:
                    for idx, mpath in enumerate(movies):
                        stem = mpath.name.replace(".mrc.eer", "").replace(".eer", "")
                        keep_mrc = idx < 2
                        out_dir_cur = mode_mrc_dir if keep_mrc else (mc_dir / f"eer_tmp_{mode_name}")
                        out_dir_cur.mkdir(parents=True, exist_ok=True)
                        out_mrc = out_dir_cur / f"{stem}_{mode_name}.mrc"
                        cmd = [
                            str(motioncor3_bin),
                            "-InEer", str(mpath),
                            "-OutMrc", str(out_mrc),
                            "-PixSize", "0.457",
                            "-kV", "300",
                            "-EerSampling", "1",
                            "-FmIntFile", str(fmint_path),
                            "-Bft", "150", "150",
                            "-Iter", "15",
                            "-Tol", "0.1",
                            "-LogDir", str(mode_log_dir) + "/",
                            "-Gpu", "0",
                            "-GpuMemUsage", "0.8",
                        ] + patch_args
                        if gain_path.is_file():
                            cmd += ["-Gain", str(gain_path), "-InvGain", "1"]

                        t0 = time.perf_counter()
                        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
                        dt = time.perf_counter() - t0
                        last_tail = p.stdout[-800:]
                        if p.returncode != 0:
                            err = f"movie={mpath.name} rc={p.returncode}"
                            break
                        times_all.append(dt)

                        # Parse full global trajectory log (-Full.log for 1x1, -Patch-Full.log for 5x5)
                        full_logs = sorted(mode_log_dir.glob(f"*{stem}*Full.log"))
                        global_log = next((f for f in full_logs if "Patch" not in f.name), None)
                        if global_log is None:
                            global_log = next((f for f in full_logs if "Patch-Full" in f.name), None)
                        global_shifts = _parse_mc3_full_log(global_log) if global_log else []
                        if not out_mrc.is_file() or len(global_shifts) < 30:
                            err = f"movie={mpath.name} missing outputs (mrc={out_mrc.is_file()}, shifts={len(global_shifts)})"
                            break
                        per_movie.append({
                            "movie": mpath.name,
                            "stem": stem,
                            "elapsed_s": round(dt, 4),
                            "kept_mrc": keep_mrc,
                            "global_log": global_log.name if global_log else None,
                            "n_frames_logged": len(global_shifts),
                            "global_shifts": global_shifts,
                        })

                        if not keep_mrc:
                            for f in out_dir_cur.glob(f"{stem}_{mode_name}*"):
                                try:
                                    f.unlink()
                                except OSError:
                                    pass
                wall_s = time.perf_counter() - t_wall0

                if err is not None:
                    eer_out[mode_name] = {"error": err, "tail": last_tail}
                else:
                    steady_times = times_all[1:] if len(times_all) > 1 else times_all
                    st_all = _stats(times_all)
                    st_steady = _stats(steady_times)
                    eer_out[mode_name] = {
                        "wall_total_s": round(wall_s, 3),
                        "wall_movies_per_hour": round(3600.0 * len(times_all) / wall_s, 1),
                        "all_movies_s": st_all,
                        "steady_per_movie_s": st_steady,
                        "steady_movies_per_hour": round(3600.0 / st_steady["median"], 1),
                        "per_movie_s": [round(x, 4) for x in times_all],
                        "smi": smi.summary,
                    }
                    manifest["modes"][mode_name] = {
                        "wall_total_s": round(wall_s, 3),
                        "steady_median_s": st_steady["median"],
                        "per_movie": per_movie,
                    }
                    print(
                        f"[MotionCor3 EMPIAR-10424 EER {mode_name}] wall={wall_s:.2f}s ({len(times_all)} mov) "
                        f"steady_med={st_steady['median']:.3f}s ({3600.0 / st_steady['median']:.1f} mov/hr)",
                        flush=True,
                    )

            (ref_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            out["empiar_10424_eer"] = eer_out

    return out


# ---------------------------------------------------------------------------
# 10. Bayesian Polishing & CTF Refinement (Host CPU reference on H100 node)
# ---------------------------------------------------------------------------
def bench_polish_ctf_cpu() -> dict[str, Any]:
    """Note RELION-5 runs Polish & CTF-Refine on CPU (no CUDA kernel); time host CPU reference."""
    res: dict[str, Any] = {
        "note": "RELION-5 runs Bayesian Polishing and CTF Refinement on CPU only (no CUDA kernel).",
        "cpu_cores": os.cpu_count(),
    }
    try:
        from tt_cryo.polish.bayesian import PolishConfig, polish_particles_from_arrays
        from tt_cryo.polish.ctf_refine import CtfRefineConfig, refine_ctf_from_arrays

        rng = np.random.default_rng(7)
        # Polish box=128, 40 frames, 64 particles on CPU (fast <10s reference)
        n_p, n_f, box = 64, 40, 128
        frames = rng.standard_normal((n_p, n_f, box, box), dtype=np.float32)
        refs = rng.standard_normal((n_p, box, box), dtype=np.float32)
        coords = rng.uniform(0.0, 3000.0, size=(n_p, 2)).astype(np.float64)
        t0 = time.perf_counter()
        _ = polish_particles_from_arrays(frames, refs, coords, config=PolishConfig(backend="cpu"))
        dt_p = time.perf_counter() - t0
        res["polish_box128_f40_cpu"] = {
            "n_particles": n_p,
            "n_frames": n_f,
            "elapsed_s": round(dt_p, 3),
            "frames_per_sec": round((n_p * n_f) / dt_p, 1),
        }
        print(f"[Polish CPU box128 f40] {dt_p:.3f}s ({(n_p*n_f)/dt_p:.1f} fr/s)", flush=True)

        # CTF Refine box=256, 256 particles on CPU
        n_c, cbox = 256, 256
        obs = rng.standard_normal((n_c, cbox, cbox), dtype=np.float32)
        proj = rng.standard_normal((n_c, cbox, cbox), dtype=np.float32)
        du = np.full(n_c, 15000.0, dtype=np.float64)
        dv = np.full(n_c, 14800.0, dtype=np.float64)
        ang = np.full(n_c, 30.0, dtype=np.float64)
        t0 = time.perf_counter()
        _ = refine_ctf_from_arrays(
            obs, proj, du, dv, ang,
            config=CtfRefineConfig(backend="cpu", fit_defocus=True, fit_beamtilt=False, fit_aberrations=False, fit_aniso_mag=False),
        )
        dt_c1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = refine_ctf_from_arrays(
            obs, proj, du, dv, ang,
            config=CtfRefineConfig(backend="cpu", fit_defocus=True, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True),
        )
        dt_c4 = time.perf_counter() - t0
        res["ctf_refine_box256_cpu"] = {
            "n_particles": n_c,
            "defocus_only_s": round(dt_c1, 3),
            "defocus_only_ptcl_per_sec": round(n_c / dt_c1, 1),
            "all_4_modes_s": round(dt_c4, 3),
            "all_4_modes_ptcl_per_sec": round(n_c / dt_c4, 1),
        }
        print(
            f"[CTF-Refine CPU box256] defocus={dt_c1:.3f}s ({n_c/dt_c1:.1f} ptcl/s), "
            f"all4={dt_c4:.3f}s ({n_c/dt_c4:.1f} ptcl/s)",
            flush=True,
        )
    except Exception as exc:
        res["error"] = str(exc)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Fair 1x NVIDIA H100 benchmark suite for tt-cryo.")
    ap.add_argument("--data-dir", required=True, help="Root containing empiar_11807/ and relion50_tutorial/Tutorial5.0/")
    ap.add_argument("--relion-bin", required=True, help="Directory with CUDA-built relion_refine & relion_refine_mpi")
    ap.add_argument("--motioncor3-bin", default="", help="Optional path to CUDA-built MotionCor3 binary")
    ap.add_argument("--eer-dir", default="", help="Optional directory containing EMPIAR-10424 Movies/*.eer + gain ref")
    ap.add_argument("--mc3-ref-dir", default="/work/motioncor3_cuda_ref", help="Output dir for native CUDA MotionCor3 parity refs")
    ap.add_argument("--work-dir", default="/work/bench_tmp", help="Scratch directory for RELION/MotionCor3 runs")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--n-runs", type=int, default=3, help="Number of steady timed runs per benchmark (default: 3)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    tutorial_dir = data_dir / "relion50_tutorial" / "Tutorial5.0"
    half1_path = data_dir / "empiar_11807" / "emd_17754_half_map_1.map"
    micrograph_path = tutorial_dir / "MotionCorr/job002/Movies/20170629_00021_frameImage.mrc"
    select_dir = tutorial_dir / "Select/job009"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "system": collect_system_info(),
    }
    print("SYSTEM:", json.dumps(payload["system"], indent=2), flush=True)

    def _save() -> None:
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    _save()

    # Run fastest/highest-signal GPU neural & primitive benchmarks first, then MotionCor3 + RELION CUDA + Polish/CTF CPU
    payload["fft2d_box256"] = bench_fft2d(1760, 256, n_runs=30)
    _save()

    payload["fft2d_fp32_large"] = bench_fft2d_4k(n_runs=20)
    _save()

    payload["class_ranker_v1"] = bench_class_ranker(select_dir, n_runs=30)
    _save()

    payload["topaz_resnet8_u64"] = bench_topaz(micrograph_path, n_runs=10)
    _save()

    payload["topaz_denoise"] = bench_topaz_denoise(micrograph_path, n_runs=5)
    _save()

    payload["blush_3d_unet"] = bench_blush(half1_path, n_runs=args.n_runs)
    _save()

    mc3_bin = Path(args.motioncor3_bin) if args.motioncor3_bin else None
    eer_dir = Path(args.eer_dir) if args.eer_dir else None
    mc3_ref_dir = Path(args.mc3_ref_dir) if args.mc3_ref_dir else None
    payload["motioncor3_cuda"] = bench_motioncor3(
        mc3_bin, work_dir, eer_dir=eer_dir, mc3_ref_dir=mc3_ref_dir, n_runs=args.n_runs
    )
    _save()

    payload["relion5_cuda"] = bench_relion(Path(args.relion_bin), tutorial_dir, work_dir, n_runs=args.n_runs)
    _save()

    payload["polish_ctf_host_cpu"] = bench_polish_ctf_cpu()
    _save()

    print("ALL_H100_BENCHMARKS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
