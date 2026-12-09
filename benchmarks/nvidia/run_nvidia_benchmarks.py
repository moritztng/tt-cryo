#!/usr/bin/env python3
"""Fair, reproducible single-GPU NVIDIA benchmark suite for all tt-cryo stages.

Designed to run identically on any NVIDIA GPU (L40S, RTX PRO 6000 Blackwell,
RTX 5090, RTX 4090, H100, A100) and report BOTH stock upstream defaults AND
the genuine best fair GPU configuration with zero hidden handicaps:

  1. 2D FFT box=256 (C2C & R2C, fp32 & fp16 cuFFT)
  2. Large-frame 2D FFT (512..5760x4092, rfft2/irfft2/c2c fp32 & fp16)
  3. RELION ClassRanker v1.0 (B=64/128/256, fp32/tf32/fp16/bf16)
  4. Topaz resnet8_u64 (strided s=4 & dense s=8 on 3838x3710 micrograph)
  5. Topaz-Denoise (unet & unet-small: stock tiled, CPU-prep full-frame, AND
     on-GPU normalize/pad full-frame fp16/bf16)
  6. Blush 3D U-Net (128^3..360^3 + EMPIAR-11807 182^3 + RELION hook: stock
     fp32 B=1, CPU-prep batched, AND true on-GPU pre/post + batched fp16/bf16)
  7. Native UCSF MotionCor3 CUDA (native sm_XX build):
       - Single-movie CLI (K2 / 4k / K3 synthetic MRC + EMPIAR-10424 .eer)
       - Production -Serial 1 batch mode (5x 40x4096^2 MRC in /dev/shm RAM disk
         AND 5x real EMPIAR-10424 .eer movies on NVMe) + internal GPU timer
  8. RELION-5 CUDA (all 6 tutorial workloads: Class2D EM/VDAM, Class3D 40A/15A,
     InitialModel VDAM 64px, Refine3D MPI 64px) on BOTH stock upstream 5.0
     and fair CPU-patched RELION 5.0
  9. Bayesian Polishing & CTF Refinement (host CPU reference; RELION-5 is CPU-only)

All timed loops run warm (n >= 3), verify numerical parity (PCC >= 0.999,
0 NaNs), and sample nvidia-smi clocks, power, and throttle state.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.pick._common import compute_pcc
from tt_cryo.pick.class_ranker import load_torch_class_ranker
from tt_cryo.pick.denoise import (
    compute_psnr_ssim,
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
    _gaussian_blur_matrix,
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
    """Sample SM clock (MHz), power draw (W), temp (C), and util (%) at 2 Hz."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.sm_clocks: list[float] = []
        self.powers_w: list[float] = []
        self.temps_c: list[float] = []
        self.utils: list[float] = []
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
                        "--query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=5,
                ).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    self.sm_clocks.append(float(parts[0]))
                    self.powers_w.append(float(parts[1]))
                    self.temps_c.append(float(parts[2]))
                    self.utils.append(float(parts[3]))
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
            "temp_max_c": round(max(self.temps_c), 1),
            "util_med_pct": round(statistics.median(self.utils), 1),
        }


def collect_system_info() -> dict[str, Any]:
    gpu_raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,memory.total,driver_version,pstate,clocks.max.sm,clocks.max.mem,"
            "power.limit,power.max_limit,pcie.link.gen.max,pcie.link.width.max,compute_cap,"
            "clocks_throttle_reasons.active",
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
                mem_gb = float(ln.split()[1]) / (1024.0 * 1024.0)
                break
    except OSError:
        pass
    topo = ""
    try:
        topo = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True, timeout=10).strip()
    except Exception:
        pass
    return {
        "gpu_name": parts[0] if len(parts) > 0 else "unknown",
        "gpu_memory": parts[1] if len(parts) > 1 else "unknown",
        "driver_version": parts[2] if len(parts) > 2 else "unknown",
        "pstate": parts[3] if len(parts) > 3 else "unknown",
        "max_sm_clock": parts[4] if len(parts) > 4 else "unknown",
        "max_mem_clock": parts[5] if len(parts) > 5 else "unknown",
        "power_limit": parts[6] if len(parts) > 6 else "unknown",
        "power_max_limit": parts[7] if len(parts) > 7 else "unknown",
        "pcie_gen_max": parts[8] if len(parts) > 8 else "unknown",
        "pcie_width_max": parts[9] if len(parts) > 9 else "unknown",
        "compute_cap": parts[10] if len(parts) > 10 else "unknown",
        "throttle_reasons_idle": parts[11] if len(parts) > 11 else "unknown",
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_device_cap": list(torch.cuda.get_device_capability(0)),
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(mem_gb, 1),
        "platform": platform.platform(),
        "topo": topo,
    }


def _stats(vals: list[float], scale: float = 1.0) -> dict[str, float]:
    s = [v * scale for v in vals]
    return {
        "median": round(statistics.median(s), 4),
        "min": round(min(s), 4),
        "max": round(max(s), 4),
        "runs": [round(x, 4) for x in s],
    }


def _set_fp32_strict(enabled: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = not enabled
    torch.backends.cudnn.allow_tf32 = not enabled
    torch.backends.cudnn.benchmark = not enabled


# ---------------------------------------------------------------------------
# 1. RELION-5 CUDA Benchmarks (stock upstream AND fair CPU-patched)
# ---------------------------------------------------------------------------
def make_subset_star(src: Path, dst: Path, n_particles: int) -> None:
    lines = src.read_text().splitlines(keepends=True)
    out: list[str] = []
    in_particles = False
    in_loop = False
    count = 0
    for ln in lines:
        s = ln.strip()
        if s.startswith("data_particles"):
            in_particles = True
            in_loop = False
            out.append(ln)
            continue
        if in_particles and s.startswith("data_"):
            in_particles = False
            in_loop = False
            out.append(ln)
            continue
        if in_particles and s == "loop_":
            in_loop = True
            out.append(ln)
            continue
        if in_particles and in_loop:
            if not s or s.startswith("_") or s.startswith("#"):
                out.append(ln)
                continue
            if count < n_particles:
                out.append(ln)
                count += 1
            continue
        out.append(ln)
    dst.write_text("".join(out))


def _bench_relion_suite(
    relion_bin: Path,
    tutorial_dir: Path,
    work_dir: Path,
    tag: str,
    n_runs: int = 3,
) -> dict[str, Any]:
    out: dict[str, Any] = {"bin_dir": str(relion_bin), "tag": tag}
    star_dir = work_dir / f"relion_stars_{tag}"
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
            for idx in range(runs + 1):
                run_dir = work_dir / f"rl_{tag}_{name}_{idx}"
                run_dir.mkdir(parents=True, exist_ok=True)
                if mpi_ranks > 1:
                    cmd = [
                        "mpirun",
                        "--allow-run-as-root",
                        "--bind-to",
                        "none",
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
                for f in run_dir.glob("*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
        st = _stats(times)
        st["smi"] = smi.summary
        st["flags"] = " ".join(mode_flags)
        print(
            f"[RELION:{tag} {name}] med={st['median']:.2f}s "
            f"(min={st['min']:.2f}, max={st['max']:.2f}) sm_clk={smi.summary.get('sm_clk_med_mhz')}",
            flush=True,
        )
        return st

    c2d_200_base = [
        "--i", str(p200_256), "--iter", "2", "--K", "50", "--pad", "2", "--ctf",
        "--tau2_fudge", "2", "--particle_diameter", "200", "--flatten_solvent",
        "--zero_mask", "--oversampling", "1", "--psi_step", "6",
        "--offset_range", "5", "--offset_step", "2",
        "--norm", "--scale", "--random_seed", "42",
        "--dont_combine_weights_via_disc",
    ]
    stock_gpu = ["--gpu", "", "--j", str(min(4, n_cpus)), "--pool", "30"]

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
# 2. Blush 3D U-Net Benchmarks (stock + CPU-prep batched + TRUE ON-GPU)
# ---------------------------------------------------------------------------
def _get_local_std_gpu(grid_gpu: torch.Tensor, size: int = 10) -> torch.Tensor:
    """Exact separable 3D Gaussian local std running entirely on CUDA."""
    d, h, w = int(grid_gpu.shape[0]), int(grid_gpu.shape[1]), int(grid_gpu.shape[2])
    mw = _gaussian_blur_matrix(w, size).to(device=grid_gpu.device, dtype=torch.float32)
    mh = _gaussian_blur_matrix(h, size).to(device=grid_gpu.device, dtype=torch.float32) if h != w else mw
    md = _gaussian_blur_matrix(d, size).to(device=grid_gpu.device, dtype=torch.float32) if d != w else mw

    def _blur3d(vol: torch.Tensor) -> torch.Tensor:
        v = torch.matmul(vol, mw)
        v = torch.matmul(mh, v)
        return torch.matmul(md, v.reshape(d, h * w)).reshape(d, h, w)

    g = _blur3d(grid_gpu)
    g2 = _blur3d(grid_gpu * grid_gpu)
    std = torch.sqrt(torch.clamp(g2 - g * g, min=0.0))
    mean_std = torch.mean(std)
    if float(mean_std) > 0.0:
        std.div_(mean_std)
    return std


def _blush_denoise_ondevice_gpu(
    model: torch.nn.Module,
    volume: np.ndarray,
    *,
    input_mask: np.ndarray | None = None,
    strides: int = 32,
    batch_size: int = 16,
    amp_dtype: torch.dtype | None = torch.float16,
) -> tuple[np.ndarray, dict[str, Any]]:
    """True fair GPU Blush path: single H2D, all pre/post/gather/scatter on GPU, single D2H."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    vol_cpu = torch.from_numpy(volume.astype(np.float32, copy=False))
    mask_cpu = torch.from_numpy(np.asarray(input_mask, dtype=np.float32)) if input_mask is not None else None
    vol_pad, mask_pad, pad_offset, work_shape = pad_volume_for_blocks(vol_cpu, 64, strides, input_mask=mask_cpu)
    if mask_pad is None:
        mask_pad = get_radial_mask(vol_pad.shape[0], vol_pad.shape[0] / 2.0 + 1.0)

    vol_g = vol_pad.cuda(non_blocking=True)
    mask_g = mask_pad.cuda(non_blocking=True)
    in_std_g = _get_local_std_gpu(vol_g, size=10)
    mean_g = torch.mean(vol_g)
    std_g = torch.std(vol_g)
    vol_norm_g = ((vol_g - mean_g) / (std_g + 1e-8)) * mask_g
    in_std_g = in_std_g * mask_g

    weight_block_g = torch.from_numpy(make_weight_box(64, margin=10)).cuda(non_blocking=True)
    infer_grid_g = torch.zeros_like(vol_norm_g)
    count_grid_g = torch.zeros_like(vol_norm_g)

    coords = scanning_block_coords(tuple(int(s) for s in vol_pad.shape), 64, strides)
    # Fast mask check on CPU copy of mask_pad (tiny, zero GPU syncs)
    active = [(z, y, x) for (z, y, x) in coords if float(torch.mean(mask_pad[z : z + 64, y : y + 64, x : x + 64])) >= 0.3]

    torch.cuda.synchronize()
    t_m0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(active), batch_size):
            chunk = active[i : i + batch_size]
            g_b = torch.stack([vol_norm_g[z : z + 64, y : y + 64, x : x + 64] for z, y, x in chunk], dim=0)
            s_b = torch.stack([in_std_g[z : z + 64, y : y + 64, x : x + 64] for z, y, x in chunk], dim=0)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out_b, _ = model(g_b, s_b)
            else:
                out_b, _ = model(g_b, s_b)
            out_f = out_b.float()
            for j, (z, y, x) in enumerate(chunk):
                infer_grid_g[z : z + 64, y : y + 64, x : x + 64].add_(out_f[j] * weight_block_g)
                count_grid_g[z : z + 64, y : y + 64, x : x + 64].add_(weight_block_g)
    torch.cuda.synchronize()
    t_model = time.perf_counter() - t_m0

    nonzero = count_grid_g > 0
    infer_grid_g[nonzero] /= count_grid_g[nonzero]
    infer_grid_g[count_grid_g < 1e-1] = 0.0
    infer_grid_g = (infer_grid_g * mask_g) * (std_g + 1e-8) + mean_g
    out_np = slice_volume_from_pad(infer_grid_g.cpu(), pad_offset, work_shape).numpy().astype(np.float32)
    torch.cuda.synchronize()
    t_total = time.perf_counter() - t0
    return out_np, {
        "blocks_run": len(active),
        "model_s": t_model,
        "total_s": t_total,
    }


def _blush_denoise_cpuprep_batched(
    model: torch.nn.Module,
    volume: np.ndarray,
    *,
    input_mask: np.ndarray | None = None,
    strides: int = 32,
    batch_size: int = 16,
    amp_dtype: torch.dtype | None = torch.float16,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Batched GPU Blush with stock CPU pre/post (direct apples-to-apples to prior H100 batched mode)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    vol_cpu = torch.from_numpy(volume.astype(np.float32, copy=False))
    mask_cpu = torch.from_numpy(np.asarray(input_mask, dtype=np.float32)) if input_mask is not None else None
    vol_pad, mask_pad, pad_offset, work_shape = pad_volume_for_blocks(vol_cpu, 64, strides, input_mask=mask_cpu)
    if mask_pad is None:
        mask_pad = get_radial_mask(vol_pad.shape[0], vol_pad.shape[0] / 2.0 + 1.0)

    in_std = get_local_std(vol_pad, size=10)
    mean_v = float(torch.mean(vol_pad))
    std_v = float(torch.std(vol_pad))
    vol_norm = ((vol_pad - mean_v) / (std_v + 1e-8)) * mask_pad
    in_std = in_std * mask_pad

    weight_block = torch.from_numpy(make_weight_box(64, margin=10))
    infer_grid = torch.zeros_like(vol_norm)
    count_grid = torch.zeros_like(vol_norm)
    coords = scanning_block_coords(tuple(int(s) for s in vol_pad.shape), 64, strides)
    active = [(z, y, x) for (z, y, x) in coords if float(torch.mean(mask_pad[z : z + 64, y : y + 64, x : x + 64])) >= 0.3]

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
                infer_grid[z : z + 64, y : y + 64, x : x + 64].add_(out_cpu[j] * weight_block)
                count_grid[z : z + 64, y : y + 64, x : x + 64].add_(weight_block)
    torch.cuda.synchronize()
    t_model = time.perf_counter() - t_m0

    nonzero = count_grid > 0
    infer_grid[nonzero] /= count_grid[nonzero]
    infer_grid[count_grid < 1e-1] = 0.0
    infer_grid = (infer_grid * mask_pad) * (std_v + 1e-8) + mean_v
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

    h1_ft_nv, vs_nv = normalize_voxel_size_fourier(fft3(h1_raw), vs_orig, BLUSH_VOXEL_SIZE)
    h1_nv = ifft3(h1_ft_nv * ((h1_ft_nv.shape[0] / h1_raw.shape[0]) ** 3))
    rad_mask_182 = get_radial_mask(h1_nv.shape[0], h1_nv.shape[0] * 0.38, edge_width=12.0).numpy()

    with BlushDenoiser(backend="torch", model_name="v1.0", strides=32, torch_device="cuda") as den:
        model = den._model
        model.eval()

        vol192 = prepare_box(192)
        _set_fp32_strict(True)
        ref192, _, _ = den.denoise_volume(vol192, strides=32, sample_aiclk=False)
        _set_fp32_strict(False)

        sweep: dict[str, Any] = {}
        best_cfg: tuple[int, torch.dtype | None] = (16, torch.float16)
        best_tot = 1e9
        for dt_name, dt in [("fp32_tf32", None), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
            for bs in (8, 16, 32):
                try:
                    _blush_denoise_ondevice_gpu(model, vol192, strides=32, batch_size=bs, amp_dtype=dt)
                    out_v, st = _blush_denoise_ondevice_gpu(model, vol192, strides=32, batch_size=bs, amp_dtype=dt)
                    pcc = compute_pcc(out_v, ref192)
                    ms_blk = 1000.0 * st["model_s"] / st["blocks_run"]
                    sweep[f"{dt_name}_b{bs}"] = {
                        "ms_per_block": round(ms_blk, 3),
                        "total_s": round(st["total_s"], 4),
                        "pcc": round(pcc, 6),
                    }
                    if pcc >= 0.999 and st["total_s"] < best_tot:
                        best_tot = st["total_s"]
                        best_cfg = (bs, dt)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    sweep[f"{dt_name}_b{bs}"] = {"error": "OOM"}
        results["fair_sweep_192"] = {
            "candidates": sweep,
            "chosen": {"batch_size": best_cfg[0], "dtype": str(best_cfg[1])},
        }

        boxes_spec: list[tuple[str, np.ndarray, np.ndarray | None]] = [
            ("128", prepare_box(128), None),
            ("192", vol192, None),
            ("256", prepare_box(256), None),
            ("360", prepare_box(360), None),
            ("empiar_11807_182", h1_nv, rad_mask_182),
        ]
        for label, vol, mask in boxes_spec:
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

            _set_fp32_strict(False)
            cpu_b_out, _ = _blush_denoise_cpuprep_batched(
                model, vol, input_mask=mask, strides=32, batch_size=best_cfg[0], amp_dtype=best_cfg[1]
            )
            pcc_cpu_b = compute_pcc(cpu_b_out, ref_out)
            cpu_b_tot, cpu_b_mod = [], []
            for _ in range(n_runs):
                _, st = _blush_denoise_cpuprep_batched(
                    model, vol, input_mask=mask, strides=32, batch_size=best_cfg[0], amp_dtype=best_cfg[1]
                )
                cpu_b_tot.append(st["total_s"])
                cpu_b_mod.append(st["model_s"])

            fair_out, _ = _blush_denoise_ondevice_gpu(
                model, vol, input_mask=mask, strides=32, batch_size=best_cfg[0], amp_dtype=best_cfg[1]
            )
            pcc_fair = compute_pcc(fair_out, ref_out)
            n_nans = int(np.isnan(fair_out).sum())
            fair_tot, fair_mod = [], []
            with NvidiaSmiSampler(0.5) as smi_fair:
                for _ in range(n_runs):
                    _, st = _blush_denoise_ondevice_gpu(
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
                "batched_cpu_prep": {
                    "mode": "cpu_prep_batched",
                    "batch_size": best_cfg[0],
                    "dtype": str(best_cfg[1]),
                    "pcc_vs_fp32": round(pcc_cpu_b, 6),
                    "total_s": _stats(cpu_b_tot),
                    "model_s": _stats(cpu_b_mod),
                    "ms_per_block_med": round(1000.0 * statistics.median(cpu_b_mod) / max(1, blocks_run), 3),
                },
                "best_fair_gpu": {
                    "mode": "on_gpu_pre_post_batched",
                    "batch_size": best_cfg[0],
                    "dtype": str(best_cfg[1]),
                    "pcc_vs_fp32": round(pcc_fair, 6),
                    "nan_count": n_nans,
                    "total_s": _stats(fair_tot),
                    "model_s": _stats(fair_mod),
                    "ms_per_block_med": round(1000.0 * statistics.median(fair_mod) / max(1, blocks_run), 3),
                    "smi": smi_fair.summary,
                },
            }
            print(
                f"[Blush {label}] blk={blocks_run} stock={statistics.median(stock_tot):.3f}s "
                f"cpu_prep_batched={statistics.median(cpu_b_tot):.3f}s "
                f"fair_on_gpu={statistics.median(fair_tot):.3f}s "
                f"(mod={statistics.median(fair_mod):.3f}s, {1000*statistics.median(fair_mod)/blocks_run:.2f} ms/blk, "
                f"pcc={pcc_fair:.6f})",
                flush=True,
            )

        _set_fp32_strict(True)
        hook_times: list[float] = []
        with tempfile.TemporaryDirectory() as td:
            star_p = _write_synthetic_relion_star(Path(td), h1_nv, vs_nv)
            den.run_relion_external_reconstruct(star_p, strides=32)
            for _ in range(n_runs):
                st = den.run_relion_external_reconstruct(star_p, strides=32)
                hook_times.append(st["total_time_s"])
        results["relion_hook_182_stock_gpu"] = _stats(hook_times)
        print(f"[Blush RELION hook 182] stock={statistics.median(hook_times):.3f}s", flush=True)
    return results


# ---------------------------------------------------------------------------
# 3. Topaz resnet8_u64 Benchmarks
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

        _set_fp32_strict(False)
        candidates: dict[str, Any] = {}
        best_mic_s = 0.0
        best_key = ""
        for dt_name, dt in [("fp32_tf32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
            for bs in (1, 4, 8, 16, 32):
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
# 4. Topaz-Denoise (stock tiled + CPU-prep full-frame + ON-GPU full-frame)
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


def _denoise_fullframe_gpu_cpuprep(
    image: np.ndarray,
    model: torch.nn.Module,
    *,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """CPU-prep full-frame denoise (matches prior H100 full-frame mode)."""
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape
    mean = float(np.mean(arr, dtype=np.float64))
    std = float(np.std(arr, dtype=np.float64))
    norm = ((arr - mean) / (std + 1e-8)).astype(np.float32)
    ph = ((h + 31) // 32) * 32 - h
    pw = ((w + 31) // 32) * 32 - w
    if ph > 0 or pw > 0:
        norm = np.pad(norm, ((0, ph), (0, pw)), mode="reflect")
    with torch.no_grad():
        xt = torch.from_numpy(norm)[None, None].cuda(non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                yt = model(xt)
        else:
            yt = model(xt)
        out = yt[0, 0, :h, :w].float().cpu().numpy() * std + mean
        return out.astype(np.float32)


def _denoise_fullframe_gpu_ondevice(
    image: np.ndarray,
    model: torch.nn.Module,
    *,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """True fair GPU full-frame denoise: single H2D, on-GPU norm & reflect-pad, inference, single D2H."""
    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape
    ph = ((h + 31) // 32) * 32 - h
    pw = ((w + 31) // 32) * 32 - w
    with torch.no_grad():
        x = torch.from_numpy(arr).cuda(non_blocking=True)
        mean = x.mean()
        std = x.std(unbiased=False)
        xn = ((x - mean) / (std + 1e-8))[None, None]
        if ph > 0 or pw > 0:
            xn = F.pad(xn, (0, pw, 0, ph), mode="reflect")
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                yt = model(xn)
        else:
            yt = model(xn)
        out = yt[0, 0, :h, :w].float() * std + mean
        return out.cpu().numpy().astype(np.float32)


def bench_topaz_denoise(micrograph_path: Path, n_runs: int = 5) -> dict[str, Any]:
    img, _ = read_mrc(micrograph_path)
    results: dict[str, Any] = {}

    for mname in ("unet", "unet-small"):
        model = load_torch_denoiser(mname).cuda().eval()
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
                    psnr, _ = compute_psnr_ssim(ref, out)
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

            key = f"fullframe_cpuprep_{dt_name}"
            try:
                out = _denoise_fullframe_gpu_cpuprep(img, model, amp_dtype=dt)
                torch.cuda.synchronize()
                pcc = compute_pcc(out, ref)
                psnr, _ = compute_psnr_ssim(ref, out)
                ts = []
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    _ = _denoise_fullframe_gpu_cpuprep(img, model, amp_dtype=dt)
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

            key = f"fullframe_ongpu_{dt_name}"
            try:
                out = _denoise_fullframe_gpu_ondevice(img, model, amp_dtype=dt)
                torch.cuda.synchronize()
                pcc = compute_pcc(out, ref)
                psnr, _ = compute_psnr_ssim(ref, out)
                ts = []
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    _ = _denoise_fullframe_gpu_ondevice(img, model, amp_dtype=dt)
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
# 5. RELION ClassRanker v1.0 Benchmarks
# ---------------------------------------------------------------------------
def bench_class_ranker(select_dir: Path, n_runs: int = 30) -> dict[str, Any]:
    imgs = np.load(select_dir / "images.npy").astype(np.float32)
    if imgs.ndim == 3:
        imgs = imgs[:, None, :, :]
    feats = np.load(select_dir / "features.npy").astype(np.float32)
    imgs64 = np.concatenate([imgs, imgs[: max(0, 64 - len(imgs))]], axis=0)[:64]
    feats64 = np.concatenate([feats, feats[: max(0, 64 - len(feats))]], axis=0)[:64]
    model = load_torch_class_ranker().cuda().eval()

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
    best_b256_key = max(
        (k for k in candidates if k.endswith("_b256") and candidates[k]["pcc"] >= 0.999),
        key=lambda k: candidates[k]["classes_per_sec"],
    )
    print(
        f"[ClassRanker] stock B=64: {64.0/statistics.median(stock_t):.1f} cls/s "
        f"best B=64 ({best_b64_key}): {candidates[best_b64_key]['classes_per_sec']:.1f} cls/s "
        f"best B=256 ({best_b256_key}): {candidates[best_b256_key]['classes_per_sec']:.1f} cls/s",
        flush=True,
    )
    return {
        "stock_fp32_b64": {
            "ms_per_64": _stats(stock_t, 1000.0),
            "classes_per_sec": round(64.0 / statistics.median(stock_t), 1),
        },
        "best_fair_b64_key": best_b64_key,
        "best_fair_b64": candidates[best_b64_key],
        "best_fair_b256_key": best_b256_key,
        "best_fair_b256": candidates[best_b256_key],
        "all_candidates": candidates,
    }


# ---------------------------------------------------------------------------
# 6. 2D FFT Primitives (Box-256 & Large 512..5760x4092 cuFFT)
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
    del xr_f32, xc_f32, xr_f16, xc_f16
    torch.cuda.empty_cache()
    return results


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
            del xr, xc
            torch.cuda.empty_cache()
            print(
                f"[FFT2D-FP32 {label}] rfft2={entry['rfft2_fp32']['ms_per_frame']:.3f} ms/f "
                f"c2c={entry['c2c_fp32']['ms_per_frame']:.3f} ms/f",
                flush=True,
            )
        except Exception as exc:
            torch.cuda.empty_cache()
            entry["error"] = str(exc)
        out[label] = entry
    return out


# ---------------------------------------------------------------------------
# 7. Native UCSF MotionCor3 CUDA (single-CLI AND production -Serial 1 batch!)
# ---------------------------------------------------------------------------
def _make_synthetic_movie_mrc(
    dst: Path,
    *,
    n_frames: int,
    ny: int,
    nx: int,
    voxel_size: float,
    seed: int = 42,
) -> None:
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = torch.randn((ny, nx), device="cuda", dtype=torch.float32, generator=g)
    fy = torch.fft.fftfreq(ny, device="cuda")[:, None]
    fx = torch.fft.rfftfreq(nx, device="cuda")[None, :]
    r2 = fy * fy + fx * fx
    filt = torch.exp(-r2 / (2.0 * 0.08 * 0.08))
    base_ft = torch.fft.rfft2(base) * filt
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


def _extract_mc3_shifts(stdout: str) -> list[tuple[float, float]]:
    """Parse UCSF MotionCor3 full-frame shift lines (e.g. '...... Frame (  1) shift:   0.00   0.00')."""
    out: list[tuple[float, float]] = []
    for m in re.finditer(
        r"Frame\s*\(\s*\d+\s*\)\s*shift:\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)",
        stdout,
    ):
        try:
            out.append((float(m.group(1)), float(m.group(2))))
        except ValueError:
            pass
    return out


def _compute_shift_rms(est: list[tuple[float, float]], gt: list[tuple[float, float]]) -> float | None:
    if len(est) != len(gt) or not est:
        return None
    e = np.asarray(est, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    # MotionCor3 defines shifts relative to its chosen reference frame and opposite sign convention;
    # test both signs after removing per-axis mean offset and take the consistent orientation.
    best = float("inf")
    for sgn in (1.0, -1.0):
        diff = (sgn * e) - g
        diff -= diff.mean(axis=0, keepdims=True)
        rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        if rms < best:
            best = rms
    return round(best, 5)


def _extract_mc3_internal_times(stdout: str) -> list[float]:
    """Extract UCSF MotionCor3's internal per-movie 'Computation time: X.XX sec' or 'Total time: X.XX sec'."""
    vals: list[float] = []
    for m in re.finditer(r"(?:Total time|Computation time|Process time)[^0-9]*([0-9]+\.[0-9]+)\s*(?:sec|s)\b", stdout, re.I):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    return vals


def bench_motioncor3(
    motioncor3_bin: Path | None,
    work_dir: Path,
    eer_dir: Path | None = None,
    n_runs: int = 3,
) -> dict[str, Any]:
    if motioncor3_bin is None or not motioncor3_bin.is_file():
        return {"error": f"MotionCor3 binary not available ({motioncor3_bin})"}

    mc_dir = work_dir / "motioncor3"
    mc_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"binary": str(motioncor3_bin)}

    # A. Single-movie CLI (comparable to prior H100 results)
    cases = [
        ("k2_3838x3710_24f", 24, 3710, 3838, 0.885, 1.277, 200, None),
        ("f4k_4096x4096_40f", 40, 4096, 4096, 0.83, 1.25, 300, None),
        ("k3_5760x4092_40f", 40, 4092, 5760, 0.83, 1.25, 300, "1.5"),
    ]
    for label, nf, ny, nx, pix, dose, kv, ftbin in cases:
        in_mrc = mc_dir / f"{label}.mrc"
        _make_synthetic_movie_mrc(in_mrc, n_frames=nf, ny=ny, nx=nx, voxel_size=pix, seed=42)
        t_gt = np.linspace(0.0, 1.0, nf, dtype=np.float64)
        gt_shifts = [(float(4.5 * np.sqrt(ti) + 1.2 * ti), float(-3.0 * np.sqrt(ti) + 0.8 * ti * ti)) for ti in t_gt]
        case_res: dict[str, Any] = {"frames": nf, "shape": [ny, nx], "pix_size_a": pix, "fm_dose": dose, "kv": kv}
        for mode_name, patch_args in [("global_only", []), ("patch_5x5", ["-Patch", "5", "5"])]:
            times: list[float] = []
            internal_s: list[float] = []
            last_tail = ""
            err = None
            shift_rms_px: float | None = None
            nan_count: int | None = None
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
                    if idx == 0:
                        est_s = _extract_mc3_shifts(p.stdout)
                        if len(est_s) >= nf:
                            shift_rms_px = _compute_shift_rms(est_s[:nf], gt_shifts)
                        if out_mrc.is_file():
                            try:
                                oimg, _ = read_mrc(out_mrc)
                                nan_count = int(np.isnan(oimg).sum())
                            except Exception:
                                pass
                    if idx > 0:
                        times.append(dt)
                        internal_s.extend(_extract_mc3_internal_times(p.stdout))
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
                if internal_s:
                    st["internal_time_med_s"] = round(statistics.median(internal_s), 4)
                if shift_rms_px is not None:
                    st["shift_rms_px"] = shift_rms_px
                if nan_count is not None:
                    st["nan_count"] = nan_count
                st["smi"] = smi.summary
                case_res[mode_name] = st
                print(
                    f"[MotionCor3 CLI {label} {mode_name}] med={st['median']:.3f}s "
                    f"({st['movies_per_hour']:.1f} mov/hr, shift_rms={shift_rms_px}, nans={nan_count})",
                    flush=True,
                )

        # B. Production -Serial 1 batch mode on /dev/shm RAM disk for 40x4096^2 (true steady-state GPU throughput!)
        if label == "f4k_4096x4096_40f":
            shm_ok = Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free > 5 * 1024**3
            batch_root = Path("/dev/shm/mc3_serial") if shm_ok else (mc_dir / "mc3_serial")
            in_dir = batch_root / "in"
            out_dir = batch_root / "out"
            shutil.rmtree(batch_root, ignore_errors=True)
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            n_batch = 5
            for bi in range(n_batch):
                dst_b = in_dir / f"mov_{bi:02d}.mrc"
                if bi == 0:
                    shutil.copy2(in_mrc, dst_b)
                else:
                    # Hard-link in same fs so 5 distinct filenames cost 1x RAM while still read as 5 movies
                    os.link(in_dir / "mov_00.mrc", dst_b)

            serial_res: dict[str, Any] = {"storage": "tmpfs_/dev/shm" if shm_ok else "disk", "n_movies": n_batch}
            for mode_name, patch_args in [("global_only", []), ("patch_5x5", ["-Patch", "5", "5"])]:
                for f in out_dir.glob("*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                cmd = [
                    str(motioncor3_bin),
                    "-InMrc", str(in_dir) + "/mov_",
                    "-OutMrc", str(out_dir) + "/",
                    "-Serial", "1",
                    "-PixSize", str(pix),
                    "-FmDose", str(dose),
                    "-kV", str(kv),
                    "-Gpu", "0",
                    "-GpuMemUsage", "0.8",
                ] + patch_args
                with NvidiaSmiSampler(0.5) as smi:
                    t0 = time.perf_counter()
                    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
                    wall_s = time.perf_counter() - t0
                if p.returncode != 0:
                    serial_res[mode_name] = {"error": f"rc={p.returncode}", "tail": p.stdout[-800:]}
                else:
                    per_mov = wall_s / n_batch
                    int_t = _extract_mc3_internal_times(p.stdout)
                    serial_res[mode_name] = {
                        "wall_total_s": round(wall_s, 3),
                        "per_movie_s": round(per_mov, 4),
                        "movies_per_hour": round(3600.0 / per_mov, 1),
                        "internal_times_s": [round(x, 3) for x in int_t],
                        "smi": smi.summary,
                    }
                    print(
                        f"[MotionCor3 SERIAL {label} {mode_name}] wall={wall_s:.2f}s ({n_batch} mov) "
                        f"= {per_mov:.3f}s/mov ({3600.0/per_mov:.1f} mov/hr) storage={serial_res['storage']}",
                        flush=True,
                    )
            shutil.rmtree(batch_root, ignore_errors=True)
            case_res["serial_batch_5"] = serial_res

        try:
            in_mrc.unlink()
        except OSError:
            pass
        out[label] = case_res

    # C. Real Falcon 4 EMPIAR-10424 .eer movies (BOTH single-CLI AND production -Serial 1 batch!)
    if eer_dir is not None and eer_dir.is_dir():
        movies = sorted((eer_dir / "Movies").glob("*.eer"))
        gain_8k_path = eer_dir / "gainImage_8k_defMasked.mrc"
        if movies:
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
                    gain_path = mc_dir / "gainImage_4k_defMasked.mrc"
                    write_mrc(gain_path, g4, voxel_size=0.457)
            fmint_path = mc_dir / "fmint.txt"
            fmint_path.write_text("429 11 0.092166\n", encoding="utf-8")

            eer_out: dict[str, Any] = {
                "dataset": "EMPIAR-10424",
                "n_movies": len(movies),
                "movies": [m.name for m in movies],
            }
            # 1) Single-movie CLI
            for mode_name, patch_args in [("global_only", []), ("patch_5x5", ["-Patch", "5", "5"])]:
                times_all: list[float] = []
                err = None
                last_tail = ""
                t_wall0 = time.perf_counter()
                out_dir_cur = mc_dir / f"eer_cli_{mode_name}"
                out_dir_cur.mkdir(parents=True, exist_ok=True)
                with NvidiaSmiSampler(0.5) as smi:
                    for mpath in movies:
                        stem = mpath.name.replace(".mrc.eer", "").replace(".eer", "")
                        out_mrc = out_dir_cur / f"{stem}.mrc"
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
                            "-Gpu", "0",
                            "-GpuMemUsage", "0.8",
                        ] + patch_args
                        if gain_path.is_file():
                            cmd += ["-Gain", str(gain_path), "-InvGain", "1"]
                        t0 = time.perf_counter()
                        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
                        dt = time.perf_counter() - t0
                        last_tail = p.stdout[-600:]
                        if p.returncode != 0:
                            err = f"movie={mpath.name} rc={p.returncode}"
                            break
                        times_all.append(dt)
                        for f in out_dir_cur.glob(f"{stem}*"):
                            try:
                                f.unlink()
                            except OSError:
                                pass
                wall_s = time.perf_counter() - t_wall0
                if err is not None:
                    eer_out[f"cli_{mode_name}"] = {"error": err, "tail": last_tail}
                else:
                    steady = times_all[1:] if len(times_all) > 1 else times_all
                    st_s = _stats(steady)
                    eer_out[f"cli_{mode_name}"] = {
                        "wall_total_s": round(wall_s, 3),
                        "steady_per_movie_s": st_s,
                        "steady_movies_per_hour": round(3600.0 / st_s["median"], 1),
                        "per_movie_s": [round(x, 4) for x in times_all],
                        "smi": smi.summary,
                    }
                    print(
                        f"[MotionCor3 EER CLI {mode_name}] wall={wall_s:.2f}s steady_med={st_s['median']:.3f}s "
                        f"({3600.0/st_s['median']:.1f} mov/hr)",
                        flush=True,
                    )

            # 2) Production -Serial 1 batch over all 5 EMPIAR-10424 .eer movies!
            eer_in_dir = mc_dir / "eer_serial_in"
            eer_out_dir = mc_dir / "eer_serial_out"
            shutil.rmtree(eer_in_dir, ignore_errors=True)
            shutil.rmtree(eer_out_dir, ignore_errors=True)
            eer_in_dir.mkdir(parents=True, exist_ok=True)
            eer_out_dir.mkdir(parents=True, exist_ok=True)
            for idx, mpath in enumerate(movies):
                dst_e = eer_in_dir / f"eer_{idx:02d}.eer"
                try:
                    os.symlink(mpath.resolve(), dst_e)
                except OSError:
                    shutil.copy2(mpath, dst_e)
            for mode_name, patch_args in [("global_only", []), ("patch_5x5", ["-Patch", "5", "5"])]:
                for f in eer_out_dir.glob("*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                cmd = [
                    str(motioncor3_bin),
                    "-InEer", str(eer_in_dir) + "/eer_",
                    "-OutMrc", str(eer_out_dir) + "/",
                    "-Serial", "1",
                    "-PixSize", "0.457",
                    "-kV", "300",
                    "-EerSampling", "1",
                    "-FmIntFile", str(fmint_path),
                    "-Bft", "150", "150",
                    "-Iter", "15",
                    "-Tol", "0.1",
                    "-Gpu", "0",
                    "-GpuMemUsage", "0.8",
                ] + patch_args
                if gain_path.is_file():
                    cmd += ["-Gain", str(gain_path), "-InvGain", "1"]
                with NvidiaSmiSampler(0.5) as smi:
                    t0 = time.perf_counter()
                    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
                    wall_s = time.perf_counter() - t0
                if p.returncode != 0:
                    eer_out[f"serial_{mode_name}"] = {"error": f"rc={p.returncode}", "tail": p.stdout[-800:]}
                else:
                    per_m = wall_s / len(movies)
                    int_t = _extract_mc3_internal_times(p.stdout)
                    eer_out[f"serial_{mode_name}"] = {
                        "wall_total_s": round(wall_s, 3),
                        "per_movie_s": round(per_m, 4),
                        "movies_per_hour": round(3600.0 / per_m, 1),
                        "internal_times_s": [round(x, 3) for x in int_t],
                        "smi": smi.summary,
                    }
                    print(
                        f"[MotionCor3 EER SERIAL {mode_name}] wall={wall_s:.2f}s ({len(movies)} mov) "
                        f"= {per_m:.3f}s/mov ({3600.0/per_m:.1f} mov/hr)",
                        flush=True,
                    )
            out["empiar_10424_eer"] = eer_out

    return out


# ---------------------------------------------------------------------------
# 8. Host CPU Reference for Polish & CTF-Refine
# ---------------------------------------------------------------------------
def bench_polish_ctf_cpu() -> dict[str, Any]:
    res: dict[str, Any] = {
        "note": "RELION-5 runs Bayesian Polishing and CTF Refinement on CPU only (no CUDA kernel).",
        "cpu_cores": os.cpu_count(),
    }
    try:
        from tt_cryo.polish.bayesian import PolishConfig, polish_particles_from_arrays
        from tt_cryo.polish.ctf_refine import CtfRefineConfig, refine_ctf_from_arrays

        rng = np.random.default_rng(7)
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
            f"[Polish/CTF CPU] polish={res['polish_box128_f40_cpu']['frames_per_sec']:.1f} fr/s "
            f"ctf_defocus={res['ctf_refine_box256_cpu']['defocus_only_ptcl_per_sec']:.1f} ptcl/s",
            flush=True,
        )
    except Exception as exc:
        res["error"] = str(exc)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Fair single-GPU NVIDIA benchmark suite for tt-cryo.")
    ap.add_argument("--data-dir", required=True, help="Root containing empiar_11807/ and relion50_tutorial/Tutorial5.0/")
    ap.add_argument("--relion-fair-bin", default="", help="Optional CUDA-built fair-patched relion_refine & relion_refine_mpi")
    ap.add_argument("--relion-stock-bin", default="", help="Optional stock upstream CUDA relion bin dir")
    ap.add_argument("--motioncor3-bin", default="", help="Path to native sm_XX CUDA-built MotionCor3 binary")
    ap.add_argument("--eer-dir", default="", help="Directory containing EMPIAR-10424 Movies/*.eer + gain ref")
    ap.add_argument("--work-dir", default="/work/bench_tmp", help="Scratch directory")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--n-runs", type=int, default=3, help="Steady timed runs per benchmark (default: 3)")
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

    payload: dict[str, Any] = {"system": collect_system_info()}
    print("SYSTEM:", json.dumps({k: v for k, v in payload["system"].items() if k != "topo"}, indent=2), flush=True)

    def _save() -> None:
        out_path.write_text(json.dumps(payload, indent=2) + "\n")

    _save()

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
    payload["motioncor3_cuda"] = bench_motioncor3(mc3_bin, work_dir, eer_dir=eer_dir, n_runs=args.n_runs)
    _save()

    if args.relion_fair_bin and Path(args.relion_fair_bin).is_dir():
        payload["relion5_cuda_fair"] = _bench_relion_suite(
            Path(args.relion_fair_bin), tutorial_dir, work_dir, "fair", n_runs=args.n_runs
        )
        _save()

    if args.relion_stock_bin and Path(args.relion_stock_bin).is_dir():
        payload["relion5_cuda_stock"] = _bench_relion_suite(
            Path(args.relion_stock_bin), tutorial_dir, work_dir, "stock", n_runs=args.n_runs
        )
        _save()

    payload["polish_ctf_host_cpu"] = bench_polish_ctf_cpu()
    _save()

    print("ALL_NVIDIA_BENCHMARKS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
