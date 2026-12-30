#!/usr/bin/env python3
"""Benchlocked Blackhole benchmark and fp64 parity suite for Bayesian Polishing and CTF Refinement."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import threading
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from typing import Any

import numpy as np

from tt_cryo.polish._common import (
    beam_tilt_to_odd_zernike,
    eval_ctf_2d,
    odd_zernike_basis,
    open_device_2cq,
    rfft2_freq_grid,
)
from tt_cryo.polish.bayesian import PolishConfig, polish_particles_from_arrays
from tt_cryo.polish.ctf_refine import CtfRefineConfig, refine_ctf_from_arrays


def _make_polish_synth(
    n_part: int,
    n_frames: int,
    box: int,
    *,
    snr: float = 0.4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 4000.0, size=(n_part, 2))
    yy, xx = np.mgrid[:box, :box]
    cy, cx = box // 2, box // 2
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    base_sig = np.exp(-r2 / (2.0 * (0.14 * box) ** 2))
    refs = np.empty((n_part, box, box), dtype=np.float64)
    for p in range(n_part):
        blob = rng.standard_normal((box, box)) * base_sig
        refs[p] = blob / (np.std(blob) + 1e-12)

    t = np.linspace(0.0, 1.0, n_frames)
    true_traj = np.zeros((n_part, n_frames, 2), dtype=np.float64)
    glob_x = 1.8 * np.sin(1.4 * np.pi * t) + 0.8 * t
    glob_y = -1.2 * t + 0.5 * np.cos(1.1 * np.pi * t) - 0.5
    for p in range(n_part):
        px_s = (coords[p, 0] - 2000.0) / 2000.0
        py_s = (coords[p, 1] - 2000.0) / 2000.0
        true_traj[p, :, 0] = glob_x + 0.35 * px_s * t
        true_traj[p, :, 1] = glob_y + 0.35 * py_s * t

    kx_f = np.fft.rfftfreq(box)
    ky_f = np.fft.fftfreq(box)
    ref_fft = np.fft.rfft2(refs, axes=(-2, -1))
    frames = np.empty((n_part, n_frames, box, box), dtype=np.float64)
    noise_std = 1.0 / max(snr, 1e-3)
    for f in range(n_frames):
        dx = true_traj[:, f, 0][:, None, None]
        dy = true_traj[:, f, 1][:, None, None]
        phase = np.exp(-2j * np.pi * (dx * kx_f[None, None, :] + dy * ky_f[None, :, None]))
        shifted = np.fft.irfft2(ref_fft * phase, s=(box, box), axes=(-2, -1))
        frames[:, f] = shifted + noise_std * rng.standard_normal((n_part, box, box))
    return frames, refs, coords, true_traj


def _make_ctf_synth(n_p: int, box: int, *, seed: int = 123, full_aberrations: bool = True) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pix = 1.0
    kx, ky, _ = rfft2_freq_grid(box, pix)
    du0 = rng.uniform(10000.0, 20000.0, size=n_p)
    dv0 = du0 + 250.0
    ang0 = rng.uniform(0.0, 180.0, size=n_p)
    true_dz = rng.uniform(-500.0, 500.0, size=n_p)
    ref_imgs = rng.standard_normal((n_p, box, box))
    ref_fft = np.fft.rfft2(ref_imgs)
    if full_aberrations:
        k_scale = 0.5 / pix
        true_odd = beam_tilt_to_odd_zernike(0.35, -0.20, voltage_kv=300.0, cs_mm=2.7, k_scale=k_scale)
        true_odd[2] = 0.15
        true_even = np.array([0.04, 0.08, -0.10, 0.06, 0.05, -0.04, 0.14, -0.06, 0.09], dtype=np.float64)
        odd_phase = np.tensordot(true_odd, odd_zernike_basis(kx, ky, k_scale), axes=([0], [0]))
        ctf_true = eval_ctf_2d(
            kx,
            ky,
            defocus_u=du0 + true_dz,
            defocus_v=dv0 + true_dz,
            defocus_angle_deg=ang0,
            voltage_kv=300.0,
            cs_mm=2.7,
            amp_contrast=0.1,
            even_zernike=true_even,
            k_scale=k_scale,
        )
        obs_imgs = np.fft.irfft2(ref_fft * ctf_true * np.exp(1j * odd_phase)[None, :, :], s=(box, box))
        obs_imgs = obs_imgs + 0.05 * rng.standard_normal((n_p, box, box))
    else:
        ctf_true = eval_ctf_2d(
            kx,
            ky,
            defocus_u=du0 + true_dz,
            defocus_v=dv0 + true_dz,
            defocus_angle_deg=ang0,
            voltage_kv=300.0,
            cs_mm=2.7,
            amp_contrast=0.1,
        )
        obs_imgs = np.fft.irfft2(ref_fft * ctf_true, s=(box, box)) + 0.2 * rng.standard_normal((n_p, box, box))
    return dict(obs=obs_imgs, ref=ref_imgs, du0=du0, dv0=dv0, ang0=ang0, true_dz=true_dz)


class _AiclkSampler:
    def __init__(self, card: int) -> None:
        self._path = f"/sys/class/tenstorrent/tenstorrent!{card}/tt_aiclk"
        self._stop = threading.Event()
        self.samples: list[int] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(int(Path(self._path).read_text().strip()))
            except Exception:
                pass
            time.sleep(0.01)

    def __enter__(self) -> "_AiclkSampler":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def summary(self) -> tuple[int, int]:
        if not self.samples:
            val = int(Path(self._path).read_text().strip())
            return val, val
        return max(self.samples), min(self.samples)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", type=int, default=int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0]))
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--results", type=Path, default=Path("results/polish_ctf_qb2.json"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--parity-only", action="store_true", help="run the device vs fp64 parity checks and skip the timings")
    args = ap.parse_args()

    existing = json.loads(args.results.read_text()) if args.results.exists() else {}
    dev = open_device_2cq(args.chip)

    import ttnn

    try:
        # 1. Parity checks
        parity_polish: dict[str, Any] = {}
        for box in (128, 256, 360):
            frames, refs, coords, true_traj = _make_polish_synth(6, 20, box, snr=0.4, seed=box)
            r_cpu = polish_particles_from_arrays(frames, refs, coords, config=PolishConfig(backend="cpu"))
            with _AiclkSampler(args.chip) as clk:
                r_tt = polish_particles_from_arrays(
                    frames.astype(np.float32),
                    refs.astype(np.float32),
                    coords,
                    config=PolishConfig(backend="tt", chip=args.chip),
                    device=dev,
                )
            clk_max, clk_min = clk.summary()
            shift_rms = float(np.sqrt(np.mean((r_tt.trajectories_px - r_cpu.trajectories_px) ** 2)))
            gt_err = float(np.sqrt(np.mean((r_tt.trajectories_px - true_traj) ** 2)))
            pcc = float(
                np.corrcoef(
                    r_tt.polished_particles.ravel().astype(np.float64),
                    r_cpu.polished_particles.ravel().astype(np.float64),
                )[0, 1]
            )
            nans = int(np.isnan(r_tt.polished_particles).sum() + np.isnan(r_tt.trajectories_px).sum())
            ok = shift_rms < 0.05 and gt_err < 0.15 and pcc >= 0.999 and nans == 0 and clk_min >= 1200
            parity_polish[f"box_{box}"] = {
                "shift_rms_vs_fp64_px": round(shift_rms, 6),
                "traj_err_vs_gt_px": round(gt_err, 5),
                "stack_pcc_vs_fp64": round(pcc, 6),
                "nans": nans,
                "aiclk_mhz": clk_max,
                "aiclk_min_mhz": clk_min,
                "pass": ok,
            }
            print(
                f"PARITY Polish {box}: shift_rms={shift_rms:.6f} px, gt_err={gt_err:.5f} px, "
                f"pcc={pcc:.6f}, nans={nans}, aiclk={clk_min}-{clk_max} MHz, pass={ok}",
                flush=True,
            )

        ds_p = _make_ctf_synth(192, 256, seed=123, full_aberrations=True)
        cfg_cpu = CtfRefineConfig(
            fit_defocus=True, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="cpu"
        )
        cfg_tt = CtfRefineConfig(
            fit_defocus=True, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="tt", chip=args.chip
        )
        c_cpu = refine_ctf_from_arrays(ds_p["obs"], ds_p["ref"], ds_p["du0"], ds_p["dv0"], ds_p["ang0"], config=cfg_cpu)
        with _AiclkSampler(args.chip) as clk:
            c_tt = refine_ctf_from_arrays(
                ds_p["obs"].astype(np.float32),
                ds_p["ref"].astype(np.float32),
                ds_p["du0"],
                ds_p["dv0"],
                ds_p["ang0"],
                config=cfg_tt,
                device=dev,
            )
        clk_max, clk_min = clk.summary()
        def_rms = float(np.sqrt(np.mean((c_tt.defocus_shifts_a - c_cpu.defocus_shifts_a) ** 2)))
        def_gt = float(np.sqrt(np.mean((c_tt.defocus_shifts_a - ds_p["true_dz"]) ** 2)))
        bt_err = math.hypot(
            c_tt.beam_tilt_mrad[0] - c_cpu.beam_tilt_mrad[0],
            c_tt.beam_tilt_mrad[1] - c_cpu.beam_tilt_mrad[1],
        )
        odd_rel = float(np.linalg.norm(c_tt.odd_zernike - c_cpu.odd_zernike) / np.linalg.norm(c_cpu.odd_zernike))
        even_rel = float(np.linalg.norm(c_tt.even_zernike - c_cpu.even_zernike) / np.linalg.norm(c_cpu.even_zernike))
        mag_pct = float(np.max(np.abs(c_tt.mag_matrix - c_cpu.mag_matrix))) * 100.0
        nans = int(
            np.isnan(c_tt.defocus_shifts_a).sum()
            + np.isnan(c_tt.odd_zernike).sum()
            + np.isnan(c_tt.even_zernike).sum()
            + np.isnan(c_tt.mag_matrix).sum()
        )
        ctf_ok = (
            def_rms < 5.0
            and bt_err < 0.01
            and odd_rel < 0.01
            and even_rel < 0.01
            and mag_pct < 0.05
            and nans == 0
            and clk_min >= 1200
        )
        parity_ctf = {
            "box_256": {
                "defocus_rms_vs_fp64_a": round(def_rms, 5),
                "defocus_rms_vs_gt_a": round(def_gt, 3),
                "beamtilt_err_mrad": round(bt_err, 6),
                "odd_zernike_rel_err": round(odd_rel, 6),
                "even_zernike_rel_err": round(even_rel, 6),
                "aniso_mag_err_pct": round(mag_pct, 6),
                "nans": nans,
                "aiclk_mhz": clk_max,
                "aiclk_min_mhz": clk_min,
                "pass": ctf_ok,
            }
        }
        print(
            f"PARITY CTF 256 (192 ptcl, 2 chunks): def_rms={def_rms:.5f} A, bt_err={bt_err:.6f} mrad, "
            f"odd_rel={odd_rel*100:.4f}%, even_rel={even_rel*100:.4f}%, mag_err={mag_pct:.5f}%, "
            f"nans={nans}, aiclk={clk_min}-{clk_max} MHz, pass={ctf_ok}",
            flush=True,
        )

        if args.parity_only:
            if args.write:
                stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                doc = {"chip": args.chip, "timestamp_utc": stamp,
                       "parity": {"polish": parity_polish, "ctf_refine": parity_ctf}}
                args.results.write_text(json.dumps(doc, indent=2) + "\n")
                print(f"Wrote {args.results}", flush=True)
            return

        # 2. Polish benchmarks
        bench_polish: dict[str, Any] = {}
        for key, n_p, n_f, box in [
            ("box_128_f40", 256, 40, 128),
            ("box_256_f40", 128, 40, 256),
        ]:
            frames, refs, coords, _ = _make_polish_synth(n_p, n_f, box, snr=0.4, seed=42)
            frames_f32 = frames.astype(np.float32)
            refs_f32 = refs.astype(np.float32)
            cfg = PolishConfig(backend="tt", chip=args.chip)
            # Warmup
            polish_particles_from_arrays(frames_f32, refs_f32, coords, config=cfg, device=dev)
            times, xcs, gps, res = [], [], [], []
            with _AiclkSampler(args.chip) as clk:
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    r = polish_particles_from_arrays(frames_f32, refs_f32, coords, config=cfg, device=dev)
                    times.append(time.perf_counter() - t0)
                    xcs.append(r.xcorr_s)
                    gps.append(r.gp_s)
                    res.append(r.reextract_s)
            clk_max, clk_min = clk.summary()
            idx = sorted(range(args.iters), key=lambda i: times[i])[args.iters // 2]
            med = times[idx]
            total_frames = n_p * n_f
            prev = existing.get("benchmarks", {}).get("polish", {}).get(key, {})
            cpu_info = prev.get("cpu_16core", {})
            g1_info = prev.get("blackhole_1chip_g1_baseline", {})
            cpu_s = float(cpu_info.get("elapsed_s", 0.0))
            cpu_xc_s = float(cpu_info.get("xcorr_s", 0.0))
            g1_s = float(g1_info.get("elapsed_s", 0.0))
            proj_100k = (100000.0 / (n_p / med)) / 60.0
            bench_polish[key] = {
                "n_particles": n_p,
                "n_frames": n_f,
                "total_frames": total_frames,
                "box_size": box,
                "blackhole_1chip": {
                    "elapsed_s": round(med, 4),
                    "xcorr_s": round(xcs[idx], 4),
                    "gp_s": round(gps[idx], 4),
                    "reextract_s": round(res[idx], 4),
                    "particles_per_s": round(n_p / med, 2),
                    "frames_per_s": round(total_frames / med, 1),
                    "projected_100k_min_1chip": round(proj_100k, 2),
                    "projected_100k_min_4chip_qb2": round(proj_100k / 4.0, 2),
                    "projected_100k_min_32chip_galaxy": round(proj_100k / 32.0, 2),
                    "aiclk_mhz": clk_max,
                    "aiclk_min_mhz": clk_min,
                },
                "blackhole_1chip_g1_baseline": g1_info,
                "cpu_16core": cpu_info,
                "speedup_1chip_vs_cpu16": round(cpu_s / med, 2) if cpu_s > 0 else None,
                "xcorr_speedup_1chip_vs_cpu16": round(cpu_xc_s / xcs[idx], 2) if cpu_xc_s > 0 else None,
                "speedup_vs_g1_baseline": round(g1_s / med, 2) if g1_s > 0 else None,
            }
            print(
                f"BENCH Polish {key}: median={med:.4f} s ({total_frames/med:.0f} fr/s, "
                f"{cpu_s/med:.2f}x vs CPU) [xc={xcs[idx]:.4f} gp={gps[idx]:.4f} re={res[idx]:.4f}], "
                f"aiclk={clk_min}-{clk_max} MHz, all={[round(x,4) for x in times]}",
                flush=True,
            )

        # 3. CTF Refine benchmarks (1,024 particles at box=256)
        ds_c = _make_ctf_synth(1024, 256, seed=42, full_aberrations=True)
        obs_f32 = ds_c["obs"].astype(np.float32)
        ref_f32 = ds_c["ref"].astype(np.float32)
        bench_ctf: dict[str, Any] = {}
        for key, cfg in [
            (
                "box_256_defocus_only",
                CtfRefineConfig(
                    fit_defocus=True, fit_beamtilt=False, fit_aberrations=False, fit_aniso_mag=False, backend="tt", chip=args.chip
                ),
            ),
            (
                "box_256_full_all_modes",
                CtfRefineConfig(
                    fit_defocus=True, fit_beamtilt=True, fit_aberrations=True, fit_aniso_mag=True, backend="tt", chip=args.chip
                ),
            ),
        ]:
            refine_ctf_from_arrays(obs_f32, ref_f32, ds_c["du0"], ds_c["dv0"], ds_c["ang0"], config=cfg, device=dev)
            times = []
            with _AiclkSampler(args.chip) as clk:
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    refine_ctf_from_arrays(
                        obs_f32, ref_f32, ds_c["du0"], ds_c["dv0"], ds_c["ang0"], config=cfg, device=dev
                    )
                    times.append(time.perf_counter() - t0)
            clk_max, clk_min = clk.summary()
            med = sorted(times)[args.iters // 2]
            prev = existing.get("benchmarks", {}).get("ctf_refine", {}).get(key, {})
            cpu_info = prev.get("cpu_16core", {})
            g1_info = prev.get("blackhole_1chip_g1_baseline", {})
            cpu_s = float(cpu_info.get("elapsed_s", 0.0))
            g1_s = float(g1_info.get("elapsed_s", 0.0))
            proj_100k = (100000.0 / (1024.0 / med)) / 60.0
            bench_ctf[key] = {
                "n_particles": 1024,
                "box_size": 256,
                "blackhole_1chip": {
                    "elapsed_s": round(med, 4),
                    "particles_per_s": round(1024.0 / med, 1),
                    "projected_100k_min_1chip": round(proj_100k, 2),
                    "projected_100k_min_4chip_qb2": round(proj_100k / 4.0, 2),
                    "aiclk_mhz": clk_max,
                    "aiclk_min_mhz": clk_min,
                },
                "blackhole_1chip_g1_baseline": g1_info,
                "cpu_16core": cpu_info,
                "speedup_1chip_vs_cpu16": round(cpu_s / med, 2) if cpu_s > 0 else None,
                "speedup_vs_g1_baseline": round(g1_s / med, 2) if g1_s > 0 else None,
            }
            print(
                f"BENCH CTF {key}: median={med:.4f} s ({1024/med:.0f} ptcl/s, "
                f"{cpu_s/med:.2f}x vs CPU), aiclk={clk_min}-{clk_max} MHz, all={[round(x,4) for x in times]}",
                flush=True,
            )

        out = {
            "host": "quietbox2",
            "cpu_count": 16,
            "chip": args.chip,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parity": {
                "polish": parity_polish,
                "ctf_refine": parity_ctf,
            },
            "benchmarks": {
                "polish": bench_polish,
                "ctf_refine": bench_ctf,
            },
        }
        if args.write:
            args.results.write_text(json.dumps(out, indent=2) + "\n")
            print(f"Wrote {args.results}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
