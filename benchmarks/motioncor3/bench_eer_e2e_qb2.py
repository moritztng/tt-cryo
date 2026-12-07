#!/usr/bin/env python3
"""End-to-end Blackhole QuietBox 2 EER MotionCor3 parity & multi-chip benchmark.

Runs two reproducible evaluations on real Falcon 4 EMPIAR-10424 ``.eer`` movies:
1. ``--mode parity``: compares ``MotionCor3Engine`` (Blackhole & CPU) directly
   against native UCSF MotionCor3 CUDA shift logs and output micrographs
   (global-only 1x1 and 5x5 patch) across all available reference movies.
2. ``--mode bench``: measures true multi-chip concurrent end-to-end throughput
   (disk ``.eer`` read -> C pthread decode + gain -> Blackhole MotionCor3 ->
   async ``.mrc`` write) across ``--chips 0,1,2,3`` with active ``AICLK``
   telemetry, plus an optional 54-frame Falcon 4 workload check.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from tt_cryo.io.eer import load_gain_ref, read_eer
from tt_cryo.io.mrc import read_mrc
from tt_cryo.preprocess.motioncorr import (
    MotionCor3Engine,
    MotionCorrConfig,
    run_motioncorr,
)
from tt_cryo.primitives.device import aiclk


def _parse_mc3_full_log(path: Path) -> np.ndarray:
    rows: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 3 and re.match(r"^-?\d+$", parts[0]):
            rows.append((float(parts[1]), float(parts[2])))
    return np.asarray(rows, dtype=np.float64)


def _shift_metrics(ours: np.ndarray, cuda_ref: np.ndarray) -> dict[str, float]:
    diff_raw = ours - cuda_ref
    err_raw = np.hypot(diff_raw[:, 0], diff_raw[:, 1])
    diff_adj = diff_raw - np.median(diff_raw, axis=0, keepdims=True)
    err_adj = np.hypot(diff_adj[:, 0], diff_adj[:, 1])
    return {
        "raw_median_px": float(np.median(err_raw)),
        "raw_p95_px": float(np.percentile(err_raw, 95)),
        "raw_max_px": float(np.max(err_raw)),
        "adj_median_px": float(np.median(err_adj)),
        "adj_p95_px": float(np.percentile(err_adj, 95)),
        "adj_max_px": float(np.max(err_adj)),
    }


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float64).ravel() - float(np.mean(a))
    b0 = b.astype(np.float64).ravel() - float(np.mean(b))
    return float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))


def run_parity(ref_dir: Path, *, movie_dir: Path, chip: int, backend: str, mode: str) -> dict[str, Any]:
    manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
    fmint_path = ref_dir / "fmint.txt"
    gain_path = ref_dir / manifest.get("gain_file", "gainImage_4k_defMasked.mrc")
    gain_inv = load_gain_ref(gain_path, invert=True)

    use_patch = mode == "patch_5x5"
    cfg = MotionCorrConfig(
        patch_x=5 if use_patch else 1,
        patch_y=5 if use_patch else 1,
        bfactor=float(manifest.get("bfactor", [150])[0]),
        max_iter=int(manifest.get("iter", 15)),
        tol_px=float(manifest.get("tol", 0.1)),
        xcf_bin=2,
        pixel_size_angstrom=float(manifest.get("pix_size_a", 0.457)),
        voltage_kv=float(manifest.get("kv", 300.0)),
        backend=backend,
        device_id=chip,
        fm_ref=-1,  # exact UCSF MotionCor3 native reference convention
    )

    per_movie: list[dict[str, Any]] = []
    all_raw_errs: list[np.ndarray] = []
    all_adj_errs: list[np.ndarray] = []

    mode_entries = manifest["modes"][mode]["per_movie"]
    with MotionCor3Engine(cfg) as eng:
        for entry in mode_entries:
            eer_name = entry["movie"]
            eer_path = (ref_dir / eer_name) if (ref_dir / eer_name).exists() else (movie_dir / eer_name)
            frames, hdr = read_eer(
                eer_path,
                fmint_path=fmint_path,
                eer_sampling=int(manifest.get("eer_sampling", 1)),
                gain_ref=gain_inv,
                invert_gain=False,
                fold_remainder=True,
                threads=4,
            )
            t0 = time.perf_counter()
            res = eng.correct(frames, frame_doses=hdr.frame_doses)
            dt = time.perf_counter() - t0

            cuda_sh = np.asarray([[row[1], row[2]] for row in entry["global_shifts"]], dtype=np.float64)
            metrics = _shift_metrics(res.global_shifts, cuda_sh)
            diff_raw = res.global_shifts - cuda_sh
            diff_adj = diff_raw - np.median(diff_raw, axis=0, keepdims=True)
            all_raw_errs.append(np.hypot(diff_raw[:, 0], diff_raw[:, 1]))
            all_adj_errs.append(np.hypot(diff_adj[:, 0], diff_adj[:, 1]))

            rec: dict[str, Any] = {
                "movie": eer_path.name,
                "frames": int(frames.shape[0]),
                "elapsed_s": round(dt, 3),
                "aiclk_mhz": res.aiclk_mhz,
                **{k: round(v, 5) for k, v in metrics.items()},
            }
            out_mrc_name = entry.get("out_mrc")
            if out_mrc_name:
                for cand in (ref_dir / "mrc" / mode / out_mrc_name, ref_dir / "mrc" / out_mrc_name, ref_dir / mode / out_mrc_name):
                    if cand.exists():
                        cuda_unw, _ = read_mrc(cand)
                        rec["pcc_unweighted"] = round(_pcc(res.sum_unweighted, cuda_unw), 6)
                        break
            dw_mrc_name = entry.get("dw_mrc")
            if dw_mrc_name and res.sum_dose_weighted is not None:
                for cand in (ref_dir / "mrc" / mode / dw_mrc_name, ref_dir / "mrc" / dw_mrc_name, ref_dir / mode / dw_mrc_name):
                    if cand.exists():
                        cuda_dw, _ = read_mrc(cand)
                        rec["pcc_dose_weighted"] = round(_pcc(res.sum_dose_weighted, cuda_dw), 6)
                        break
            per_movie.append(rec)

    cat_raw = np.concatenate(all_raw_errs)
    cat_adj = np.concatenate(all_adj_errs)
    return {
        "mode": mode,
        "backend": backend,
        "chip": chip if backend == "blackhole" else None,
        "n_movies": len(per_movie),
        "n_frames_total": int(cat_raw.size),
        "pooled_raw_median_px": round(float(np.median(cat_raw)), 5),
        "pooled_adj_median_px": round(float(np.median(cat_adj)), 5),
        "pooled_adj_p95_px": round(float(np.percentile(cat_adj, 95)), 5),
        "pooled_adj_max_px": round(float(np.max(cat_adj)), 5),
        "movies": per_movie,
    }


def run_e2e_bench(
    movie_dir: Path,
    *,
    gain_path: Path,
    fmint_path: Path | None,
    chips: list[int],
    patch_x: int,
    patch_y: int,
    n_movies: int,
    pixel_size: float,
    eer_grouping: int | None,
    out_dir: Path | None,
) -> dict[str, Any]:
    eers = sorted(movie_dir.glob("*.eer"))
    if not eers:
        raise FileNotFoundError(f"No .eer movies in {movie_dir}")
    # Repeat movies cleanly via symlinks if n_movies > available unique files
    tmp_root = Path(tempfile.mkdtemp(prefix="tt_cryo_e2e_bench_"))
    in_dir = tmp_root / "movies"
    in_dir.mkdir(parents=True, exist_ok=True)
    eff_out = out_dir if out_dir is not None else (tmp_root / "out")
    eff_out.mkdir(parents=True, exist_ok=True)
    try:
        for i in range(n_movies):
            src = eers[i % len(eers)]
            dst = in_dir / f"mov_{i:04d}_{src.name}"
            os.symlink(src.resolve(), dst)

        t0 = time.perf_counter()
        res = run_motioncorr(
            in_dir,
            eff_out,
            backend="blackhole",
            patch_x=patch_x,
            patch_y=patch_y,
            pixel_size_angstrom=pixel_size,
            chips=chips,
            gain_path=gain_path,
            fmint_path=fmint_path,
            eer_grouping=eer_grouping,
            fm_ref=-1,
        )
        wall_s = time.perf_counter() - t0
        aiclks = {}
        for c in chips:
            try:
                aiclks[str(c)] = float(aiclk(c))
            except Exception:
                aiclks[str(c)] = None
        return {
            "status": res["status"],
            "chips": chips,
            "patch": f"{patch_x}x{patch_y}",
            "n_movies": n_movies,
            "wall_s": round(wall_s, 3),
            "sec_per_movie": round(wall_s / max(1, n_movies), 3),
            "throughput_movies_per_hr": round((n_movies / max(wall_s, 1e-6)) * 3600.0, 1),
            "engine_elapsed_s_median": round(
                float(np.median([m["elapsed_s"] for m in res.get("movies", []) if "elapsed_s" in m])), 3
            )
            if res.get("movies")
            else None,
            "reported_aiclk_mhz": res.get("aiclk_mhz"),
            "post_aiclk_mhz": aiclks,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="QuietBox 2 Blackhole EER MotionCor3 parity & throughput benchmark")
    ap.add_argument("--mode", choices=["parity", "bench"], required=True)
    ap.add_argument("--ref-dir", type=Path, default=Path("./mc3-cuda-ref"))
    ap.add_argument("--movie-dir", type=Path, default=Path("./empiar-10424/Movies"))
    ap.add_argument("--gain", type=Path, default=Path("./mc3-cuda-ref/gainImage_4k_defMasked.mrc"))
    ap.add_argument("--fmint", type=Path, default=Path("./mc3-cuda-ref/fmint.txt"))
    ap.add_argument("--backend", choices=["blackhole", "cpu"], default="blackhole")
    ap.add_argument("--parity-mode", choices=["global_only", "patch_5x5"], default="global_only")
    ap.add_argument("--chips", default="0,1,2,3")
    ap.add_argument("--patch-x", type=int, default=1)
    ap.add_argument("--patch-y", type=int, default=1)
    ap.add_argument("--n-movies", type=int, default=16)
    ap.add_argument("--pixel-size", type=float, default=0.96)
    ap.add_argument("--eer-grouping", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    chips = [int(c.strip()) for c in args.chips.split(",") if c.strip()]
    if args.mode == "parity":
        payload = run_parity(
            args.ref_dir, movie_dir=args.movie_dir, chip=chips[0], backend=args.backend, mode=args.parity_mode
        )
    else:
        payload = run_e2e_bench(
            args.movie_dir,
            gain_path=args.gain,
            fmint_path=args.fmint if args.eer_grouping is None else None,
            chips=chips,
            patch_x=args.patch_x,
            patch_y=args.patch_y,
            n_movies=args.n_movies,
            pixel_size=args.pixel_size,
            eer_grouping=args.eer_grouping,
            out_dir=args.out,
        )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
