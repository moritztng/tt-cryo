"""Measured 4-chip concurrent end-to-end EER MotionCor3 benchmark on QuietBox 2.

Runs 4 persistent worker processes (1 Blackhole chip each, chips 0..3) in
parallel, reading real Falcon 4 ``.eer`` movies from disk, decoding EER +
applying inverted gain reference in an overlapped CPU thread, running Blackhole
MotionCor3 (1x1 global and 5x5 local patch alignment with dose weighting), and
writing aligned + dose-weighted ``.mrc`` outputs and ``_shifts.json`` to disk.

Reuses ``tt_microscopy.primitives.device`` (``open_device``, ``aiclk``),
``tt_microscopy.preprocess.motioncorr`` (``MotionCor3Engine``, ``correct_movie``,
``_load_movie_for_motioncorr``), and ``tt_microscopy.io.eer`` / ``mrc``.

Usage (on QuietBox 2, ideally wrapped in benchlock.sh):
    PYTHONPATH=. python benchmarks/motioncor3/bench_eer_e2e_qb2.py \
        --data-dir ~/.cache/tt-microscopy/empiar-10424 \
        --out benchmarks/motioncor3/results_eer_e2e_qb2.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from tt_microscopy.io.eer import load_gain_ref, read_eer, read_eer_header
from tt_microscopy.preprocess.motioncorr import (
    MotionCor3Engine,
    MotionCorrConfig,
    _load_movie_for_motioncorr,
    correct_movie,
)
from tt_microscopy.primitives.device import aiclk, open_device


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float64).ravel() - float(np.mean(a))
    b0 = b.astype(np.float64).ravel() - float(np.mean(b))
    return float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))


def _sample_aiclk_during(chip: int, stop_ev: threading.Event, samples: list[float]) -> None:
    while not stop_ev.is_set():
        try:
            samples.append(float(aiclk(chip)))
        except Exception:
            pass
        stop_ev.wait(0.05)


def _run_worker(args: argparse.Namespace) -> int:
    import ttnn

    chip = int(args.chip)
    movies = [Path(p) for p in json.loads(Path(args.movies_json).read_text(encoding="utf-8"))]
    gain_path = Path(args.gain) if args.gain else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir)
    patches = [int(x) for x in str(args.patches).split(",") if x.strip()]

    dev = open_device(chip)
    try:
        gain_cache: dict[tuple[str, tuple[int, int] | None, bool], np.ndarray] = {}
        mode_payloads: dict[str, dict[str, Any]] = {}
        for patch in patches:
            cfg = MotionCorrConfig(
                patch_x=patch,
                patch_y=patch,
                bfactor=args.bfactor,
                xcf_bin=2,
                bin_factor=1,
                dose_per_frame=args.dose_per_frame,
                pixel_size_angstrom=args.pixel_size,
                voltage_kv=300.0,
                backend="blackhole",
                device_id=chip,
                eer_grouping=args.eer_grouping,
                eer_threads=args.eer_threads,
                align_precision=args.align_precision,
            )
            mode_out = out_dir / f"p{patch}"
            mode_out.mkdir(parents=True, exist_ok=True)

            with MotionCor3Engine(cfg, device=dev) as eng:
                # Warmup on first movie (discarded from timed metrics)
                warm_out = mode_out / "_warmup"
                warm_out.mkdir(parents=True, exist_ok=True)
                _ = correct_movie(
                    movies[0],
                    warm_out,
                    config=cfg,
                    gain_path=gain_path,
                    engine=eng,
                    gain_cache=gain_cache,
                )
                shutil.rmtree(warm_out, ignore_errors=True)

                # Signal ready and wait for synchronized 4-chip start barrier
                (sync_dir / f"ready_p{patch}_{chip}").write_text("ok\n", encoding="utf-8")
                go_file = sync_dir / f"go_p{patch}"
                while not go_file.is_file():
                    time.sleep(0.005)

                clks: list[float] = []
                stop_ev = threading.Event()
                sampler = threading.Thread(
                    target=_sample_aiclk_during, args=(chip, stop_ev, clks), daemon=True
                )
                sampler.start()

                t_wall0 = time.perf_counter()
                records: list[dict[str, Any]] = []
                with ThreadPoolExecutor(max_workers=1) as io_pool:
                    fut = io_pool.submit(
                        _load_movie_for_motioncorr,
                        movies[0],
                        gain_path=gain_path,
                        gain_cache=gain_cache,
                        eer_grouping=cfg.eer_grouping,
                        eer_threads=cfg.eer_threads,
                    )
                    for idx, mp in enumerate(movies):
                        preloaded = fut.result()
                        if idx + 1 < len(movies):
                            fut = io_pool.submit(
                                _load_movie_for_motioncorr,
                                movies[idx + 1],
                                gain_path=gain_path,
                                gain_cache=gain_cache,
                                eer_grouping=cfg.eer_grouping,
                                eer_threads=cfg.eer_threads,
                            )
                        rec = correct_movie(
                            mp,
                            mode_out,
                            config=cfg,
                            gain_path=gain_path,
                            engine=eng,
                            gain_cache=gain_cache,
                            preloaded=preloaded,
                        )
                        records.append(rec)
                t_wall1 = time.perf_counter()

                stop_ev.set()
                sampler.join(timeout=1.0)

            mode_payloads[f"{patch}x{patch}"] = {
                "chip": chip,
                "patch": f"{patch}x{patch}",
                "movies_processed": len(records),
                "wall_start_s": t_wall0,
                "wall_end_s": t_wall1,
                "wall_s": t_wall1 - t_wall0,
                "aiclk_mhz_median": round(statistics.median(clks), 1) if clks else float(aiclk(chip)),
                "aiclk_mhz_min": round(min(clks), 1) if clks else float(aiclk(chip)),
                "aiclk_mhz_max": round(max(clks), 1) if clks else float(aiclk(chip)),
                "stage_timings": [r["stage_timings_s"] for r in records],
                "total_motions_px": [round(float(r["total_motion_px"]), 3) for r in records],
                "frames_per_movie": [int(r["frames"]) for r in records],
            }
        Path(args.worker_result).write_text(json.dumps(mode_payloads, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        ttnn.close_device(dev)


def _run_parity(args: argparse.Namespace) -> int:
    import ttnn

    chip = int(args.chip)
    mp = Path(args.movie)
    gain_path = Path(args.gain) if args.gain else None
    gm = (
        load_gain_ref(gain_path, target_shape=(4096, 4096), invert=True)
        if gain_path is not None
        else None
    )
    frames, hdr = read_eer(
        mp,
        eer_grouping=args.eer_grouping,
        gain_ref=gm,
        invert_gain=False,
        threads=args.eer_threads,
    )

    dev = open_device(chip)
    try:
        out: dict[str, Any] = {}
        for patch in (1, 5):
            cfg_bh = MotionCorrConfig(
                patch_x=patch,
                patch_y=patch,
                bfactor=args.bfactor,
                xcf_bin=2,
                bin_factor=1,
                dose_per_frame=args.dose_per_frame,
                pixel_size_angstrom=args.pixel_size,
                voltage_kv=300.0,
                backend="blackhole",
                device_id=chip,
                align_precision=args.align_precision,
            )
            cfg_cpu = MotionCorrConfig(
                patch_x=patch,
                patch_y=patch,
                bfactor=args.bfactor,
                xcf_bin=2,
                bin_factor=1,
                dose_per_frame=args.dose_per_frame,
                pixel_size_angstrom=args.pixel_size,
                voltage_kv=300.0,
                backend="cpu",
            )
            with MotionCor3Engine(cfg_bh, device=dev) as eng:
                _ = eng.correct(frames)
                res_bh = eng.correct(frames)
            with MotionCor3Engine(cfg_cpu) as ceng:
                res_cpu = ceng.correct(frames)

            shift_rms = float(np.sqrt(np.mean((res_bh.global_shifts - res_cpu.global_shifts) ** 2)))
            pcc_unw = _pcc(res_bh.sum_unweighted, res_cpu.sum_unweighted)
            pcc_dw = (
                _pcc(res_bh.sum_dose_weighted, res_cpu.sum_dose_weighted)
                if (res_bh.sum_dose_weighted is not None and res_cpu.sum_dose_weighted is not None)
                else None
            )
            out[f"{patch}x{patch}"] = {
                "movie": mp.name,
                "frames": int(frames.shape[0]),
                "raw_eer_frames": int(hdr.n_raw_frames),
                "shift_rms_vs_cpu_px": round(shift_rms, 6),
                "pcc_unweighted": round(pcc_unw, 6),
                "pcc_dose_weighted": round(pcc_dw, 6) if pcc_dw is not None else None,
                "total_motion_px": round(float(res_bh.total_motion_px), 3),
                "cpu_elapsed_s": round(float(res_cpu.elapsed_s), 3),
                "bh_elapsed_s": round(float(res_bh.elapsed_s), 3),
            }
        Path(args.worker_result).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        ttnn.close_device(dev)


def _summarize_mode(
    patch: int,
    chips: list[int],
    worker_results: list[dict[str, Any]],
    orchestrator_span_s: float,
) -> dict[str, Any]:
    wall_s = max(r["wall_s"] for r in worker_results)
    total_movies = sum(r["movies_processed"] for r in worker_results)
    mov_per_hr_4chip = total_movies * 3600.0 / wall_s

    all_stages = [st for r in worker_results for st in r["stage_timings"]]
    disk_s = [s["disk_read_s"] for s in all_stages]
    dec_s = [s["decode_gain_s"] for s in all_stages]
    comp_s = [s["compute_s"] for s in all_stages]
    wr_s = [s["mrc_write_s"] for s in all_stages]

    sum_serial_med = (
        statistics.median(disk_s)
        + statistics.median(dec_s)
        + statistics.median(comp_s)
        + statistics.median(wr_s)
    )
    eff_per_movie_per_chip = (wall_s * len(chips)) / total_movies
    overlap_hidden_s = max(0.0, sum_serial_med - eff_per_movie_per_chip)

    clks_min = [r["aiclk_mhz_min"] for r in worker_results]
    clks_med = [r["aiclk_mhz_median"] for r in worker_results]

    return {
        "patch": f"{patch}x{patch}",
        "chips": chips,
        "total_movies": total_movies,
        "measured_4chip_wall_s": round(wall_s, 3),
        "orchestrator_span_s": round(orchestrator_span_s, 3),
        "measured_4chip_movies_per_hour": round(mov_per_hr_4chip, 1),
        "effective_s_per_movie_per_chip": round(eff_per_movie_per_chip, 3),
        "stage_breakdown_median_s": {
            "disk_read_s": round(statistics.median(disk_s), 4),
            "decode_gain_s": round(statistics.median(dec_s), 4),
            "blackhole_compute_s": round(statistics.median(comp_s), 4),
            "mrc_write_s": round(statistics.median(wr_s), 4),
            "serial_sum_s": round(sum_serial_med, 4),
            "overlap_hidden_s": round(overlap_hidden_s, 4),
        },
        "stage_breakdown_mean_s": {
            "disk_read_s": round(statistics.mean(disk_s), 4),
            "decode_gain_s": round(statistics.mean(dec_s), 4),
            "blackhole_compute_s": round(statistics.mean(comp_s), 4),
            "mrc_write_s": round(statistics.mean(wr_s), 4),
        },
        "aiclk_mhz_min_across_chips": round(min(clks_min), 1),
        "aiclk_mhz_median_across_chips": round(statistics.median(clks_med), 1),
        "per_chip": [
            {
                "chip": r["chip"],
                "movies": r["movies_processed"],
                "wall_s": round(r["wall_s"], 3),
                "movies_per_hour": round(r["movies_processed"] * 3600.0 / r["wall_s"], 1),
                "aiclk_mhz_min": r["aiclk_mhz_min"],
                "aiclk_mhz_median": r["aiclk_mhz_median"],
            }
            for r in worker_results
        ],
    }


def _run_4chip_modes(
    *,
    patches: list[int],
    chips: list[int],
    movies: list[Path],
    gain_path: Path | None,
    eer_grouping: int,
    eer_threads: int,
    bfactor: float,
    dose_per_frame: float,
    pixel_size: float,
    align_precision: str,
    lease_holder: str,
) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="eer_e2e_4chip_") as tmp:
        tmp_path = Path(tmp)
        sync_dir = tmp_path / "sync"
        sync_dir.mkdir()

        # Partition movies round-robin across the 4 chips
        per_chip_movies: dict[int, list[str]] = {c: [] for c in chips}
        for i, mp in enumerate(movies):
            per_chip_movies[chips[i % len(chips)]].append(str(mp))

        procs: list[tuple[int, subprocess.Popen[str], Path]] = []
        try:
            for c in chips:
                m_json = tmp_path / f"movies_{c}.json"
                m_json.write_text(json.dumps(per_chip_movies[c]), encoding="utf-8")
                res_json = tmp_path / f"result_{c}.json"
                out_dir = tmp_path / f"out_{c}"

                # Reserve CPU cores evenly across workers (compute BLAS + overlapped EER threads)
                per_worker_threads = max(1, (os.cpu_count() or 8) // max(1, len(chips) * 2))
                env = os.environ.copy()
                env["TT_VISIBLE_DEVICES"] = str(c)
                env["TT_BIO_LEASE_CARDS"] = str(c)
                env["TT_BIO_LEASE_HOLDER"] = lease_holder
                env["OMP_NUM_THREADS"] = str(per_worker_threads)
                env["OPENBLAS_NUM_THREADS"] = str(per_worker_threads)
                env["MKL_NUM_THREADS"] = str(per_worker_threads)
                env["NUMEXPR_NUM_THREADS"] = str(per_worker_threads)

                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--chip",
                    str(c),
                    "--patches",
                    ",".join(str(p) for p in patches),
                    "--movies-json",
                    str(m_json),
                    "--out-dir",
                    str(out_dir),
                    "--sync-dir",
                    str(sync_dir),
                    "--worker-result",
                    str(res_json),
                    "--eer-grouping",
                    str(eer_grouping),
                    "--eer-threads",
                    str(eer_threads),
                    "--bfactor",
                    str(bfactor),
                    "--dose-per-frame",
                    str(dose_per_frame),
                    "--pixel-size",
                    str(pixel_size),
                    "--align-precision",
                    align_precision,
                ]
                if gain_path is not None:
                    cmd.extend(["--gain", str(gain_path)])
                proc = subprocess.Popen(cmd, env=env)
                procs.append((c, proc, res_json))

            spans: dict[int, float] = {}
            for idx_p, patch in enumerate(patches):
                deadline = time.perf_counter() + 180.0
                while True:
                    ready = sum(1 for c in chips if (sync_dir / f"ready_p{patch}_{c}").is_file())
                    if ready == len(chips):
                        break
                    for c, proc, _ in procs:
                        if proc.poll() is not None and proc.returncode != 0:
                            raise RuntimeError(f"Worker chip {c} exited early with rc={proc.returncode}")
                    if time.perf_counter() > deadline:
                        raise TimeoutError(f"Timed out waiting for workers to warm up patch {patch}x{patch}")
                    time.sleep(0.05)

                t_go = time.perf_counter()
                (sync_dir / f"go_p{patch}").write_text("go\n", encoding="utf-8")

                if idx_p + 1 < len(patches):
                    next_patch = patches[idx_p + 1]
                    deadline_done = time.perf_counter() + 300.0
                    while True:
                        next_ready = sum(
                            1 for c in chips if (sync_dir / f"ready_p{next_patch}_{c}").is_file()
                        )
                        if next_ready == len(chips):
                            break
                        for c, proc, _ in procs:
                            if proc.poll() is not None and proc.returncode != 0:
                                raise RuntimeError(
                                    f"Worker chip {c} exited early with rc={proc.returncode}"
                                )
                        if time.perf_counter() > deadline_done:
                            raise TimeoutError(f"Timed out waiting for patch {patch}x{patch}")
                        time.sleep(0.05)
                    spans[patch] = time.perf_counter() - t_go
                else:
                    for c, proc, _ in procs:
                        rc = proc.wait(timeout=300)
                        if rc != 0:
                            raise RuntimeError(f"Worker chip {c} failed with rc={rc}")
                    spans[patch] = time.perf_counter() - t_go

            all_worker_payloads = [
                json.loads(res_json.read_text(encoding="utf-8")) for _, _, res_json in procs
            ]
        finally:
            for _, proc, _ in procs:
                if proc.poll() is None:
                    proc.terminate()
            for _, proc, _ in procs:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    return [
        _summarize_mode(
            patch,
            chips,
            [wp[f"{patch}x{patch}"] for wp in all_worker_payloads],
            spans[patch],
        )
        for patch in patches
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "tt-microscopy" / "empiar-10424",
    )
    ap.add_argument("--chips", type=str, default="0,1,2,3")
    ap.add_argument("--eer-grouping", type=int, default=11)
    ap.add_argument("--eer-threads", type=int, default=2)
    ap.add_argument("--bfactor", type=float, default=150.0)
    ap.add_argument("--dose-per-frame", type=float, default=40.0 / 39.0)
    ap.add_argument("--pixel-size", type=float, default=0.457)
    ap.add_argument("--align-precision", choices=["fp32", "fast"], default="fp32")
    ap.add_argument("--lease-holder", type=str, default="worker:tmx3-eer-e2e-bench")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/motioncor3/results_eer_e2e_qb2.json"))
    # Internal worker / parity subprocess flags
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--patches", type=str, default="1,5")
    ap.add_argument("--movies-json", type=str, default="")
    ap.add_argument("--movie", type=str, default="")
    ap.add_argument("--gain", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--sync-dir", type=str, default="")
    ap.add_argument("--worker-result", type=str, default="")
    args = ap.parse_args()

    if args.worker:
        return _run_worker(args)
    if args.parity_only:
        return _run_parity(args)

    chips = [int(x) for x in args.chips.split(",") if x.strip()]
    movies = sorted((args.data_dir / "Movies").glob("*.eer"))
    if len(movies) < len(chips):
        raise SystemExit(f"Need at least {len(chips)} .eer movies in {args.data_dir / 'Movies'}, found {len(movies)}")
    gain_candidates = list(args.data_dir.glob("*gain*.mrc")) + list(args.data_dir.glob("*.gain"))
    gain_path = gain_candidates[0] if gain_candidates else None
    hdr0 = read_eer_header(movies[0])

    print(
        f"EER E2E Benchmark: {len(movies)} real EMPIAR-10424 movies "
        f"({hdr0.width}x{hdr0.height}, {hdr0.n_raw_frames} raw EER frames, comp={hdr0.compression}, "
        f"grouping={args.eer_grouping} -> {hdr0.n_raw_frames // args.eer_grouping} fractions), "
        f"chips={chips}, align_precision={args.align_precision}",
        flush=True,
    )

    # 1. Run parity check on chip chips[0] in a clean isolated subprocess
    with tempfile.TemporaryDirectory(prefix="eer_parity_") as ptmp:
        parity_json = Path(ptmp) / "parity.json"
        env = os.environ.copy()
        env["TT_VISIBLE_DEVICES"] = str(chips[0])
        env["TT_BIO_LEASE_CARDS"] = str(chips[0])
        env["TT_BIO_LEASE_HOLDER"] = args.lease_holder
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--parity-only",
            "--chip",
            str(chips[0]),
            "--movie",
            str(movies[0]),
            "--worker-result",
            str(parity_json),
            "--eer-grouping",
            str(args.eer_grouping),
            "--eer-threads",
            "4",
            "--bfactor",
            str(args.bfactor),
            "--dose-per-frame",
            str(args.dose_per_frame),
            "--pixel-size",
            str(args.pixel_size),
            "--align-precision",
            args.align_precision,
        ]
        if gain_path is not None:
            cmd.extend(["--gain", str(gain_path)])
        subprocess.run(cmd, env=env, check=True)
        parity = json.loads(parity_json.read_text(encoding="utf-8"))
    print("Parity vs CPU:", json.dumps(parity, indent=2), flush=True)

    # 2. Run measured 4-chip concurrent E2E for 1x1 and 5x5 in one persistent 4-worker session
    patches = [int(x) for x in args.patches.split(",") if x.strip()]
    modes = _run_4chip_modes(
        patches=patches,
        chips=chips,
        movies=movies,
        gain_path=gain_path,
        eer_grouping=args.eer_grouping,
        eer_threads=args.eer_threads,
        bfactor=args.bfactor,
        dose_per_frame=args.dose_per_frame,
        pixel_size=args.pixel_size,
        align_precision=args.align_precision,
        lease_holder=args.lease_holder,
    )
    for res in modes:
        res["parity_vs_cpu"] = parity[res["patch"]]
        sb = res["stage_breakdown_median_s"]
        print(
            f"4-CHIP EER E2E {res['patch']}: {res['measured_4chip_movies_per_hour']:.1f} mov/hr "
            f"({res['total_movies']} movies in {res['measured_4chip_wall_s']:.2f} s; "
            f"disk={sb['disk_read_s']*1000:.0f}ms dec+gain={sb['decode_gain_s']*1000:.0f}ms "
            f"bh={sb['blackhole_compute_s']*1000:.0f}ms wr={sb['mrc_write_s']*1000:.0f}ms "
            f"hidden={sb['overlap_hidden_s']*1000:.0f}ms; "
            f"AICLK min={res['aiclk_mhz_min_across_chips']:.0f} med={res['aiclk_mhz_median_across_chips']:.0f} MHz)",
            flush=True,
        )

    payload = {
        "host": "Tenstorrent Blackhole QuietBox 2 (4x p300c)",
        "dataset": {
            "name": "EMPIAR-10424",
            "detector": "Thermo Fisher Falcon 4 (EER)",
            "sample": "Mouse Apoferritin (300 kV Titan Krios, 40 e-/A^2, 0.457 A/px)",
            "movies_count": len(movies),
            "movie_size_mb_median": round(statistics.median(m.stat().st_size for m in movies) / 1e6, 1),
            "raw_eer_frames": hdr0.n_raw_frames,
            "eer_compression": hdr0.compression,
            "eer_grouping": args.eer_grouping,
            "grouped_fractions": hdr0.n_raw_frames // args.eer_grouping,
            "frame_shape": [hdr0.height, hdr0.width],
            "gain_reference": gain_path.name if gain_path else None,
        },
        "align_precision": args.align_precision,
        "eer_threads_per_worker": args.eer_threads,
        "modes": modes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
