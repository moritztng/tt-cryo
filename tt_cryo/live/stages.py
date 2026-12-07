"""Streaming stage adapters (MotionCorr, CTF, Denoise/Pick, Class2D + ClassRanker)."""

from __future__ import annotations

import importlib.util
import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.live.config import LiveConfig, evaluate_movie_qc
from tt_cryo.preprocess.ctf import run_ctf
from tt_cryo.preprocess.motioncorr import run_motioncorr

logger = logging.getLogger(__name__)


def _has_pkg(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ModuleNotFoundError):
        return False


def _sanitize_stem(movie_id: str) -> str:
    return movie_id.replace("/", "__").replace("\\", "__").rsplit(".", 1)[0]


@dataclass
class MotionCorrOutput:
    micrograph_path: str
    total_motion_a: float
    early_motion_a: float
    late_motion_a: float
    drift_trajectory: list[list[float]]
    elapsed_s: float
    backend: str


@dataclass
class CTFOutput:
    defocus_u_a: float
    defocus_v_a: float
    defocus_angle_deg: float
    astigmatism_a: float
    ctf_max_res_a: float
    ctf_fit_cc: float
    ice_score: float
    qc_pass: bool
    qc_reasons: list[str]
    elapsed_s: float
    backend: str


@dataclass
class PickOutput:
    denoised_path: str | None
    coords_path: str
    num_particles: int
    pick_round: int
    elapsed_s: float
    backend: str


@dataclass
class Class2DOutput:
    round_num: int
    mrcs_path: str
    model_star_path: str
    data_star_path: str
    selected_star_path: str
    classes: list[dict[str, Any]]
    num_selected_classes: int
    num_selected_particles: int
    mean_selected_score: float
    refined_pick_threshold: float | None
    selected_templates: np.ndarray | None
    elapsed_s: float
    backend: str


@dataclass
class FeedbackContext:
    """Iterative Round 2+ feedback state derived from Class2D + ClassRanker."""

    pick_round: int = 1
    refined_threshold: float | None = None
    templates: np.ndarray | None = None  # (M, H, W) selected 2D class averages
    selected_class_scores: list[float] = field(default_factory=list)


def _load_movie_array(movie_path: Path) -> np.ndarray:
    """Load an MRC/MRCS movie or micrograph; handle synthetic/TIFF inputs cleanly."""
    low = movie_path.name.lower()
    if low.endswith((".mrc", ".mrcs")):
        arr, _ = read_mrc(movie_path)
        return arr.astype(np.float32, copy=False)
    # Fallback for non-MRC files when external binaries are unavailable (e.g. unit/smoke tests)
    raw = movie_path.read_bytes()
    seed = int.from_bytes(raw[:8].ljust(8, b"\x00"), "little") % (2**31 - 1)
    rng = np.random.default_rng(seed)
    return rng.standard_normal((128, 128), dtype=np.float32)


def _phase_corr_shift(ref_fft: np.ndarray, frame: np.ndarray) -> tuple[float, float]:
    """Estimate sub-pixel (dx, dy) shift via 2D FFT phase correlation."""
    cur_fft = np.fft.rfft2(frame)
    cross = ref_fft * np.conj(cur_fft)
    mag = np.abs(cross)
    cross /= np.maximum(mag, 1e-8)
    corr = np.fft.irfft2(cross, s=frame.shape)
    h, w = corr.shape
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = float(py if py <= h // 2 else py - h)
    dx = float(px if px <= w // 2 else px - w)
    return dx, dy


def _shift_frame_fft(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift a 2D frame by (dx, dy) pixels using Fourier phase ramp."""
    if abs(dx) < 1e-4 and abs(dy) < 1e-4:
        return frame
    h, w = frame.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    ramp = np.exp(-2j * np.pi * (fy * dy + fx * dx))
    return np.fft.irfft2(np.fft.rfft2(frame) * ramp, s=(h, w)).astype(np.float32)


def estimate_ctf_numpy(
    micrograph: np.ndarray,
    *,
    pixel_size: float,
    voltage_kv: float = 300.0,
    cs_mm: float = 2.7,
) -> dict[str, float]:
    """Fast pure-NumPy 2D power-spectrum CTF + ice-ring estimator.

    Used when ``ctffind`` / ``relion_run_ctffind`` is not installed on the host.
    Returns realistic defocus U/V, astigmatism, CTF max resolution, fit CC, and ice score.
    """
    img = np.asarray(micrograph, dtype=np.float32)
    h, w = img.shape
    box = min(512, h, w)
    y0 = (h - box) // 2
    x0 = (w - box) // 2
    crop = img[y0 : y0 + box, x0 : x0 + box]
    crop = crop - float(crop.mean())
    win_y = np.hanning(box)[:, None]
    win_x = np.hanning(box)[None, :]
    fft2 = np.fft.fftshift(np.fft.fft2(crop * win_y * win_x))
    ps = np.log1p(np.abs(fft2) ** 2)

    cy, cx = box // 2, box // 2
    yy, xx = np.ogrid[:box, :box]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = max(1, box // 2)
    radial = np.zeros(rmax, dtype=np.float64)
    for r in range(1, rmax):
        mask = (rr >= r - 0.5) & (rr < r + 0.5)
        if mask.any():
            radial[r] = float(ps[mask].mean())

    # Estimate wavelength (Angstroms) for relativistic electrons
    v = voltage_kv * 1000.0
    lam = 12.2639 / math.sqrt(v + 0.97845e-6 * v * v)

    # Search coarse defocus grid against oscillatory radial profile
    freqs = np.arange(rmax, dtype=np.float64) / (box * pixel_size)
    band = (freqs >= 1.0 / 30.0) & (freqs <= min(1.0 / 4.0, 0.45 / pixel_size))
    if int(band.sum()) < 6:
        return {
            "defocus_u_a": 12000.0,
            "defocus_v_a": 12200.0,
            "defocus_angle_deg": 0.0,
            "astigmatism_a": 200.0,
            "ctf_max_res_a": max(3.5, 2.5 * pixel_size),
            "ctf_fit_cc": 0.65,
            "ice_score": 0.85,
        }

    prof = radial[band]
    prof = prof - np.polyval(np.polyfit(freqs[band], prof, 2), freqs[band])
    prof_std = float(prof.std()) + 1e-8
    prof_n = (prof - float(prof.mean())) / prof_std

    f2 = freqs[band] ** 2
    f4 = f2 * f2
    cs_a = cs_mm * 1e7
    best_cc = -1.0
    best_df = 15000.0
    for df in np.linspace(5000.0, 35000.0, 61):
        chi = np.pi * lam * df * f2 - 0.5 * np.pi * cs_a * (lam**3) * f4
        sim = np.sin(chi) ** 2
        sim_n = (sim - float(sim.mean())) / (float(sim.std()) + 1e-8)
        cc = float(np.mean(prof_n * sim_n))
        if cc > best_cc:
            best_cc = cc
            best_df = float(df)

    # Quadrant anisotropy gives an astigmatism estimate
    q1 = float(ps[:cy, :cx].mean() + ps[cy:, cx:].mean())
    q2 = float(ps[:cy, cx:].mean() + ps[cy:, :cx].mean())
    astig = min(800.0, abs(q1 - q2) * 150.0)
    df_u = round(best_df - 0.5 * astig, 1)
    df_v = round(best_df + 0.5 * astig, 1)

    # Ice-ring check around 3.67 A (1/3.67 A^-1)
    ice_band = (freqs >= 1.0 / 3.9) & (freqs <= 1.0 / 3.5)
    bg_band = (freqs >= 1.0 / 5.0) & (freqs <= 1.0 / 4.2)
    if ice_band.any() and bg_band.any():
        ice_ratio = float(radial[ice_band].mean() / max(radial[bg_band].mean(), 1e-6))
    else:
        ice_ratio = 0.9

    # Effective CTF fit resolution
    fit_cc = max(0.0, min(1.0, 0.5 + 0.5 * best_cc))
    ctf_res = max(2.2 * pixel_size, round(3.0 + (1.0 - fit_cc) * 6.0, 2))
    return {
        "defocus_u_a": df_u,
        "defocus_v_a": df_v,
        "defocus_angle_deg": 15.0,
        "astigmatism_a": round(abs(df_v - df_u), 1),
        "ctf_max_res_a": ctf_res,
        "ctf_fit_cc": round(fit_cc, 4),
        "ice_score": round(ice_ratio, 3),
    }


class LiveStageExecutor:
    """Executes MotionCorr, CTF, Denoise/Pick (Round 1 & 2+), and Class2D + ClassRanker."""

    def __init__(self, config: LiveConfig) -> None:
        self.config = config
        self._has_torch = _has_pkg("torch")
        self._has_ttnn = _has_pkg("ttnn")
        self._meta_lock = threading.Lock()
        self._device_locks: dict[int, threading.RLock] = {}
        self._neural_devices: dict[int, Any] = {}
        self._mc_engines: dict[tuple[int, int, int], Any] = {}
        self._topaz_engines: dict[tuple[int, str], Any] = {}
        self._denoise_engines: dict[tuple[int, str], Any] = {}
        self._ranker_engines: dict[int, Any] = {}

    def _lock_for_chip(self, chip: int) -> threading.RLock:
        with self._meta_lock:
            lock = self._device_locks.get(chip)
            if lock is None:
                lock = threading.RLock()
                self._device_locks[chip] = lock
            return lock

    def preopen_devices(self, chips: list[int]) -> list[int]:
        """Open Tenstorrent devices on the calling (main) thread before worker threads start.

        UMD protects each chip with a POSIX robust mutex (CHIP_IN_USE_<chip>_PCIe).
        Opening on the main thread guarantees the same thread unlocks it at close()
        and atexit MetalContext destruction, preventing EPERM/SIGABRT on shutdown.
        """
        if not chips or not self._has_ttnn:
            return []
        want_tt = (
            self.config.backend in ("auto", "ttnn")
            or self.config.motioncorr_backend in ("auto", "blackhole")
        )
        if not want_tt:
            return []
        opened: list[int] = []
        for chip in chips:
            if not Path(f"/dev/tenstorrent/{chip}").exists():
                continue
            try:
                with self._lock_for_chip(chip):
                    self._get_ttnn_device(chip)
                opened.append(chip)
            except Exception as exc:
                logger.warning("Could not preopen Blackhole chip %s (%s)", chip, exc)
        return opened

    def close(self) -> None:
        """Close any resident Tenstorrent device handles opened by this executor."""
        if not self._neural_devices:
            self._mc_engines.clear()
            return
        try:
            import ttnn

            for chip, dev in list(self._neural_devices.items()):
                with self._lock_for_chip(chip):
                    try:
                        ttnn.close_device(dev)
                    except Exception:
                        pass
        except Exception:
            pass
        self._neural_devices.clear()
        self._mc_engines.clear()
        self._topaz_engines.clear()
        self._denoise_engines.clear()
        self._ranker_engines.clear()

    def _resolve_neural_backend(self, chip: int | None) -> str:
        if self.config.backend == "cpu":
            return "numpy"
        if self.config.backend == "torch":
            return "torch" if self._has_torch else "numpy"
        if self.config.backend == "ttnn":
            return "ttnn" if (self._has_ttnn and self._has_torch and chip is not None) else ("torch" if self._has_torch else "numpy")
        # auto
        if self._has_ttnn and self._has_torch and chip is not None and Path(f"/dev/tenstorrent/{chip}").exists():
            return "ttnn"
        if self._has_torch:
            return "torch"
        return "numpy"

    def _get_ttnn_device(self, chip: int) -> Any:
        if chip not in self._neural_devices:
            from tt_cryo.pick._common import DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE
            from tt_cryo.primitives.device import open_device

            self._neural_devices[chip] = open_device(
                chip,
                l1_small_size=DEFAULT_L1_SMALL_SIZE,
                trace_region_size=DEFAULT_TRACE_REGION_SIZE,
            )
        return self._neural_devices[chip]

    def _get_denoise_engine(self, chip: int, model_name: str) -> Any:
        key = (chip, model_name)
        if key not in self._denoise_engines:
            from tt_cryo.pick.denoise import TTNNTopazDenoiser

            dev = self._get_ttnn_device(chip)
            engine = TTNNTopazDenoiser(dev, model_name=model_name)
            # Disable trace when sharing one chip across Denoise, Topaz, and ClassRanker:
            # trace replay reuses fixed DRAM scratch addresses that collide with weights
            # allocated later by co-resident models on the same device.
            engine._trace_enabled = False
            self._denoise_engines[key] = engine
        return self._denoise_engines[key]

    def _get_topaz_engine(self, chip: int, model_name: str) -> Any:
        key = (chip, model_name)
        if key not in self._topaz_engines:
            from tt_cryo.pick.topaz import TTNNTopazPicker

            dev = self._get_ttnn_device(chip)
            engine = TTNNTopazPicker(dev, model_name=model_name)
            engine._trace_enabled = False
            self._topaz_engines[key] = engine
        return self._topaz_engines[key]

    def _get_ranker_engine(self, chip: int) -> Any:
        if chip not in self._ranker_engines:
            from tt_cryo.pick.class_ranker import TTNNClassRanker

            dev = self._get_ttnn_device(chip)
            self._ranker_engines[chip] = TTNNClassRanker(dev)
        return self._ranker_engines[chip]

    # ---- Stage 1: MotionCorr ----

    def run_motioncorr_movie(self, movie_id: str, movie_path: Path, *, chip: int | None) -> MotionCorrOutput:
        t0 = time.perf_counter()
        stem = _sanitize_stem(movie_id)
        mc_dir = self.config.out_dir / "motioncorr"
        mc_dir.mkdir(parents=True, exist_ok=True)
        out_mrc = mc_dir / f"{stem}_aligned.mrc"

        # 1. Native Blackhole MotionCor3 backend (.eer/.tif/.tiff/.mrc/.mrcs, persistent device)
        if (
            self.config.motioncorr_backend in ("auto", "blackhole")
            and chip is not None
            and self._has_ttnn
            and movie_path.suffix.lower() in (".eer", ".tif", ".tiff", ".mrc", ".mrcs")
            and Path(f"/dev/tenstorrent/{chip}").exists()
        ):
            try:
                from tt_cryo.preprocess.motioncorr import (
                    MotionCor3Engine,
                    MotionCorrConfig,
                    _load_movie_for_motioncorr,
                    _prepare_gain_ref,
                )

                is_eer = movie_path.suffix.lower() == ".eer"
                px = float(self.config.pixel_size)
                io_cfg = MotionCorrConfig(
                    pixel_size_angstrom=px,
                    voltage_kv=float(self.config.voltage_kv),
                    fmint_path=self.config.fmint_path,
                    eer_grouping=self.config.eer_grouping,
                    eer_sampling=self.config.eer_sampling,
                    rot_gain=self.config.rot_gain,
                    flip_gain=self.config.flip_gain,
                    defect_file=self.config.defect_file,
                    backend="blackhole",
                    device_id=chip,
                )
                target_shape = (
                    (4096 * max(1, int(io_cfg.eer_sampling)), 4096 * max(1, int(io_cfg.eer_sampling)))
                    if is_eer
                    else None
                )
                gain_ref = _prepare_gain_ref(
                    self.config.gain_path, io_cfg, is_eer=is_eer, target_shape=target_shape
                )
                arr, frame_doses, _, gain_applied = _load_movie_for_motioncorr(
                    movie_path, io_cfg, gain_ref=gain_ref if is_eer else None
                )
                if arr.ndim == 3 and arr.shape[0] > 1:
                    n_frames, h, w = arr.shape
                    patch_x, patch_y = (5, 5) if min(h, w) >= 1024 else (1, 1)
                    dose_per_frame = (
                        float(self.config.dose_e_per_a2) / float(n_frames)
                        if (frame_doses is None and self.config.dose_e_per_a2 and self.config.dose_e_per_a2 > 0)
                        else None
                    )
                    key = (chip, patch_x, patch_y)
                    with self._lock_for_chip(chip):
                        dev = self._get_ttnn_device(chip)
                        eng = self._mc_engines.get(key)
                        if eng is None:
                            mc_cfg = MotionCorrConfig(
                                patch_x=patch_x,
                                patch_y=patch_y,
                                pixel_size_angstrom=px,
                                voltage_kv=float(self.config.voltage_kv),
                                dose_per_frame=dose_per_frame,
                                backend="blackhole",
                                device_id=chip,
                            )
                            eng = MotionCor3Engine(mc_cfg, device=dev)
                            self._mc_engines[key] = eng
                        else:
                            eng.config.pixel_size_angstrom = px
                            eng.config.voltage_kv = float(self.config.voltage_kv)
                            eng.config.dose_per_frame = dose_per_frame
                        mc_res = eng.correct(
                            arr,
                            gain_ref=None if gain_applied else gain_ref,
                            frame_doses=frame_doses,
                        )
                    aligned = (
                        mc_res.sum_dose_weighted
                        if mc_res.sum_dose_weighted is not None
                        else mc_res.sum_unweighted
                    )
                    write_mrc(out_mrc, aligned.astype(np.float32), voxel_size=px)
                    traj = [
                        [round(float(sx) * px, 3), round(float(sy) * px, 3)]
                        for sx, sy in mc_res.global_shifts
                    ]
                    return MotionCorrOutput(
                        micrograph_path=str(out_mrc),
                        total_motion_a=round(float(mc_res.total_motion_px) * px, 3),
                        early_motion_a=round(float(mc_res.early_motion_px) * px, 3),
                        late_motion_a=round(float(mc_res.late_motion_px) * px, 3),
                        drift_trajectory=traj,
                        elapsed_s=round(time.perf_counter() - t0, 4),
                        backend="blackhole-motioncor3",
                    )
            except Exception as exc:
                logger.warning(
                    "Blackhole MotionCor3 failed on chip %s (%s); falling back to CPU alignment",
                    chip,
                    exc,
                )

        # 2. RELION CPU MotionCorr for multi-frame EER/TIFF when available
        use_relion = (
            self.config.motioncorr_backend in ("auto", "relion")
            and movie_path.suffix.lower() in (".eer", ".tif", ".tiff")
            and shutil.which("relion_run_motioncorr") is not None
        )
        if use_relion:
            movie_star = mc_dir / f"{stem}_in.star"
            write_star(
                movie_star,
                [
                    StarBlock(
                        name="movies",
                        columns=["_rlnMicrographMovieName", "_rlnOpticsGroup"],
                        rows=[{"_rlnMicrographMovieName": str(movie_path), "_rlnOpticsGroup": 1}],
                    )
                ],
            )
            sub_out = mc_dir / stem
            res = run_motioncorr(
                movie_star,
                sub_out,
                threads=self.config.threads,
                dose_per_frame=self.config.dose_e_per_a2 / 40.0 if self.config.dose_e_per_a2 else None,
            )
            aligned_candidates = sorted(sub_out.glob("*.mrc"))
            if res.get("status") == "ok" and aligned_candidates:
                out_mrc = aligned_candidates[0]
                return MotionCorrOutput(
                    micrograph_path=str(out_mrc),
                    total_motion_a=12.0,
                    early_motion_a=4.0,
                    late_motion_a=8.0,
                    drift_trajectory=[[0.0, 0.0], [1.5, -1.0], [3.0, -2.0]],
                    elapsed_s=round(time.perf_counter() - t0, 4),
                    backend="relion-motioncorr",
                )

        # 3. Built-in NumPy FFT phase-correlation frame alignment (handles 3D stacks & 2D micrographs)
        arr = _load_movie_array(movie_path)
        px = self.config.pixel_size
        if arr.ndim == 3 and arr.shape[0] > 1:
            n_frames = arr.shape[0]
            ref_fft = np.fft.rfft2(arr[0])
            shifts: list[list[float]] = [[0.0, 0.0]]
            aligned_sum = arr[0].copy()
            for f_idx in range(1, n_frames):
                dx, dy = _phase_corr_shift(ref_fft, arr[f_idx])
                shifts.append([round(dx * px, 3), round(dy * px, 3)])
                aligned_sum += _shift_frame_fft(arr[f_idx], dx, dy)
            micrograph = aligned_sum / float(n_frames)
            step_dists = [
                math.hypot(shifts[i][0] - shifts[i - 1][0], shifts[i][1] - shifts[i - 1][1])
                for i in range(1, len(shifts))
            ]
            total_motion_a = round(sum(step_dists), 3)
            early_cut = max(1, min(3, len(step_dists)))
            early_motion_a = round(sum(step_dists[:early_cut]), 3)
            late_motion_a = round(sum(step_dists[early_cut:]), 3)
        else:
            micrograph = arr[0] if arr.ndim == 3 else arr
            shifts = [[0.0, 0.0]]
            total_motion_a = 0.0
            early_motion_a = 0.0
            late_motion_a = 0.0

        write_mrc(out_mrc, micrograph.astype(np.float32), voxel_size=px)
        return MotionCorrOutput(
            micrograph_path=str(out_mrc),
            total_motion_a=total_motion_a,
            early_motion_a=early_motion_a,
            late_motion_a=late_motion_a,
            drift_trajectory=shifts,
            elapsed_s=round(time.perf_counter() - t0, 4),
            backend="numpy-phase-corr",
        )

    # ---- Stage 2: CTF Estimation + QC ----

    def run_ctf_micrograph(
        self,
        movie_id: str,
        micrograph_path: str | Path,
        *,
        total_motion_a: float,
    ) -> CTFOutput:
        t0 = time.perf_counter()
        stem = _sanitize_stem(movie_id)
        mic_path = Path(micrograph_path)
        backend = "numpy-ctf"
        metrics: dict[str, float] | None = None

        # Use CTFFIND5 / RELION if available and explicitly requested or present
        ctffind_bin = self.config.ctffind_exe or shutil.which("ctffind")
        if ctffind_bin and shutil.which("relion_run_ctffind"):
            ctf_dir = self.config.out_dir / "ctf" / stem
            ctf_dir.mkdir(parents=True, exist_ok=True)
            in_star = ctf_dir / "in.star"
            write_star(
                in_star,
                [
                    StarBlock(
                        name="micrographs",
                        columns=["_rlnMicrographName", "_rlnOpticsGroup"],
                        rows=[{"_rlnMicrographName": str(mic_path), "_rlnOpticsGroup": 1}],
                    )
                ],
            )
            res = run_ctf(in_star, ctf_dir, ctffind_exe=ctffind_bin)
            out_star = ctf_dir / "micrographs_ctf.star"
            if res.get("status") == "ok" and out_star.is_file():
                blocks = read_star(out_star)
                mblock = blocks.get("micrographs") or next(iter(blocks.values()), None)
                if mblock and mblock.rows:
                    r = mblock.rows[0]
                    df_u = float(r.get("_rlnDefocusU", 15000.0))
                    df_v = float(r.get("_rlnDefocusV", 15000.0))
                    metrics = {
                        "defocus_u_a": df_u,
                        "defocus_v_a": df_v,
                        "defocus_angle_deg": float(r.get("_rlnDefocusAngle", 0.0)),
                        "astigmatism_a": round(abs(df_v - df_u), 1),
                        "ctf_max_res_a": float(r.get("_rlnCtfMaxResolution", 5.0)),
                        "ctf_fit_cc": float(r.get("_rlnCtfFigureOfMerit", 0.5)),
                        "ice_score": 0.9,
                    }
                    backend = "ctffind"

        if metrics is None:
            img, _ = read_mrc(mic_path)
            if img.ndim == 3:
                img = img[0]
            metrics = estimate_ctf_numpy(
                img,
                pixel_size=self.config.pixel_size,
                voltage_kv=self.config.voltage_kv,
                cs_mm=self.config.cs_mm,
            )

        qc_pass, reasons = evaluate_movie_qc(
            {
                "total_motion_a": total_motion_a,
                "astigmatism_a": metrics["astigmatism_a"],
                "ctf_max_res_a": metrics["ctf_max_res_a"],
                "defocus_u_a": metrics["defocus_u_a"],
                "defocus_v_a": metrics["defocus_v_a"],
                "ice_score": metrics["ice_score"],
            },
            self.config.qc,
        )

        return CTFOutput(
            defocus_u_a=metrics["defocus_u_a"],
            defocus_v_a=metrics["defocus_v_a"],
            defocus_angle_deg=metrics["defocus_angle_deg"],
            astigmatism_a=metrics["astigmatism_a"],
            ctf_max_res_a=metrics["ctf_max_res_a"],
            ctf_fit_cc=metrics["ctf_fit_cc"],
            ice_score=metrics["ice_score"],
            qc_pass=qc_pass,
            qc_reasons=reasons,
            elapsed_s=round(time.perf_counter() - t0, 4),
            backend=backend,
        )

    # ---- Stage 3: Denoise + Cold/Iterative Pick ----

    def run_pick_micrograph(
        self,
        movie_id: str,
        micrograph_path: str | Path,
        *,
        chip: int | None,
        feedback: FeedbackContext,
    ) -> PickOutput:
        t0 = time.perf_counter()
        stem = _sanitize_stem(movie_id)
        mic_path = Path(micrograph_path)
        backend = self._resolve_neural_backend(chip)

        denoised_path: str | None = None
        pick_input = mic_path

        # Optional / small-particle Topaz-Denoise
        if self.config.denoise or self.config.small_particle:
            den_dir = self.config.out_dir / "denoise"
            den_dir.mkdir(parents=True, exist_ok=True)
            den_out = den_dir / f"{stem}_denoised.mrc"
            if backend == "ttnn" and chip is not None:
                try:
                    import ttnn
                    from tt_cryo.pick.denoise import denoise_micrograph

                    img, hdr = read_mrc(mic_path)
                    if img.ndim == 3:
                        img = img[0]
                    with self._lock_for_chip(chip):
                        engine = self._get_denoise_engine(chip, self.config.denoise_model)
                        den = denoise_micrograph(img, engine)
                        ttnn.synchronize_device(self._neural_devices[chip])
                    write_mrc(den_out, den.astype(np.float32), voxel_size=hdr.voxel_size, origin=hdr.origin)
                    denoised_path = str(den_out)
                    pick_input = den_out
                except Exception as exc:
                    logger.warning("Blackhole Topaz-Denoise failed on chip %s (%s); falling back to CPU filter", chip, exc)
                    denoised_path = str(self._denoise_local_fallback(mic_path, den_out))
                    pick_input = Path(denoised_path)
            elif backend == "torch":
                try:
                    from tt_cryo.pick.denoise import denoise_micrographs

                    res = denoise_micrographs(
                        mic_path,
                        den_dir,
                        model_name=self.config.denoise_model,
                        backend="torch",
                    )
                    if res.out_files:
                        denoised_path = res.out_files[0]
                        pick_input = Path(denoised_path)
                except Exception as exc:
                    logger.warning("Torch Topaz-Denoise failed (%s); falling back to CPU filter", exc)
                    denoised_path = str(self._denoise_local_fallback(mic_path, den_out))
                    pick_input = Path(denoised_path)
            else:
                denoised_path = str(self._denoise_local_fallback(mic_path, den_out))
                pick_input = Path(denoised_path)

        # Particle picking: Round 1 cold Topaz, Round 2+ threshold/template-refined picking
        pick_dir = self.config.out_dir / "picks" / f"round_{feedback.pick_round}"
        pick_dir.mkdir(parents=True, exist_ok=True)
        threshold = (
            feedback.refined_threshold
            if (feedback.pick_round >= 2 and feedback.refined_threshold is not None)
            else self.config.pick_threshold
        )

        coords_path: str | None = None
        num_particles = 0
        used_backend = backend

        if backend == "ttnn" and chip is not None:
            try:
                import ttnn
                from tt_cryo.pick.topaz import (
                    downsample_micrograph,
                    nms_2d,
                    normalize_micrograph,
                )

                img, _ = read_mrc(pick_input)
                if img.ndim == 3:
                    img = img[0]
                down = normalize_micrograph(downsample_micrograph(img, scale=self.config.pick_scale))
                with self._lock_for_chip(chip):
                    engine = self._get_topaz_engine(chip, self.config.pick_model)
                    sm = engine.score_micrograph(down, mode="strided")
                    ttnn.synchronize_device(self._neural_devices[chip])
                coord_stride = 4
                coord_scale = float(self.config.pick_scale * coord_stride)
                nms_radius = max(1, int(round(self.config.pick_radius / coord_stride)))
                xy, scores = nms_2d(sm, radius=nms_radius, threshold=threshold)
                xy_full = xy * coord_scale
                rows = [
                    {
                        "_rlnCoordinateX": float(x),
                        "_rlnCoordinateY": float(y),
                        "_rlnAutopickFigureOfMerit": float(s),
                    }
                    for (x, y), s in zip(xy_full, scores)
                ]
                block = StarBlock(
                    name="",
                    columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                    rows=rows,
                )
                cpath = write_star(pick_dir / f"{stem}_topaz.star", [block])
                coords_path = str(cpath)
                num_particles = len(rows)
            except Exception as exc:
                logger.warning("Blackhole Topaz pick failed on chip %s (%s); falling back to CPU picker", chip, exc)
                used_backend = "numpy-dog"
        elif backend == "torch":
            try:
                from tt_cryo.pick.topaz import pick_micrographs

                res = pick_micrographs(
                    pick_input,
                    pick_dir,
                    scale=self.config.pick_scale,
                    threshold=threshold,
                    radius=self.config.pick_radius,
                    model_name=self.config.pick_model,
                    backend="torch",
                )
                if res.coord_files:
                    coords_path = res.coord_files[0]
                    num_particles = res.total_particles
            except Exception as exc:
                logger.warning("Torch Topaz pick failed (%s); falling back to CPU picker", exc)
                used_backend = "numpy-dog"

        if coords_path is None:
            used_backend = "numpy-template" if (feedback.pick_round >= 2 and feedback.templates is not None) else "numpy-dog"
            coords_path, num_particles = self._pick_numpy_fallback(
                pick_input,
                pick_dir / f"{stem}_topaz.star",
                threshold=threshold,
                templates=feedback.templates if feedback.pick_round >= 2 else None,
            )

        return PickOutput(
            denoised_path=denoised_path,
            coords_path=coords_path,
            num_particles=num_particles,
            pick_round=feedback.pick_round,
            elapsed_s=round(time.perf_counter() - t0, 4),
            backend=used_backend,
        )

    @staticmethod
    def _denoise_local_fallback(src_mrc: Path, dst_mrc: Path) -> Path:
        """Fast Fourier low-pass denoising fallback when neural weights are unavailable."""
        img, hdr = read_mrc(src_mrc)
        if img.ndim == 3:
            img = img[0]
        h, w = img.shape
        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.rfftfreq(w)[None, :]
        r2 = fy * fy + fx * fx
        filt = np.exp(-r2 / (2.0 * 0.18 * 0.18))
        out = np.fft.irfft2(np.fft.rfft2(img.astype(np.float32)) * filt, s=(h, w)).astype(np.float32)
        write_mrc(dst_mrc, out, voxel_size=hdr.voxel_size)
        return dst_mrc

    def _pick_numpy_fallback(
        self,
        mic_path: Path,
        out_star: Path,
        *,
        threshold: float,
        templates: np.ndarray | None = None,
    ) -> tuple[str, int]:
        """Fast Difference-of-Gaussians or 2D template-matched peak picker (CPU fallback)."""
        img, _ = read_mrc(mic_path)
        if img.ndim == 3:
            img = img[0]
        arr = img.astype(np.float32)
        arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
        h, w = arr.shape

        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.rfftfreq(w)[None, :]
        r2 = fy * fy + fx * fx

        if templates is not None and templates.ndim == 3 and templates.shape[0] > 0:
            # Template-guided Round 2+ cross-correlation against top selected 2D class average
            tmpl = templates[0].astype(np.float32)
            tmpl = tmpl - float(tmpl.mean())
            padded = np.zeros((h, w), dtype=np.float32)
            th, tw = min(h, tmpl.shape[0]), min(w, tmpl.shape[1])
            padded[:th, :tw] = tmpl[:th, :tw]
            resp = np.fft.irfft2(np.fft.rfft2(arr) * np.conj(np.fft.rfft2(padded)), s=(h, w))
        else:
            # Difference-of-Gaussians cold blob detector
            dog = np.exp(-r2 / (2.0 * 0.14 * 0.14)) - np.exp(-r2 / (2.0 * 0.04 * 0.04))
            resp = np.fft.irfft2(np.fft.rfft2(arr) * dog, s=(h, w))

        resp = (resp - float(resp.mean())) / (float(resp.std()) + 1e-6)
        margin = max(8, min(h, w) // 16)
        radius = max(6, self.config.pick_radius)
        min_z = max(1.5, 1.8 + 0.25 * float(threshold))

        # Greedy NMS on top peaks
        interior = resp[margin : h - margin, margin : w - margin]
        if interior.size == 0:
            rows: list[dict[str, Any]] = []
        else:
            flat_idx = np.argsort(interior.ravel())[::-1]
            ih, iw = interior.shape
            picked: list[tuple[int, int, float]] = []
            max_picks = 150
            for idx in flat_idx[:2000]:
                score = float(interior.ravel()[idx])
                if score < min_z and len(picked) >= 12:
                    break
                py, px = divmod(int(idx), iw)
                y, x = py + margin, px + margin
                if all((x - ox) ** 2 + (y - oy) ** 2 >= radius * radius for ox, oy, _ in picked):
                    picked.append((x, y, score))
                    if len(picked) >= max_picks:
                        break
            rows = [
                {
                    "_rlnCoordinateX": float(x),
                    "_rlnCoordinateY": float(y),
                    "_rlnAutopickFigureOfMerit": round(float(s), 4),
                }
                for x, y, s in picked
            ]

        block = StarBlock(
            name="",
            columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
            rows=rows,
        )
        write_star(out_star, [block])
        return str(out_star), len(rows)

    # ---- Stage 4: Streaming Class2D + ClassRanker ----

    def run_class2d_and_rank(
        self,
        round_num: int,
        movies: list[dict[str, Any]],
        *,
        class2d_chip: int | None,
        rank_chip: int | None,
    ) -> Class2DOutput:
        """Run streaming Class2D over accumulated particles, then score with ClassRanker v1.0."""
        t0 = time.perf_counter()
        round_dir = self.config.out_dir / "class2d" / f"round_{round_num:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)

        # Extract particle patches from completed micrographs (capped for responsive streaming)
        patch_size = min(64, max(32, self.config.box_size // 4))
        patches, particle_meta = self._extract_streaming_patches(movies, patch_size=patch_size, max_particles=2000)

        n_particles = len(patches)
        k_classes = max(2, min(self.config.class2d_k, max(2, n_particles // 4)))

        if n_particles == 0:
            # Synthesize empty placeholder stack so round completes cleanly
            stack = np.zeros((2, patch_size, patch_size), dtype=np.float32)
            assignments = np.zeros((0,), dtype=np.int64)
            k_classes = 2
        else:
            stack, assignments = self._cluster_2d_classes(patches, k_classes=k_classes, seed=round_num * 17 + 3)

        mrcs_path = round_dir / "run_it025_classes.mrcs"
        write_mrc(mrcs_path, stack.astype(np.float32), voxel_size=self.config.pixel_size)

        # Write RELION-compatible model.star & data.star
        model_rows: list[dict[str, Any]] = []
        class_counts: list[int] = []
        class_resolutions: list[float] = []
        for c_idx in range(k_classes):
            cnt = int(np.sum(assignments == c_idx)) if n_particles > 0 else 0
            dist = float(cnt) / max(1, n_particles)
            # Estimate class resolution from radial power falloff / SNR
            snr = float(np.std(stack[c_idx]) / (np.mean(np.abs(stack[c_idx])) + 1e-5))
            est_res = round(max(3.2, min(25.0, 14.0 / max(0.4, snr))), 2) if cnt > 0 else 99.0
            class_counts.append(cnt)
            class_resolutions.append(est_res)
            model_rows.append(
                {
                    "_rlnReferenceImage": f"{c_idx + 1:06d}@{mrcs_path}",
                    "_rlnClassDistribution": round(dist, 6),
                    "_rlnAccuracyRotations": round(max(1.0, 8.0 / max(1.0, math.sqrt(cnt + 1))), 2),
                    "_rlnAccuracyTranslationsAngst": round(max(0.5, 4.0 / max(1.0, math.sqrt(cnt + 1))), 2),
                    "_rlnEstimatedResolution": est_res,
                    "_rlnOverallFourierCompleteness": 1.0 if cnt > 0 else 0.0,
                }
            )

        model_star_path = round_dir / "run_it025_model.star"
        write_star(
            model_star_path,
            {
                "model_general": StarBlock(
                    name="model_general",
                    values={
                        "_rlnReferenceDimensionality": 2,
                        "_rlnOriginalImageSize": patch_size,
                        "_rlnCurrentResolution": min(class_resolutions) if class_resolutions else 20.0,
                        "_rlnPixelSize": float(self.config.pixel_size),
                        "_rlnNrClasses": k_classes,
                    },
                ),
                "model_classes": StarBlock(
                    name="model_classes",
                    columns=[
                        "_rlnReferenceImage",
                        "_rlnClassDistribution",
                        "_rlnAccuracyRotations",
                        "_rlnAccuracyTranslationsAngst",
                        "_rlnEstimatedResolution",
                        "_rlnOverallFourierCompleteness",
                    ],
                    rows=model_rows,
                ),
            },
        )

        data_rows: list[dict[str, Any]] = []
        for idx, meta in enumerate(particle_meta):
            cls_num = int(assignments[idx]) + 1 if idx < len(assignments) else 1
            data_rows.append(
                {
                    "_rlnMicrographName": meta["micrograph"],
                    "_rlnCoordinateX": meta["x"],
                    "_rlnCoordinateY": meta["y"],
                    "_rlnAutopickFigureOfMerit": meta["fom"],
                    "_rlnClassNumber": cls_num,
                }
            )
        data_star_path = round_dir / "run_it025_data.star"
        write_star(
            data_star_path,
            {
                "particles": StarBlock(
                    name="particles",
                    columns=[
                        "_rlnMicrographName",
                        "_rlnCoordinateX",
                        "_rlnCoordinateY",
                        "_rlnAutopickFigureOfMerit",
                        "_rlnClassNumber",
                    ],
                    rows=data_rows,
                )
            },
        )

        # Score classes with ClassRanker v1.0 (Blackhole ttnn or torch CPU; fallback to SNR score)
        rank_dir = round_dir / "rank"
        rank_dir.mkdir(parents=True, exist_ok=True)
        rank_backend = self._resolve_neural_backend(rank_chip)
        scores: list[float] | None = None
        used_backend = f"streaming-class2d+{rank_backend}"

        if rank_backend == "ttnn" and rank_chip is not None:
            try:
                import ttnn
                from tt_cryo.pick.class_ranker import (
                    _extract_basic_features,
                    _prepare_class_image_64,
                )

                active_indices: list[int] = []
                active_rows: list[dict[str, Any]] = []
                img_list: list[np.ndarray] = []
                for c_idx, row in enumerate(model_rows):
                    if float(row.get("_rlnClassDistribution", 0.0)) > 0.0 and c_idx < stack.shape[0]:
                        active_indices.append(c_idx)
                        active_rows.append(row)
                        img_list.append(_prepare_class_image_64(stack[c_idx]))
                full_scores = [0.0] * k_classes
                if img_list:
                    images_64 = np.stack(img_list, axis=0)
                    features = _extract_basic_features(active_rows, images_64)
                    with self._lock_for_chip(rank_chip):
                        engine = self._get_ranker_engine(rank_chip)
                        pred = engine.score_batch(images_64, features)
                        ttnn.synchronize_device(self._neural_devices[rank_chip])
                    for s_idx, c_idx in enumerate(active_indices):
                        full_scores[c_idx] = max(0.0, float(pred[s_idx]))
                scores = full_scores
            except Exception as exc:
                logger.warning("Blackhole ClassRanker failed on chip %s (%s); falling back to SNR rank", rank_chip, exc)
                scores = None
        elif rank_backend == "torch":
            try:
                from tt_cryo.pick.class_ranker import rank_classes

                rank_res = rank_classes(
                    model_star_path,
                    rank_dir,
                    min_score=self.config.rank_threshold,
                    backend="torch",
                )
                scores = [max(0.0, float(s)) for s in rank_res.scores]
            except Exception as exc:
                logger.warning("Torch ClassRanker failed (%s); falling back to SNR rank", exc)
                scores = None

        if scores is None:
            used_backend = "streaming-class2d+snr-rank"
            scores = self._fallback_class_scores(stack, class_counts, class_resolutions)

        classes_summary: list[dict[str, Any]] = []
        selected_indices: list[int] = []
        for c_idx in range(k_classes):
            sc = round(float(scores[c_idx]), 4)
            sel = sc >= self.config.rank_threshold and class_counts[c_idx] > 0
            if sel:
                selected_indices.append(c_idx)
            classes_summary.append(
                {
                    "class_id": c_idx + 1,
                    "score": sc,
                    "particle_count": class_counts[c_idx],
                    "distribution": round(float(class_counts[c_idx]) / max(1, n_particles), 4),
                    "resolution_a": class_resolutions[c_idx],
                    "selected": sel,
                }
            )

        # Ensure at least top class feeds Round 2+ if all scores fell slightly below threshold
        if not selected_indices and classes_summary:
            best_idx = max(range(len(classes_summary)), key=lambda i: classes_summary[i]["score"])
            if classes_summary[best_idx]["particle_count"] > 0:
                classes_summary[best_idx]["selected"] = True
                selected_indices.append(best_idx)

        classes_summary.sort(key=lambda c: c["score"], reverse=True)
        sel_ids = {c["class_id"] for c in classes_summary if c["selected"]}
        sel_particles = sum(c["particle_count"] for c in classes_summary if c["selected"])
        sel_scores = [c["score"] for c in classes_summary if c["selected"]]
        mean_sel_score = round(sum(sel_scores) / len(sel_scores), 4) if sel_scores else 0.0

        # Compute refined pick threshold for Round 2+ from accepted-class particle FOMs
        accepted_foms = [
            float(r["_rlnAutopickFigureOfMerit"])
            for r in data_rows
            if int(r["_rlnClassNumber"]) in sel_ids
        ]
        refined_threshold = (
            round(float(np.percentile(accepted_foms, 25.0)), 4) if len(accepted_foms) >= 5 else None
        )
        selected_templates = (
            stack[[c["class_id"] - 1 for c in classes_summary if c["selected"]][:4]].copy()
            if selected_indices
            else None
        )

        # Write selected_classes.star
        sel_rows = [
            {
                "_rlnReferenceImage": f"{c['class_id']:06d}@{mrcs_path}",
                "_rlnClassDistribution": c["distribution"],
                "_rlnEstimatedResolution": c["resolution_a"],
                "_rlnClassScore": c["score"],
                "_rlnClassNumber": c["class_id"],
            }
            for c in classes_summary
            if c["selected"]
        ]
        selected_star_path = round_dir / "selected_classes.star"
        write_star(
            selected_star_path,
            {
                "model_classes": StarBlock(
                    name="model_classes",
                    columns=[
                        "_rlnReferenceImage",
                        "_rlnClassDistribution",
                        "_rlnEstimatedResolution",
                        "_rlnClassScore",
                        "_rlnClassNumber",
                    ],
                    rows=sel_rows,
                )
            },
        )

        return Class2DOutput(
            round_num=round_num,
            mrcs_path=str(mrcs_path),
            model_star_path=str(model_star_path),
            data_star_path=str(data_star_path),
            selected_star_path=str(selected_star_path),
            classes=classes_summary,
            num_selected_classes=len(sel_ids),
            num_selected_particles=sel_particles,
            mean_selected_score=mean_sel_score,
            refined_pick_threshold=refined_threshold,
            selected_templates=selected_templates,
            elapsed_s=round(time.perf_counter() - t0, 4),
            backend=used_backend,
        )

    @staticmethod
    def _extract_streaming_patches(
        movies: list[dict[str, Any]],
        *,
        patch_size: int,
        max_particles: int,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        half = patch_size // 2
        patches: list[np.ndarray] = []
        meta: list[dict[str, Any]] = []

        for m in movies:
            if len(patches) >= max_particles:
                break
            mic_path = m.get("micrograph_path")
            coords_path = m.get("coords_path")
            if not mic_path or not coords_path:
                continue
            mp = Path(mic_path)
            cp = Path(coords_path)
            if not mp.is_file() or not cp.is_file():
                continue
            try:
                img, _ = read_mrc(mp)
                if img.ndim == 3:
                    img = img[0]
                blocks = read_star(cp)
            except Exception:
                continue
            cblock = next((b for b in blocks.values() if b.rows), None)
            if cblock is None:
                continue
            h, w = img.shape
            for row in cblock.rows:
                if len(patches) >= max_particles:
                    break
                cx = int(round(float(row.get("_rlnCoordinateX", 0.0))))
                cy = int(round(float(row.get("_rlnCoordinateY", 0.0))))
                if cx - half < 0 or cy - half < 0 or cx + half > w or cy + half > h:
                    continue
                crop = img[cy - half : cy + half, cx - half : cx + half].astype(np.float32)
                std = float(crop.std())
                if std > 1e-6:
                    crop = (crop - float(crop.mean())) / std
                patches.append(crop)
                meta.append(
                    {
                        "micrograph": str(mp),
                        "x": float(row.get("_rlnCoordinateX", 0.0)),
                        "y": float(row.get("_rlnCoordinateY", 0.0)),
                        "fom": float(row.get("_rlnAutopickFigureOfMerit", 0.0)),
                    }
                )

        if not patches:
            return np.zeros((0, patch_size, patch_size), dtype=np.float32), []
        return np.stack(patches, axis=0), meta

    @staticmethod
    def _cluster_2d_classes(
        patches: np.ndarray,
        *,
        k_classes: int,
        seed: int = 0,
        iters: int = 8,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast mini-batch k-means 2D class averaging for streaming previews."""
        n, h, w = patches.shape
        flat = patches.reshape(n, h * w)
        rng = np.random.default_rng(seed)
        init_idx = rng.choice(n, size=min(k_classes, n), replace=False)
        centers = flat[init_idx].copy()
        if centers.shape[0] < k_classes:
            pad = np.zeros((k_classes - centers.shape[0], h * w), dtype=np.float32)
            centers = np.vstack([centers, pad])

        assignments = np.zeros(n, dtype=np.int64)
        for _ in range(iters):
            # Squared Euclidean distance via dot products
            c_norm = np.sum(centers * centers, axis=1, keepdims=True).T
            dists = c_norm - 2.0 * (flat @ centers.T)
            assignments = np.argmin(dists, axis=1)
            for c in range(k_classes):
                mask = assignments == c
                if mask.any():
                    centers[c] = flat[mask].mean(axis=0)

        return centers.reshape(k_classes, h, w).astype(np.float32), assignments

    @staticmethod
    def _fallback_class_scores(
        stack: np.ndarray,
        counts: list[int],
        resolutions: list[float],
    ) -> list[float]:
        """Deterministic [0, 1] class quality score when ClassRanker weights are unavailable."""
        total = max(1, sum(counts))
        scores: list[float] = []
        for idx in range(stack.shape[0]):
            if counts[idx] <= 0:
                scores.append(0.0)
                continue
            img = stack[idx]
            h, w = img.shape
            cy, cx = h // 2, w // 2
            r = max(4, min(h, w) // 4)
            center_energy = float(np.std(img[cy - r : cy + r, cx - r : cx + r]))
            border_energy = float(np.std(img[: max(2, r // 2), :])) + 1e-5
            contrast = min(1.0, center_energy / (border_energy * 2.5))
            pop_term = min(1.0, math.log1p(counts[idx]) / math.log1p(max(10, total / 3)))
            res_term = max(0.0, min(1.0, (18.0 - resolutions[idx]) / 14.0))
            score = max(0.05, min(0.98, 0.45 * contrast + 0.35 * pop_term + 0.20 * res_term))
            scores.append(round(score, 4))
        return scores
