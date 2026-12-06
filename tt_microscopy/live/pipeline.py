"""Continuous streaming pipeline orchestrator (``LiveSession``) for ``tt-microscopy live``."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from tt_microscopy.live.config import DeviceScheduler, LiveConfig
from tt_microscopy.live.export import export_star_files
from tt_microscopy.live.render import render_mrcs_gallery
from tt_microscopy.live.stages import FeedbackContext, LiveStageExecutor
from tt_microscopy.live.state import LiveStateStore
from tt_microscopy.live.watcher import StableFileWatcher


class LiveSession:
    """Orchestrates continuous microscope-side streaming across QuietBox 2 lanes.

    Pipeline flow:
      watch incoming movies (stable-file check)
        -> MotionCorr (chip 0 / CPU)
        -> CTF estimation + QC filtering (CPU)
        -> Denoise (auto for <100 kDa) + Topaz Pick (chip 1, Round 1 cold -> Round 2+ refined)
        -> Streaming Class2D (chips 2-3) + ClassRanker v1.0 (chip 1)
        -> Feedback loop updates pick threshold & 2D class templates for subsequent movies
    """

    def __init__(
        self,
        config: LiveConfig,
        *,
        executor: LiveStageExecutor | None = None,
    ) -> None:
        self.config = config
        self.config.out_dir.mkdir(parents=True, exist_ok=True)
        self.store = LiveStateStore(self.config.out_dir)
        self.scheduler = DeviceScheduler(self.config.devices)
        self.executor = executor or LiveStageExecutor(self.config)
        self.watcher = StableFileWatcher(
            self.config.watch_dir,
            stable_seconds=self.config.stable_seconds,
            recursive=self.config.recursive_watch,
            known_ids=self.store.known_movie_ids,
        )

        self._mc_queue: queue.Queue[tuple[str, Path]] = queue.Queue()
        self._ctf_queue: queue.Queue[tuple[str, str, float]] = queue.Queue()
        self._pick_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._class2d_trigger = threading.Event()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # set => paused
        self._lock = threading.RLock()

        self._started_at = time.time()
        self._started_mono = time.monotonic()
        self._completion_times: deque[tuple[float, int]] = deque(maxlen=500)
        self._feedback = FeedbackContext(pick_round=int(self.store.get_meta("pick_round", 1)))
        self._last_class2d_particles = int(self.store.get_meta("last_class2d_particles", 0))
        self._last_class2d_movies = int(self.store.get_meta("last_class2d_movies", 0))
        self._class2d_running = False
        self._threads: list[threading.Thread] = []
        self._gallery_cache_round: int = -1
        self._gallery_cache_urls: list[str] = []

        self.store.set_meta("config", self.config.to_dict())
        self.store.set_meta("started_at", self._started_at)
        self.store.set_meta("small_particle", self.config.small_particle)
        self.store.set_meta("paused", False)

    # ---- Lifecycle & controls ----

    def start(self) -> None:
        """Recover any interrupted movies and launch background streaming worker threads."""
        if self._threads:
            return
        self._stop_event.clear()
        if hasattr(self.executor, "preopen_devices") and self.config.devices:
            self.executor.preopen_devices(list(self.config.devices))
        recovered = self.store.recover_in_flight()
        for m in recovered:
            self._mc_queue.put((m["movie_id"], Path(m["path"])))
        if recovered:
            self.store.log_event("session", f"Recovered {len(recovered)} queued movie(s) from prior run")
        self.store.log_event(
            "session",
            f"Live session started (mode={self.scheduler.plan.mode}, watch={self.config.watch_dir})",
        )

        workers = [
            ("watcher", self._watch_loop),
            ("motioncorr", self._motioncorr_loop),
            ("ctf", self._ctf_loop),
            ("pick", self._pick_loop),
            ("class2d", self._class2d_loop),
        ]
        for name, target in workers:
            t = threading.Thread(target=target, name=f"live-{name}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, *, timeout_s: float = 10.0) -> None:
        """Stop all worker threads, persist final snapshot, and release device handles."""
        self._stop_event.set()
        self._class2d_trigger.set()
        for t in self._threads:
            t.join(timeout=timeout_s)
        self._threads.clear()
        try:
            self.store.write_json_snapshot(self.status_snapshot())
        except Exception:
            pass
        self.executor.close()
        self.store.close()

    def pause(self) -> dict[str, Any]:
        self._pause_event.set()
        self.store.set_meta("paused", True)
        self.store.log_event("control", "Streaming paused by operator")
        return {"paused": True}

    def resume(self) -> dict[str, Any]:
        self._pause_event.clear()
        self.store.set_meta("paused", False)
        self.store.log_event("control", "Streaming resumed by operator")
        return {"paused": False}

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def set_small_particle(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            if enabled:
                self.config.apply_small_particle_preset()
            else:
                self.config.small_particle = False
                self.config.denoise = False
            self.store.set_meta("small_particle", self.config.small_particle)
            self.store.set_meta("config", self.config.to_dict())
        self.store.log_event(
            "control",
            f"Small-particle (<100 kDa) denoise preset {'enabled' if enabled else 'disabled'}",
        )
        return {"small_particle": self.config.small_particle, "denoise": self.config.denoise}

    def trigger_class2d(self) -> dict[str, Any]:
        self._class2d_trigger.set()
        self.store.log_event("control", "Manual Class2D round requested")
        return {"triggered": True}

    def export_star(self, *, include_rejected: bool = False) -> dict[str, Any]:
        res = export_star_files(self.store, self.config, include_rejected=include_rejected)
        self.store.log_event(
            "export",
            f"Exported STAR files ({res['num_micrographs']} micrographs, {res['num_particles']} particles, "
            f"{res['num_selected_classes']} selected classes)",
        )
        return res

    def update_qc_thresholds(self, partial: dict[str, Any]) -> dict[str, Any]:
        """Update QC thresholds (allowing None for unbounded bounds) and non-destructively re-evaluate."""
        with self._lock:
            self.config.qc.update_from_dict(partial)
            self.store.set_meta("config", self.config.to_dict())
            counts = self.store.reevaluate_qc(self.config.qc)
            self.store.write_json_snapshot(self.status_snapshot())
        self.store.log_event(
            "qc",
            f"Updated QC cutoffs: kept {counts['kept']}/{counts['total']} exposures "
            f"({counts['rejected']} rejected)",
        )
        return {
            "ok": True,
            "qc_criteria": self.config.qc.to_dict(),
            "kept": counts["kept"],
            "rejected": counts["rejected"],
            "total": counts["total"],
        }

    def set_movie_override(self, movie_id: str, override: str | None) -> dict[str, Any] | None:
        """Apply manual keep/reject/auto override on one exposure."""
        with self._lock:
            movie = self.store.set_movie_override(movie_id, override, criteria=self.config.qc)
            if movie is None:
                return None
            stats = self.store.summary_stats()
            self.store.write_json_snapshot(self.status_snapshot())
        label = movie.get("qc_override") or "auto"
        self.store.log_event("qc", f"Override {movie_id} -> {label} (qc_pass={movie.get('qc_pass')})")
        return {
            "ok": True,
            "movie": movie,
            "counts": {
                "kept": stats["qc_pass_movies"],
                "rejected": stats["qc_fail_movies"],
                "total": stats["done_movies"],
            },
        }

    def update_class_selection(
        self,
        *,
        min_score: float | None = None,
        selected_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Update selected classes on the latest Class2D round and return the refreshed gallery summary."""
        with self._lock:
            if min_score is not None:
                self.config.rank_threshold = float(min_score)
                self.store.set_meta("config", self.config.to_dict())
            updated = self.store.update_class_selection(min_score=min_score, selected_ids=selected_ids)
            if updated is None:
                return {"ok": False, "error": "No Class2D round available to select."}
            self.store.write_json_snapshot(self.status_snapshot())
        self.store.log_event(
            "class2d",
            f"Updated Round {updated['round_num']} selection: "
            f"{updated['num_selected_classes']}/{updated['num_classes']} classes "
            f"({updated['num_selected_particles']} particles)",
        )
        return {"ok": True, "gallery": self.class_gallery()}

    # ---- Deterministic single-pass helper (great for tests & scripted dogfooding) ----

    def process_movie_sync(self, movie_id: str, movie_path: Path) -> dict[str, Any]:
        """Process one movie synchronously through MotionCorr -> CTF -> Pick."""
        self.store.register_movie(
            movie_id,
            movie_path,
            movie_path.stat().st_size if movie_path.exists() else 0,
            movie_path.stat().st_mtime if movie_path.exists() else time.time(),
        )
        mc_out = self._run_motioncorr_step(movie_id, movie_path)
        ctf_out = self._run_ctf_step(movie_id, mc_out.micrograph_path, mc_out.total_motion_a)
        if ctf_out.qc_pass:
            self._run_pick_step(movie_id, mc_out.micrograph_path)
        else:
            self.store.update_movie(movie_id, status="done")
        self._maybe_schedule_class2d()
        self.store.write_json_snapshot(self.status_snapshot())
        return self.store.get_movie(movie_id) or {}

    def run_class2d_sync(self) -> dict[str, Any]:
        """Execute one Class2D + ClassRanker round synchronously and update Round 2+ feedback."""
        self._execute_class2d_round()
        self.store.write_json_snapshot(self.status_snapshot())
        return self.store.latest_class2d_round() or {}

    # ---- Internal stage helpers ----

    def _run_motioncorr_step(self, movie_id: str, movie_path: Path) -> Any:
        self.store.update_movie(movie_id, status="motioncorr")
        chip = self.scheduler.acquire("motioncorr")
        t0 = time.perf_counter()
        try:
            out = self.executor.run_motioncorr_movie(movie_id, movie_path, chip=chip)
        finally:
            self.scheduler.release(chip, time.perf_counter() - t0)
        self.store.update_movie(
            movie_id,
            micrograph_path=out.micrograph_path,
            total_motion_a=out.total_motion_a,
            early_motion_a=out.early_motion_a,
            late_motion_a=out.late_motion_a,
            drift_trajectory=out.drift_trajectory,
            elapsed_motioncorr_s=out.elapsed_s,
        )
        return out

    def _run_ctf_step(self, movie_id: str, micrograph_path: str, total_motion_a: float) -> Any:
        self.store.update_movie(movie_id, status="ctf")
        out = self.executor.run_ctf_micrograph(
            movie_id,
            micrograph_path,
            total_motion_a=total_motion_a,
        )
        self.store.update_movie(
            movie_id,
            defocus_u_a=out.defocus_u_a,
            defocus_v_a=out.defocus_v_a,
            defocus_angle_deg=out.defocus_angle_deg,
            astigmatism_a=out.astigmatism_a,
            ctf_max_res_a=out.ctf_max_res_a,
            ctf_fit_cc=out.ctf_fit_cc,
            ice_score=out.ice_score,
            qc_pass=out.qc_pass,
            qc_reasons=out.qc_reasons,
            elapsed_ctf_s=out.elapsed_s,
        )
        return out

    def _run_pick_step(self, movie_id: str, micrograph_path: str) -> Any:
        self.store.update_movie(movie_id, status="picking")
        with self._lock:
            fb = FeedbackContext(
                pick_round=self._feedback.pick_round,
                refined_threshold=self._feedback.refined_threshold,
                templates=self._feedback.templates,
                selected_class_scores=list(self._feedback.selected_class_scores),
            )
        chip = self.scheduler.acquire("neural")
        t0 = time.perf_counter()
        try:
            out = self.executor.run_pick_micrograph(movie_id, micrograph_path, chip=chip, feedback=fb)
        finally:
            self.scheduler.release(chip, time.perf_counter() - t0)
        self.store.update_movie(
            movie_id,
            status="done",
            denoised_path=out.denoised_path,
            coords_path=out.coords_path,
            num_particles=out.num_particles,
            pick_round=out.pick_round,
            elapsed_pick_s=out.elapsed_s,
        )
        with self._lock:
            self._completion_times.append((time.monotonic(), out.num_particles))
        return out

    def _maybe_schedule_class2d(self) -> None:
        stats = self.store.summary_stats()
        qc_particles = stats["qc_particles"]
        qc_movies = stats["qc_pass_movies"]
        if qc_particles < self.config.class2d_min_particles:
            return
        new_particles = qc_particles - self._last_class2d_particles
        new_movies = qc_movies - self._last_class2d_movies
        if self._last_class2d_particles == 0 or (
            new_particles >= self.config.class2d_interval_particles
            or new_movies >= self.config.class2d_interval_movies
        ):
            self._class2d_trigger.set()

    def _execute_class2d_round(self) -> None:
        with self._lock:
            if self._class2d_running:
                return
            self._class2d_running = True
        try:
            movies = self.store.completed_movies(qc_only=True)
            stats = self.store.summary_stats()
            if not movies:
                return
            existing = self.store.list_class2d_rounds()
            round_num = (existing[-1]["round_num"] + 1) if existing else 1
            self.store.record_class2d_round(
                round_num,
                status="running",
                trigger_movies=len(movies),
                trigger_particles=stats["qc_particles"],
            )
            self.store.log_event(
                "class2d",
                f"Starting Class2D Round {round_num} ({stats['qc_particles']} particles from {len(movies)} micrographs)",
            )

            c2d_chip = self.scheduler.acquire("class2d")
            rank_chip = self.scheduler.acquire("neural") if self.scheduler.plan.mode == "quietbox-4chip" else None
            t0 = time.perf_counter()
            try:
                out = self.executor.run_class2d_and_rank(
                    round_num,
                    movies,
                    class2d_chip=c2d_chip,
                    rank_chip=rank_chip if rank_chip is not None else c2d_chip,
                )
            finally:
                elapsed = time.perf_counter() - t0
                self.scheduler.release(rank_chip, elapsed * 0.1)
                self.scheduler.release(c2d_chip, elapsed)

            self.store.record_class2d_round(
                round_num,
                status="done",
                trigger_movies=len(movies),
                trigger_particles=stats["qc_particles"],
                mrcs_path=out.mrcs_path,
                model_star_path=out.model_star_path,
                data_star_path=out.data_star_path,
                selected_star_path=out.selected_star_path,
                num_classes=len(out.classes),
                num_selected_classes=out.num_selected_classes,
                num_selected_particles=out.num_selected_particles,
                mean_selected_score=out.mean_selected_score,
                elapsed_s=out.elapsed_s,
                classes=out.classes,
                finished=True,
            )

            # Iterative Improvement Loop: feed Round 1+ selected classes back into Round 2+ picking
            with self._lock:
                self._last_class2d_particles = stats["qc_particles"]
                self._last_class2d_movies = len(movies)
                self._feedback.pick_round = round_num + 1
                self._feedback.refined_threshold = out.refined_pick_threshold
                self._feedback.templates = out.selected_templates
                self._feedback.selected_class_scores = [c["score"] for c in out.classes if c["selected"]]
                self.store.set_meta("pick_round", self._feedback.pick_round)
                self.store.set_meta("last_class2d_particles", self._last_class2d_particles)
                self.store.set_meta("last_class2d_movies", self._last_class2d_movies)

            self.store.log_event(
                "class2d",
                f"Completed Class2D Round {round_num}: selected {out.num_selected_classes}/{len(out.classes)} "
                f"classes (mean score {out.mean_selected_score:.2f}); advancing picker to Round {round_num + 1}",
            )
        except Exception as exc:
            self.store.log_event("class2d", f"Class2D round failed: {exc}", level="error")
        finally:
            with self._lock:
                self._class2d_running = False

    # ---- Worker loops ----

    def _watch_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._pause_event.is_set():
                try:
                    ready = self.watcher.poll()
                    for mid, path, size, mtime in ready:
                        if self.store.register_movie(mid, path, size, mtime):
                            self._mc_queue.put((mid, path))
                            self.store.log_event("watch", f"Queued stable movie: {mid}")
                except Exception as exc:
                    self.store.log_event("watch", f"Watcher error: {exc}", level="error")
                try:
                    self.store.write_json_snapshot(self.status_snapshot())
                except Exception:
                    pass
            self._stop_event.wait(self.config.poll_interval_s)

    def _motioncorr_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                self._stop_event.wait(0.2)
                continue
            try:
                mid, path = self._mc_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                out = self._run_motioncorr_step(mid, path)
                self._ctf_queue.put((mid, out.micrograph_path, out.total_motion_a))
            except Exception as exc:
                self.store.update_movie(mid, status="failed", error=f"motioncorr: {exc}")
                self.store.log_event("motioncorr", f"Failed {mid}: {exc}", level="error")
            finally:
                self._mc_queue.task_done()

    def _ctf_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                self._stop_event.wait(0.2)
                continue
            try:
                mid, mic_path, total_motion_a = self._ctf_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                out = self._run_ctf_step(mid, mic_path, total_motion_a)
                if out.qc_pass:
                    self._pick_queue.put((mid, mic_path))
                else:
                    self.store.update_movie(mid, status="done")
                    self.store.log_event("ctf", f"QC rejected {mid}: {', '.join(out.qc_reasons)}", level="warn")
            except Exception as exc:
                self.store.update_movie(mid, status="failed", error=f"ctf: {exc}")
                self.store.log_event("ctf", f"Failed {mid}: {exc}", level="error")
            finally:
                self._ctf_queue.task_done()

    def _pick_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                self._stop_event.wait(0.2)
                continue
            try:
                mid, mic_path = self._pick_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self._run_pick_step(mid, mic_path)
                self._maybe_schedule_class2d()
            except Exception as exc:
                self.store.update_movie(mid, status="failed", error=f"pick: {exc}")
                self.store.log_event("pick", f"Failed {mid}: {exc}", level="error")
            finally:
                self._pick_queue.task_done()

    def _class2d_loop(self) -> None:
        while not self._stop_event.is_set():
            triggered = self._class2d_trigger.wait(timeout=0.5)
            if self._stop_event.is_set():
                break
            if not triggered or self._pause_event.is_set():
                continue
            self._class2d_trigger.clear()
            self._execute_class2d_round()

    # ---- Live API / Dashboard snapshots ----

    def _compute_throughput(self) -> dict[str, float]:
        now = time.monotonic()
        with self._lock:
            recent = [(t, p) for (t, p) in self._completion_times if now - t <= 300.0]
        stats = self.store.summary_stats()
        elapsed_h = max(1e-6, (now - self._started_mono) / 3600.0)
        session_movies_hr = round(stats["done_movies"] / elapsed_h, 1) if stats["done_movies"] else 0.0
        session_particles_hr = round(stats["total_particles"] / elapsed_h, 1) if stats["total_particles"] else 0.0
        if len(recent) >= 2:
            span_h = max(1e-6, (recent[-1][0] - recent[0][0]) / 3600.0)
            rolling_movies_hr = round((len(recent) - 1) / span_h, 1)
            rolling_particles_hr = round(sum(p for _, p in recent[1:]) / span_h, 1)
        else:
            rolling_movies_hr = session_movies_hr
            rolling_particles_hr = session_particles_hr
        return {
            "movies_per_hour": rolling_movies_hr,
            "particles_per_hour": rolling_particles_hr,
            "session_movies_per_hour": session_movies_hr,
            "session_particles_per_hour": session_particles_hr,
        }

    def class_gallery(self) -> dict[str, Any]:
        """Return latest 2D class averages with base64 PNG thumbnails and ClassRanker scores."""
        latest = self.store.latest_class2d_round()
        if not latest or not latest.get("classes"):
            return {"round_num": 0, "status": "pending", "classes": []}
        round_num = int(latest["round_num"])
        mrcs_path = latest.get("mrcs_path")
        with self._lock:
            if round_num != self._gallery_cache_round:
                self._gallery_cache_urls = render_mrcs_gallery(mrcs_path) if mrcs_path else []
                self._gallery_cache_round = round_num
            urls = list(self._gallery_cache_urls)

        items: list[dict[str, Any]] = []
        for cls in latest["classes"]:
            idx = int(cls["class_id"]) - 1
            items.append(
                {
                    **cls,
                    "image_data_url": urls[idx] if 0 <= idx < len(urls) else None,
                }
            )
        return {
            "round_num": round_num,
            "status": latest["status"],
            "num_classes": latest["num_classes"],
            "num_selected_classes": latest["num_selected_classes"],
            "num_selected_particles": latest["num_selected_particles"],
            "mean_selected_score": latest["mean_selected_score"],
            "elapsed_s": latest["elapsed_s"],
            "classes": items,
        }

    def status_snapshot(self) -> dict[str, Any]:
        """Full live QC snapshot for ``GET /api/status``, SSE, and ``live_state.json``."""
        stats = self.store.summary_stats()
        movies = self.store.list_movies(limit=200)
        done_movies = [m for m in movies if m["status"] == "done"]
        motions = [m["total_motion_a"] for m in done_movies if m.get("total_motion_a") is not None]
        defocus_um = [
            round(0.5 * (m["defocus_u_a"] + m["defocus_v_a"]) / 10000.0, 3)
            for m in done_movies
            if m.get("defocus_u_a") is not None and m.get("defocus_v_a") is not None
        ]
        ctf_res = [m["ctf_max_res_a"] for m in done_movies if m.get("ctf_max_res_a") is not None]
        ice_scores = [m["ice_score"] for m in done_movies if m.get("ice_score") is not None]
        astigmatism = [m["astigmatism_a"] for m in done_movies if m.get("astigmatism_a") is not None]
        latest_drift = next(
            (
                {"movie_id": m["movie_id"], "trajectory": m["drift_trajectory"]}
                for m in done_movies
                if m.get("drift_trajectory")
            ),
            None,
        )
        rounds = self.store.list_class2d_rounds()
        return {
            "session": {
                "watch_dir": str(self.config.watch_dir),
                "out_dir": str(self.config.out_dir),
                "pixel_size": self.config.pixel_size,
                "voltage_kv": self.config.voltage_kv,
                "cs_mm": self.config.cs_mm,
                "dose_e_per_a2": self.config.dose_e_per_a2,
                "stable_seconds": self.config.stable_seconds,
                "rank_threshold": self.config.rank_threshold,
                "paused": self.is_paused,
                "small_particle": self.config.small_particle,
                "denoise": self.config.denoise,
                "pick_round": self._feedback.pick_round,
                "refined_threshold": self._feedback.refined_threshold,
                "started_at": self._started_at,
                "uptime_s": round(time.monotonic() - self._started_mono, 1),
            },
            "throughput": self._compute_throughput(),
            "queues": {
                "pending_stability": self.watcher.pending_stability_count,
                "motioncorr": self._mc_queue.qsize(),
                "ctf": self._ctf_queue.qsize(),
                "pick": self._pick_queue.qsize(),
                "class2d_running": self._class2d_running,
            },
            "stats": stats,
            "qc_distributions": {
                "total_motion_a": motions[:100],
                "defocus_um": defocus_um[:100],
                "ctf_res_a": ctf_res[:100],
                "ice_score": ice_scores[:100],
                "astigmatism_a": astigmatism[:100],
                "latest_drift": latest_drift,
                "criteria": self.config.qc.to_dict(),
            },
            "class2d_rounds": [
                {
                    "round_num": r["round_num"],
                    "status": r["status"],
                    "trigger_movies": r["trigger_movies"],
                    "trigger_particles": r["trigger_particles"],
                    "num_classes": r["num_classes"],
                    "num_selected_classes": r["num_selected_classes"],
                    "num_selected_particles": r["num_selected_particles"],
                    "mean_selected_score": r["mean_selected_score"],
                    "elapsed_s": r["elapsed_s"],
                }
                for r in rounds
            ],
            "hardware": self.scheduler.snapshot(),
            "events": self.store.get_events(limit=30),
        }
