"""Microscope-side on-the-fly streaming pipeline and live QC web dashboard (``tt-cryo live``)."""

from __future__ import annotations

import json
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tt_cryo.ax import EXIT_OK, EXIT_RUNTIME, EXIT_USAGE, emit_output
from tt_cryo.live.config import (
    SUPPORTED_MOVIE_EXTENSIONS,
    DeviceScheduler,
    LaneAssignment,
    LiveConfig,
    QCCriteria,
    build_lane_assignment,
    evaluate_movie_qc,
    parse_devices_arg,
)
from tt_cryo.live.export import export_star_files
from tt_cryo.live.pipeline import LiveSession
from tt_cryo.live.render import (
    encode_grayscale_png,
    image_to_data_url,
    read_pick_coords,
    render_fft_power_spectrum_png,
    render_micrograph_png,
    render_mrcs_gallery,
)
from tt_cryo.live.server import LiveDashboardServer
from tt_cryo.live.stages import FeedbackContext, LiveStageExecutor, estimate_ctf_numpy
from tt_cryo.live.state import LiveStateStore
from tt_cryo.live.watcher import StableFileWatcher

__all__ = [
    "SUPPORTED_MOVIE_EXTENSIONS",
    "DeviceScheduler",
    "FeedbackContext",
    "LaneAssignment",
    "LiveConfig",
    "LiveDashboardServer",
    "LiveSession",
    "LiveStageExecutor",
    "LiveStateStore",
    "QCCriteria",
    "StableFileWatcher",
    "build_lane_assignment",
    "encode_grayscale_png",
    "estimate_ctf_numpy",
    "evaluate_movie_qc",
    "export_star_files",
    "image_to_data_url",
    "parse_devices_arg",
    "read_pick_coords",
    "render_fft_power_spectrum_png",
    "render_micrograph_png",
    "render_mrcs_gallery",
    "run_live_cli",
]


def _http_request(url: str, *, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _emit(
    payload: dict[str, Any],
    as_json: bool,
    lines: list[str],
    *,
    exit_code: int = EXIT_OK,
    args: Any = None,
) -> None:
    emit_output("live", payload, as_json=as_json, text_lines=lines, exit_code=exit_code, args=args)


def run_live_cli(args: Any) -> int:
    """CLI handler for ``tt-cryo live`` (start / status / pause / resume / export-star)."""
    action = getattr(args, "live_action", None) or "start"
    as_json = bool(getattr(args, "json", False))
    base_url = getattr(args, "url", None) or f"http://{args.host}:{args.port}"

    if action == "status":
        # Prefer live HTTP endpoint, fall back to live_state.json in --out
        try:
            snap = _http_request(f"{base_url}/api/status")
            st = snap.get("stats", {})
            tp = snap.get("throughput", {})
            lines = [
                f"tt-cryo live status ({base_url})",
                f"  movies:     {st.get('done_movies', 0)} done / {st.get('total_movies', 0)} total "
                f"(QC pass {st.get('qc_pass_rate_pct', 100.0)}%)",
                f"  throughput: {tp.get('movies_per_hour', 0.0)} movies/hr, "
                f"{tp.get('particles_per_hour', 0.0)} particles/hr",
                f"  pick round: {snap.get('session', {}).get('pick_round', 1)} "
                f"(paused={snap.get('session', {}).get('paused', False)})",
            ]
            _emit(snap, as_json, lines, exit_code=EXIT_OK, args=args)
            return EXIT_OK
        except (urllib.error.URLError, OSError):
            if args.out:
                json_path = Path(args.out) / "live_state.json"
                if json_path.is_file():
                    snap = json.loads(json_path.read_text(encoding="utf-8"))
                    _emit(snap, as_json, [f"Loaded offline snapshot from {json_path}"], exit_code=EXIT_OK, args=args)
                    return EXIT_OK
            err = f"No live session reachable at {base_url} (and no live_state.json in --out)."
            _emit({"status": "error", "error": err}, as_json, [f"error: {err}"], exit_code=EXIT_RUNTIME, args=args)
            return EXIT_RUNTIME

    if action in ("pause", "resume"):
        try:
            res = _http_request(f"{base_url}/api/control", method="POST", payload={"action": action})
            _emit(res, as_json, [f"tt-cryo live {action}: ok ({base_url})"], exit_code=EXIT_OK, args=args)
            return EXIT_OK
        except (urllib.error.URLError, OSError) as exc:
            err = f"Failed to reach live session at {base_url}: {exc}"
            _emit({"status": "error", "error": err}, as_json, [f"error: {err}"], exit_code=EXIT_RUNTIME, args=args)
            return EXIT_RUNTIME

    if action == "export-star":
        try:
            res = _http_request(f"{base_url}/api/export-star", method="POST", payload={})
            _emit(
                res,
                as_json,
                [
                    f"Exported RELION STAR files to {res['export_dir']}",
                    f"  micrographs: {res['micrographs_ctf_star']} ({res['num_micrographs']})",
                    f"  particles:   {res['particles_star']} ({res['num_particles']})",
                    f"  classes:     {res['selected_classes_star']} ({res['num_selected_classes']})",
                ],
                exit_code=EXIT_OK,
                args=args,
            )
            return EXIT_OK
        except (urllib.error.URLError, OSError):
            if not args.out:
                err = f"Live server unreachable at {base_url}; pass --out DIR to export offline."
                _emit({"status": "error", "error": err}, as_json, [f"error: {err}"], exit_code=EXIT_RUNTIME, args=args)
                return EXIT_RUNTIME
            store = LiveStateStore(args.out)
            try:
                cfg_meta = store.get_meta("config") or {}
                cfg = LiveConfig(
                    watch_dir=Path(cfg_meta.get("watch_dir", args.watch or args.out)),
                    out_dir=Path(args.out),
                    pixel_size=float(cfg_meta.get("pixel_size", args.pixel_size or 1.0)),
                    voltage_kv=float(cfg_meta.get("voltage_kv", args.voltage)),
                    cs_mm=float(cfg_meta.get("cs_mm", args.cs)),
                    dose_e_per_a2=float(cfg_meta.get("dose_e_per_a2", args.dose)),
                )
                res = export_star_files(store, cfg)
            finally:
                store.close()
            _emit(
                {"status": "ok", **res},
                as_json,
                [f"Exported RELION STAR files offline to {res['export_dir']}"],
                exit_code=EXIT_OK,
                args=args,
            )
            return EXIT_OK

    # action == "start"
    if not args.watch or not args.out:
        err = "--watch and --out are required to start `tt-cryo live`."
        _emit({"status": "error", "error": err}, as_json, [f"error: {err}"], exit_code=EXIT_USAGE, args=args)
        return EXIT_USAGE

    devices = parse_devices_arg(args.devices)
    config = LiveConfig(
        watch_dir=Path(args.watch),
        out_dir=Path(args.out),
        pixel_size=float(args.pixel_size),
        voltage_kv=float(args.voltage),
        cs_mm=float(args.cs),
        dose_e_per_a2=float(args.dose),
        devices=devices,
        host=args.host,
        port=int(args.port),
        small_particle=bool(args.small_particle),
        denoise=bool(args.denoise or args.small_particle),
        box_size=int(args.box_size),
        particle_diameter_a=float(args.particle_diameter),
        class2d_min_particles=int(args.class2d_min_particles),
        class2d_interval_particles=int(args.class2d_interval_particles),
        rank_threshold=float(args.rank_threshold),
        poll_interval_s=float(args.poll_interval),
        stable_seconds=float(args.stable_seconds),
        backend=str(args.backend),
        gain_path=getattr(args, "gain", None),
        rot_gain=int(getattr(args, "rot_gain", 0) or 0),
        flip_gain=int(getattr(args, "flip_gain", 0) or 0),
        defect_file=getattr(args, "defect_file", None),
        fmint_path=getattr(args, "fmint", None),
        eer_grouping=getattr(args, "eer_grouping", None),
        eer_sampling=int(getattr(args, "eer_sampling", 1) or 1),
        dry_run=bool(args.dry_run),
    )
    plan = build_lane_assignment(devices)

    if args.dry_run:
        payload = {
            "status": "dry-run",
            "stage": "live",
            "config": config.to_dict(),
            "lanes": plan.to_dict(),
            "dashboard_url": f"http://{config.host}:{config.port}",
        }
        lines = [
            f"tt-cryo live (dry-run, mode={plan.mode})",
            f"  watch:      {config.watch_dir}",
            f"  out:        {config.out_dir}",
            f"  optics:     {config.pixel_size} A/px, {config.voltage_kv} kV, Cs={config.cs_mm} mm, dose={config.dose_e_per_a2} e/A2",
            f"  lanes:      MotionCorr={list(plan.motioncorr_chips)}, Neural={list(plan.neural_chips)}, Class2D={list(plan.class2d_chips)}",
            f"  preset:     {'<100 kDa denoise-assisted' if config.small_particle else 'standard'}",
            f"  dashboard:  http://{config.host}:{config.port}",
        ]
        _emit(payload, as_json, lines)
        return 0

    session = LiveSession(config)
    server = LiveDashboardServer(session, host=config.host, port=config.port)
    url = server.start()
    session.start()

    startup_payload = {
        "status": "running",
        "dashboard_url": url,
        "watch_dir": str(config.watch_dir),
        "out_dir": str(config.out_dir),
        "lanes": plan.to_dict(),
    }
    _emit(
        startup_payload,
        as_json,
        [
            f"tt-cryo live running (mode={plan.mode})",
            f"  dashboard: {url}",
            f"  watch:     {config.watch_dir}",
            f"  out:       {config.out_dir}",
            "  Press Ctrl-C to stop cleanly.",
        ],
    )

    stop_requested = False

    def _handle_sig(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    old_sigint = signal.signal(signal.SIGINT, _handle_sig)
    old_sigterm = signal.signal(signal.SIGTERM, _handle_sig)
    try:
        max_seconds = getattr(args, "max_seconds", None)
        deadline = (time.monotonic() + float(max_seconds)) if max_seconds is not None else None
        while not stop_requested:
            if deadline is not None and time.monotonic() >= deadline:
                break
            time.sleep(0.25)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        server.stop()
        session.stop()

    return 0
