"""Unified Agent Experience (AX) contract for tt-microscopy.

Provides:
- Deterministic exit codes (0, 2, 3, 4, 5, 6) and exception classification.
- Uniform JSON envelope preserving backward-compatible top-level keys.
- Structured argparse error handling so --json never emits raw tracebacks.
- Self-describing CLI schema introspection (`tt-microscopy schema` / `--help-json`).
- Machine-readable QC verdicts (`evaluate_qc`) and copy-pasteable `next_actions`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

_JSON_STREAM: Any = None


def redirect_c_stdout_to_stderr_for_json() -> None:
    """Route OS fd 1 (C/C++ stdout, including UMD/tt-metal logs) to stderr for --json mode.

    Leaves sys.stdout untouched when stdout is already captured in-memory
    (such as pytest capsys or io.StringIO). Keeps fd 1 redirected through
    process exit so C++ static destructors at atexit cannot corrupt JSON stdout.
    """
    global _JSON_STREAM
    if _JSON_STREAM is not None:
        return
    if sys.stdout is not sys.__stdout__:
        return
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        return
    if stdout_fd != 1:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fd = os.dup(stdout_fd)
    os.dup2(stderr_fd, stdout_fd)
    _JSON_STREAM = os.fdopen(saved_fd, "w", encoding="utf-8", buffering=1)

from tt_microscopy import __version__

AX_SCHEMA_VERSION = "1.0"

# Deterministic exit codes
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PREFLIGHT = 3
EXIT_HARDWARE = 4
EXIT_QC_FAILED = 5
EXIT_RUNTIME = 6

EXIT_CODES: dict[int, dict[str, str]] = {
    EXIT_OK: {
        "name": "OK",
        "description": "Success.",
    },
    EXIT_USAGE: {
        "name": "USAGE_ERROR",
        "description": "Usage, argument, preset, or input validation error.",
    },
    EXIT_PREFLIGHT: {
        "name": "PREFLIGHT_ERROR",
        "description": "Preflight check failed or required dependency/binary is missing.",
    },
    EXIT_HARDWARE: {
        "name": "HARDWARE_ERROR",
        "description": "Tenstorrent device error or AICLK throttling fault.",
    },
    EXIT_QC_FAILED: {
        "name": "QC_FAILED",
        "description": "QC or numerical parity gate failed.",
    },
    EXIT_RUNTIME: {
        "name": "RUNTIME_ERROR",
        "description": "Runtime or stage execution error.",
    },
}

ENVELOPE_SCHEMA: dict[str, str] = {
    "ok": "boolean: true when exit_code == 0, false otherwise.",
    "schema_version": "string: AX envelope schema version (currently '1.0').",
    "command": "string or list[str]: subcommand name, or resolved subprocess argv list for subprocess-wrapping stages.",
    "subcommand": "string: canonical CLI subcommand name (always a string).",
    "exit_code": "integer: deterministic exit code (0, 2, 3, 4, 5, or 6).",
    "data": "object: structured command-specific payload.",
    "qc_verdict": "object: {status: pass|warn|fail, summary: str, checks: list, metrics: object}.",
    "next_actions": "list[object]: copy-pasteable [{description: str, command: str}] follow-up steps.",
    "warnings": "list[string]: non-fatal warnings collected during execution.",
    "error": "string or null: actionable error message when ok is false, else null.",
    "remediation": "string or null: concrete recovery step when ok is false, else null.",
}

# Stage I/O and hardware contracts (includes forward-compatible hooks for polish and ctf-refine)
STAGE_CONTRACTS: dict[str, dict[str, Any]] = {
    "info": {
        "category": "discovery",
        "hardware": "cpu",
        "inputs": [],
        "outputs": [],
        "supports_dry_run": False,
        "supports_json": True,
        "aiclk_required_mhz": None,
        "summary": "Show package version, paths, presets, pipeline stages, and verified headline benchmarks.",
    },
    "doctor": {
        "category": "discovery",
        "hardware": "cpu",
        "inputs": [],
        "outputs": [],
        "supports_dry_run": False,
        "supports_json": True,
        "aiclk_required_mhz": None,
        "summary": "Host-only preflight reading /dev/tenstorrent/* and sysfs tt_aiclk without opening any card.",
    },
    "schema": {
        "category": "discovery",
        "hardware": "cpu",
        "inputs": [],
        "outputs": [],
        "supports_dry_run": False,
        "supports_json": True,
        "aiclk_required_mhz": None,
        "summary": "Emit machine-readable CLI schema, options, I/O contracts, exit codes, and envelope spec.",
    },
    "build-relion": {
        "category": "setup",
        "hardware": "cpu",
        "inputs": ["git repo (optional --src)"],
        "outputs": ["build/bin/relion_refine", "build/bin/relion_refine_mpi"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": None,
        "summary": "Clone, patch, and build RELION 5 with the Tenstorrent src/acc/tt backend or CPU speed fixes.",
    },
    "motioncorr": {
        "category": "preprocess",
        "hardware": "blackhole_or_cpu",
        "inputs": ["movies.mrc", "movies.star", "directory of .mrc"],
        "outputs": ["corrected_micrographs.star", "*_aligned.mrc"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "Patch-based movie motion correction and dose weighting on Blackhole or CPU.",
    },
    "preprocess": {
        "category": "preprocess",
        "hardware": "cpu",
        "inputs": ["movies.star", "micrographs.star", "coordinates.star"],
        "outputs": ["corrected_micrographs.star", "micrographs_ctf.star", "particles.star"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": None,
        "summary": "Host-CPU preprocessing wrappers for MotionCorr, CTFFIND5/4, and particle extraction.",
    },
    "denoise": {
        "category": "neural",
        "hardware": "blackhole_or_cpu",
        "inputs": ["micrographs.star", "micrograph.mrc", "directory of .mrc"],
        "outputs": ["*_denoised.mrc"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "Topaz-Denoise 2D U-Net micrograph denoising on Blackhole (ttnn) or CPU (torch).",
    },
    "pick": {
        "category": "neural",
        "hardware": "blackhole_or_cpu",
        "inputs": ["micrographs.star", "micrograph.mrc", "directory of .mrc"],
        "outputs": ["*_topaz.star"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "Topaz ResNet8 particle picking on Blackhole (ttnn) or CPU (torch).",
    },
    "rank": {
        "category": "neural",
        "hardware": "blackhole_or_cpu",
        "inputs": ["optimiser.star", "model.star", "Class2D directory"],
        "outputs": ["rank_model.star", "class_averages.star", "particles.star"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION ClassRanker 2D class scoring and automated particle selection on Blackhole.",
    },
    "blush": {
        "category": "neural",
        "hardware": "blackhole_or_cpu",
        "inputs": ["half_map.mrc", "external_reconstruct.star"],
        "outputs": ["denoised_map.mrc"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "Blush 3D U-Net map regularization on Blackhole (ttnn) or CPU (torch).",
    },
    "classify2d": {
        "category": "relion",
        "hardware": "blackhole_or_cpu",
        "inputs": ["particles.star"],
        "outputs": ["run_it*_model.star", "run_it*_data.star", "run_it*_classes.mrcs"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION-5 2D classification (EM or VDAM) via src/acc/tt.",
    },
    "init-model": {
        "category": "relion",
        "hardware": "blackhole_or_cpu",
        "inputs": ["particles.star"],
        "outputs": ["run_class001.mrc", "run_data.star"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION-5 ab-initio 3D InitialModel via src/acc/tt.",
    },
    "classify3d": {
        "category": "relion",
        "hardware": "blackhole_or_cpu",
        "inputs": ["particles.star", "ref.mrc"],
        "outputs": ["run_data.star", "run_class*.mrc"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION-5 3D classification via src/acc/tt.",
    },
    "refine": {
        "category": "relion",
        "hardware": "blackhole_or_cpu",
        "inputs": ["particles.star", "ref.mrc"],
        "outputs": ["run_data.star", "run_half1_class001_unfil.mrc", "run_half2_class001_unfil.mrc"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION-5 gold-standard 3D auto-refinement on Blackhole with optional Blush hook.",
    },
    "live": {
        "category": "live",
        "hardware": "blackhole_or_cpu",
        "inputs": ["watch directory of .eer/.tif/.mrc movies"],
        "outputs": ["live_state.json", "micrographs_ctf.star", "particles.star", "selected_classes.star"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "Microscope-side streaming pipeline and local HTTP/SSE QC dashboard.",
    },
    "run": {
        "category": "pipeline",
        "hardware": "blackhole_or_cpu",
        "inputs": ["movies.star", "micrographs.star", "particles.star"],
        "outputs": ["per-stage directories with .tt_microscopy_receipt.json"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "STAR-native end-to-end cryo-EM pipeline runner with idempotent receipt-based resume.",
    },
    "polish": {
        "category": "relion",
        "hardware": "blackhole_or_cpu",
        "inputs": ["particles.star", "corrected_micrographs.star", "postprocess.star"],
        "outputs": ["shiny.star", "shiny/*.mrcs"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION-5 Bayesian Polishing (relion_motion_refine) accelerated on Blackhole.",
    },
    "ctf-refine": {
        "category": "relion",
        "hardware": "blackhole_or_cpu",
        "inputs": ["particles.star", "postprocess.star"],
        "outputs": ["particles_ctf_refine.star"],
        "supports_dry_run": True,
        "supports_json": True,
        "aiclk_required_mhz": 1200,
        "summary": "RELION-5 CTF Refinement (relion_ctf_refine) accelerated on Blackhole.",
    },
}


class AXParseError(Exception):
    """Raised by AXArgumentParser instead of calling sys.exit directly."""

    def __init__(self, message: str, *, command: str = "cli") -> None:
        super().__init__(message)
        self.message = message
        self.command = command


class AXArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass that raises AXParseError for clean JSON error envelopes."""

    def error(self, message: str) -> None:  # type: ignore[override]
        # prog is e.g. "tt-microscopy pick" or "tt-microscopy"
        parts = self.prog.split()
        cmd = parts[-1] if len(parts) > 1 else "cli"
        raise AXParseError(message, command=cmd)


def wants_json(argv: list[str] | None) -> bool:
    """Return True if --json or --help-json appears in argv before `--`."""
    if not argv:
        return False
    for tok in argv:
        if tok == "--":
            break
        if tok in ("--json", "--help-json"):
            return True
    return False


def detect_subcommand(argv: list[str] | None, known_commands: set[str] | None = None) -> str:
    """Best-effort detection of the subcommand from raw argv before parsing."""
    if not argv:
        return "cli"
    for tok in argv:
        if tok == "--":
            break
        if tok.startswith("-"):
            continue
        if known_commands is None or tok in known_commands:
            return tok
        return tok
    return "cli"


def classify_exception(exc: BaseException) -> int:
    """Map an exception to a deterministic AX exit code."""
    if isinstance(exc, (AXParseError, ValueError, FileNotFoundError, IsADirectoryError, NotADirectoryError)):
        return EXIT_USAGE
    if isinstance(exc, (ModuleNotFoundError, ImportError)):
        return EXIT_PREFLIGHT
    msg = str(exc).lower()
    hw_cues = (
        "tenstorrent",
        "/dev/tenstorrent",
        "aiclk",
        "tt_metal",
        "ttnn",
        "blackhole",
        "device hung",
        "arc",
        "noc",
    )
    if any(cue in msg for cue in hw_cues):
        return EXIT_HARDWARE
    if "not found" in msg and ("binary" in msg or "executable" in msg or "mpirun" in msg or "relion" in msg):
        return EXIT_PREFLIGHT
    return EXIT_RUNTIME


def _extract_aiclk_mhz(payload: dict[str, Any]) -> float | None:
    """Extract a representative AICLK reading in MHz from a command payload if present."""
    for key in ("aiclk_mhz_median", "aiclk_mhz"):
        val = payload.get(key)
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, dict):
            for subkey in ("median", "min", "mean"):
                if isinstance(val.get(subkey), (int, float)):
                    return float(val[subkey])
    return None


def evaluate_qc(
    command: str,
    payload: dict[str, Any],
    *,
    exit_code: int = EXIT_OK,
) -> dict[str, Any]:
    """Produce a machine-readable QC verdict for any command or live snapshot."""
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    if exit_code != EXIT_OK or payload.get("status") == "error":
        err_msg = str(payload.get("error") or f"{command} failed with exit code {exit_code}")
        return {
            "status": "fail",
            "summary": err_msg,
            "checks": [{"name": "execution", "status": "fail", "detail": err_msg}],
            "metrics": {"exit_code": int(exit_code)},
        }

    if payload.get("status") == "dry-run":
        return {
            "status": "pass",
            "summary": f"Dry-run plan validated for {command}.",
            "checks": [{"name": "dry_run_plan", "status": "pass", "detail": "No side effects executed."}],
            "metrics": {"dry_run": True},
        }

    if command == "doctor":
        raw_checks = payload.get("checks", [])
        devices = payload.get("devices", [])
        n_ok = sum(1 for c in raw_checks if c.get("status") == "ok")
        n_warn = sum(1 for c in raw_checks if c.get("status") == "warn")
        n_err = sum(1 for c in raw_checks if c.get("status") == "error")
        metrics.update(
            {
                "checks_ok": n_ok,
                "checks_warn": n_warn,
                "checks_error": n_err,
                "device_count": len(devices),
            }
        )
        for c in raw_checks:
            st = {"ok": "pass", "warn": "warn", "error": "fail"}.get(c.get("status", "ok"), "warn")
            checks.append({"name": c.get("name", "check"), "status": st, "detail": c.get("detail", "")})

        clocks = [d["aiclk_mhz"] for d in devices if isinstance(d, dict) and d.get("aiclk_mhz") is not None]
        if clocks:
            min_clk = min(clocks)
            metrics["aiclk_min_mhz"] = min_clk
            metrics["aiclk_max_mhz"] = max(clocks)
            if min_clk < 1200:
                checks.append(
                    {
                        "name": "aiclk_discipline",
                        "status": "warn",
                        "detail": f"Device clock {min_clk} MHz is below 1200 MHz (idle or throttled).",
                    }
                )
        if n_err > 0:
            status = "fail"
            summary = f"Preflight failed: {n_err} error(s), {n_warn} warning(s)."
        elif n_warn > 0 or any(c["status"] == "warn" for c in checks):
            status = "warn"
            summary = f"Preflight ready with warnings: {n_ok} ok, {n_warn} warning(s), {len(devices)} device(s)."
        else:
            status = "pass"
            summary = f"Preflight passed: all {n_ok} checks ok, {len(devices)} device(s)."
        return {"status": status, "summary": summary, "checks": checks, "metrics": metrics}

    if command == "live" and isinstance(payload.get("stats"), dict):
        stats = payload["stats"]
        qc_dist = payload.get("qc_distributions", {})
        criteria = qc_dist.get("criteria", {}) if isinstance(qc_dist, dict) else {}
        session_info = payload.get("session", {}) if isinstance(payload.get("session"), dict) else {}
        rounds = payload.get("class2d_rounds", []) if isinstance(payload.get("class2d_rounds"), list) else []

        total_movies = int(stats.get("total_movies", 0))
        done_movies = int(stats.get("done_movies", 0))
        failed_movies = int(stats.get("failed_movies", 0))
        qc_pass_rate = float(stats.get("qc_pass_rate_pct", 100.0))
        qc_particles = int(stats.get("qc_particles", 0))

        metrics.update(
            {
                "total_movies": total_movies,
                "done_movies": done_movies,
                "failed_movies": failed_movies,
                "qc_pass_rate_pct": qc_pass_rate,
                "qc_particles": qc_particles,
                "class2d_rounds": len(rounds),
                "paused": bool(session_info.get("paused", False)),
            }
        )

        if done_movies == 0 and failed_movies == 0:
            checks.append(
                {
                    "name": "session_activity",
                    "status": "pass",
                    "detail": "Waiting for incoming movies.",
                }
            )
            return {
                "status": "pass",
                "summary": "Live session healthy (waiting for movies).",
                "checks": checks,
                "metrics": metrics,
            }

        # QC pass rate check
        if qc_pass_rate >= 70.0:
            checks.append({"name": "qc_pass_rate", "status": "pass", "detail": f"{qc_pass_rate:.1f}% pass rate."})
        elif qc_pass_rate >= 40.0:
            checks.append({"name": "qc_pass_rate", "status": "warn", "detail": f"Moderate QC pass rate ({qc_pass_rate:.1f}%)."})
        else:
            checks.append({"name": "qc_pass_rate", "status": "fail", "detail": f"Low QC pass rate ({qc_pass_rate:.1f}%)."})

        # Failure rate check
        fail_ratio = failed_movies / max(total_movies, 1)
        if failed_movies == 0:
            checks.append({"name": "failed_movies", "status": "pass", "detail": "0 failed movies."})
        elif fail_ratio < 0.10:
            checks.append({"name": "failed_movies", "status": "warn", "detail": f"{failed_movies}/{total_movies} movies failed."})
        else:
            checks.append({"name": "failed_movies", "status": "fail", "detail": f"High movie failure rate: {failed_movies}/{total_movies}."})

        # CTF resolution check if data available
        ctf_vals = qc_dist.get("ctf_res_a", []) if isinstance(qc_dist, dict) else []
        if ctf_vals:
            avg_ctf = round(sum(ctf_vals) / len(ctf_vals), 2)
            raw_max_ctf = criteria.get("max_ctf_res_a")
            max_ctf = float(raw_max_ctf) if raw_max_ctf is not None else 8.0
            metrics["mean_ctf_res_a"] = avg_ctf
            checks.append(
                {
                    "name": "ctf_resolution",
                    "status": "pass" if avg_ctf <= max_ctf else "warn",
                    "detail": f"Mean CTF max resolution {avg_ctf:.2f} A (limit {max_ctf:.1f} A).",
                }
            )

        # Hardware AICLK check (if chips are present)
        hw = payload.get("hardware", {})
        chips = hw.get("chips", []) if isinstance(hw, dict) else []
        chip_clocks = [
            (c.get("chip"), float(c["aiclk_mhz"]))
            for c in chips
            if isinstance(c, dict) and c.get("present") and c.get("aiclk_mhz") is not None
        ]
        if chip_clocks:
            min_chip, min_clk = min(chip_clocks, key=lambda item: item[1])
            metrics["min_aiclk_mhz"] = min_clk
            if min_clk < 1200.0:
                checks.append(
                    {
                        "name": "aiclk_discipline",
                        "status": "fail",
                        "detail": f"Chip {min_chip} AICLK {min_clk:.0f} MHz < 1200 MHz (throttled).",
                    }
                )
            elif min_clk < 1300.0:
                checks.append(
                    {
                        "name": "aiclk_discipline",
                        "status": "warn",
                        "detail": f"Chip {min_chip} AICLK {min_clk:.0f} MHz (below 1300 MHz target).",
                    }
                )
            else:
                checks.append(
                    {
                        "name": "aiclk_discipline",
                        "status": "pass",
                        "detail": f"All active chips >= 1300 MHz (min {min_clk:.0f} MHz).",
                    }
                )

        # Class2D selection check if rounds completed
        done_rounds = [r for r in rounds if r.get("status") == "done"]
        if done_rounds:
            last = done_rounds[-1]
            sel = int(last.get("num_selected_classes", 0))
            tot = int(last.get("num_classes", 0))
            metrics["latest_selected_classes"] = sel
            checks.append(
                {
                    "name": "class2d_selection",
                    "status": "pass" if sel > 0 else "warn",
                    "detail": f"Round {last.get('round_num')}: {sel}/{tot} classes selected.",
                }
            )

        if any(c["status"] == "fail" for c in checks):
            status = "fail"
            summary = f"Live QC failing: {done_movies} done, {failed_movies} failed, {qc_pass_rate:.1f}% QC pass."
        elif any(c["status"] == "warn" for c in checks):
            status = "warn"
            summary = f"Live QC warnings: {done_movies} done, {qc_particles} QC particles, {qc_pass_rate:.1f}% pass."
        else:
            status = "pass"
            summary = f"Live QC healthy: {done_movies} done, {qc_particles} QC particles, {qc_pass_rate:.1f}% pass."
        return {"status": status, "summary": summary, "checks": checks, "metrics": metrics}

    if command == "run" and isinstance(payload.get("results"), list):
        results = payload["results"]
        executed = [r["stage"] for r in results if r.get("status") == "ok"]
        skipped = [r["stage"] for r in results if r.get("status") == "skipped"]
        failed = [r["stage"] for r in results if r.get("status") == "error"]
        total_s = round(sum(float(r.get("elapsed_s", 0.0)) for r in results), 3)
        metrics.update(
            {
                "stages_total": len(results),
                "stages_executed": len(executed),
                "stages_skipped_resumed": len(skipped),
                "stages_failed": len(failed),
                "elapsed_s": total_s,
            }
        )
        checks.append(
            {
                "name": "pipeline_stages",
                "status": "fail" if failed else "pass",
                "detail": f"{len(executed)} executed, {len(skipped)} skipped_resumed, {len(failed)} failed.",
            }
        )
        return {
            "status": "fail" if failed else "pass",
            "summary": (
                f"Pipeline failed at {', '.join(failed)}."
                if failed
                else f"Pipeline completed ({len(executed)} executed, {len(skipped)} resumed) in {total_s:.2f}s."
            ),
            "checks": checks,
            "metrics": metrics,
        }

    # General stage checks: AICLK discipline + stage-specific metrics
    aiclk = _extract_aiclk_mhz(payload)
    if aiclk is not None:
        metrics["aiclk_mhz"] = aiclk
        if aiclk < 1200.0:
            checks.append(
                {
                    "name": "aiclk_discipline",
                    "status": "warn",
                    "detail": f"Measured AICLK {aiclk:.0f} MHz is below 1200 MHz (throttled).",
                }
            )
        else:
            checks.append(
                {
                    "name": "aiclk_discipline",
                    "status": "pass",
                    "detail": f"Measured AICLK {aiclk:.0f} MHz (>= 1200 MHz).",
                }
            )

    if command == "pick" and "total_particles" in payload:
        n_part = int(payload["total_particles"])
        metrics["total_particles"] = n_part
        checks.append(
            {
                "name": "particles_picked",
                "status": "pass" if n_part > 0 else "warn",
                "detail": f"Picked {n_part} particle(s)." if n_part > 0 else "0 particles picked; consider lowering --threshold.",
            }
        )
    elif command == "rank" and "num_selected" in payload:
        n_sel = int(payload["num_selected"])
        metrics["num_selected"] = n_sel
        checks.append(
            {
                "name": "classes_selected",
                "status": "pass" if n_sel > 0 else "warn",
                "detail": f"Selected {n_sel} class(es)." if n_sel > 0 else "0 classes selected; consider lowering --min-score.",
            }
        )
    elif command == "blush" and "blocks_run" in payload:
        metrics["blocks_run"] = int(payload["blocks_run"])
        checks.append({"name": "blush_blocks", "status": "pass", "detail": f"Processed {payload['blocks_run']} 3D blocks."})
    elif command == "motioncorr" and isinstance(payload.get("movies"), list):
        metrics["num_movies"] = len(payload["movies"])
        checks.append({"name": "movies_aligned", "status": "pass", "detail": f"Aligned {len(payload['movies'])} movie(s)."})

    if not checks:
        checks.append({"name": "execution", "status": "pass", "detail": f"{command} succeeded."})

    status = "warn" if any(c["status"] == "warn" for c in checks) else "pass"
    summary = (
        f"{command} completed with warnings."
        if status == "warn"
        else f"{command} completed successfully."
    )
    return {"status": status, "summary": summary, "checks": checks, "metrics": metrics}


def build_next_actions(
    command: str,
    payload: dict[str, Any],
    *,
    exit_code: int = EXIT_OK,
    args: Any = None,
) -> list[dict[str, str]]:
    """Return copy-pasteable follow-up CLI commands for humans and AI agents."""
    actions: list[dict[str, str]] = []

    if exit_code == EXIT_USAGE:
        target = command if command != "cli" else ""
        cmd_str = f"tt-microscopy schema {target} --json".strip() if target else "tt-microscopy schema --json"
        actions.append({"description": "Inspect valid flags, choices, and I/O contracts", "command": cmd_str})
        return actions

    if exit_code == EXIT_PREFLIGHT:
        actions.append({"description": "Run preflight diagnostics to inspect missing dependencies", "command": "tt-microscopy doctor --json"})
        err_l = str(payload.get("error", "")).lower()
        if "relion" in err_l or "build-relion" in err_l:
            actions.append(
                {
                    "description": "Preview patched RELION 5 build commands",
                    "command": "tt-microscopy build-relion --preset standard --out ./relion-build --dry-run --json",
                }
            )
        return actions

    if exit_code == EXIT_HARDWARE:
        actions.append({"description": "Check Tenstorrent device status and AICLK via sysfs", "command": "tt-microscopy doctor --json"})
        actions.append({"description": "Inspect Tenstorrent card health and clocks", "command": "tt-smi -s"})
        return actions

    if exit_code != EXIT_OK:
        if command == "run" and args is not None and getattr(args, "input", None) and getattr(args, "out", None):
            actions.append(
                {
                    "description": "Resume pipeline from the failed stage after fixing the cause",
                    "command": f"tt-microscopy run --i {args.input} --o {args.out} --resume --json",
                }
            )
        else:
            actions.append({"description": "Verify environment and dependencies", "command": "tt-microscopy doctor --json"})
        return actions

    # Success / dry-run guidance per subcommand
    if command == "info":
        actions.append({"description": "Run host and device preflight checks", "command": "tt-microscopy doctor --json"})
        actions.append({"description": "Inspect full machine-readable CLI schema", "command": "tt-microscopy schema --json"})
    elif command == "doctor":
        checks = payload.get("checks", [])
        by_name = {c.get("name"): c for c in checks if isinstance(c, dict)}
        if by_name.get("relion_refine_mpi", {}).get("status") != "ok":
            actions.append(
                {
                    "description": "Build patched RELION 5 for Tenstorrent",
                    "command": "tt-microscopy build-relion --preset standard --out ./relion-build --dry-run --json",
                }
            )
        devices = payload.get("devices", [])
        clocks = [d["aiclk_mhz"] for d in devices if isinstance(d, dict) and d.get("aiclk_mhz") is not None]
        if clocks and min(clocks) < 1200:
            actions.append({"description": "Verify active AICLK before timed benchmarks", "command": "tt-smi -s"})
        actions.append({"description": "Discover all subcommands and I/O contracts", "command": "tt-microscopy schema --json"})
    elif command == "schema":
        actions.append({"description": "Run preflight check before launching jobs", "command": "tt-microscopy doctor --json"})
    elif command == "build-relion":
        binary = payload.get("binary", "./relion-tt-build/build/bin/relion_refine_mpi")
        if payload.get("status") == "dry-run":
            preset = payload.get("preset", "standard")
            out_dir = payload.get("out", "./relion-tt-build")
            actions.append(
                {
                    "description": "Execute the RELION 5 build",
                    "command": f"tt-microscopy build-relion --preset {preset} --out {out_dir} --json",
                }
            )
        else:
            actions.append(
                {
                    "description": "Verify the newly built relion_refine_mpi binary",
                    "command": f"tt-microscopy doctor --relion-bin {binary} --json",
                }
            )
    elif command == "motioncorr":
        out_star = payload.get("output_star") or str(Path(str(getattr(args, "out", "MotionCorr/job001"))) / "corrected_micrographs.star")
        actions.append(
            {
                "description": "Estimate CTF on aligned micrographs",
                "command": f"tt-microscopy preprocess --stage ctf --i {out_star} --o CtfFind/job002 --dry-run --json",
            }
        )
    elif command == "preprocess":
        stage = getattr(args, "stage", None) or payload.get("stage")
        out_dir = str(getattr(args, "out", "out"))
        if stage == "motioncorr":
            actions.append(
                {
                    "description": "Run CTF estimation on corrected micrographs",
                    "command": f"tt-microscopy preprocess --stage ctf --i {out_dir}/corrected_micrographs.star --o CtfFind/job002 --dry-run --json",
                }
            )
        elif stage == "ctf":
            actions.append(
                {
                    "description": "Denoise micrographs with Topaz-Denoise on Blackhole",
                    "command": f"tt-microscopy denoise --micrographs {out_dir}/micrographs_ctf.star --out Denoise/job003 --chip 0 --dry-run --json",
                }
            )
        elif stage == "extract":
            actions.append(
                {
                    "description": "Run 2D classification on extracted particles",
                    "command": f"tt-microscopy classify2d --preset workstation --vdam --dry-run --json -- --i {out_dir}/particles.star --o Class2D/job006/run --K 50",
                }
            )
    elif command == "denoise":
        out_dir = payload.get("out") or payload.get("out_dir") or getattr(args, "out", "Denoise/job003")
        chip = payload.get("chip", getattr(args, "chip", 0))
        chip_arg = 0 if chip is None else chip
        actions.append(
            {
                "description": "Pick particles from denoised micrographs with Topaz",
                "command": f"tt-microscopy pick --micrographs {out_dir} --out Pick/job004 --chip {chip_arg} --dry-run --json",
            }
        )
    elif command == "pick":
        out_dir = payload.get("out") or getattr(args, "out", "Pick/job004")
        actions.append(
            {
                "description": "Extract picked particles into a RELION particle stack",
                "command": f"tt-microscopy preprocess --stage extract --i micrographs_ctf.star --coords {out_dir} --o Extract/job005 --dry-run --json",
            }
        )
    elif command == "classify2d":
        actions.append(
            {
                "description": "Rank and select 2D classes with ClassRanker on Blackhole",
                "command": "tt-microscopy rank --optimiser Class2D/job006 --out Select/job007 --min-score 0.5 --chip 0 --dry-run --json",
            }
        )
    elif command == "rank":
        particles = payload.get("particles_star") or f"{payload.get('out') or getattr(args, 'out', 'Select/job007')}/particles.star"
        actions.append(
            {
                "description": "Generate an ab-initio 3D InitialModel from selected particles",
                "command": f"tt-microscopy init-model --preset workstation --vdam --dry-run --json -- --i {particles} --o InitialModel/job008/run --denovo_3dref",
            }
        )
    elif command == "init-model":
        actions.append(
            {
                "description": "Run 3D classification using the initial model",
                "command": "tt-microscopy classify3d --preset workstation --dry-run --json -- --i Select/job007/particles.star --ref InitialModel/job008/run_class001.mrc --o Class3D/job009/run --K 3",
            }
        )
    elif command == "classify3d":
        actions.append(
            {
                "description": "Run gold-standard 3D auto-refinement with Blush regularization",
                "command": "tt-microscopy refine --preset workstation --ranks 3 --blush --dry-run --json -- --i Class3D/job009/run_data.star --ref Class3D/job009/run_class001.mrc --o Refine3D/job010/run --auto_refine --split_random_halves",
            }
        )
    elif command == "refine":
        actions.append(
            {
                "description": "Optionally run standalone Blush 3D U-Net regularization on half-maps",
                "command": "tt-microscopy blush --in-map Refine3D/job010/run_half1_class001_unfil.mrc --out-map Refine3D/job010/run_half1_blush.mrc --chip 0 --dry-run --json",
            }
        )
    elif command == "run":
        if payload.get("status") == "dry-run":
            inp = payload.get("input_star", "movies.star")
            out_dir = payload.get("out_dir", "pipeline_out")
            preset = payload.get("preset", "workstation")
            actions.append(
                {
                    "description": "Execute the planned pipeline with receipt-based resume enabled",
                    "command": f"tt-microscopy run --i {inp} --o {out_dir} --preset {preset} --resume --json",
                }
            )
    elif command == "live":
        url = payload.get("dashboard_url") or (
            getattr(args, "url", None) if args is not None else None
        ) or "http://127.0.0.1:8765"
        if payload.get("status") == "dry-run":
            cfg = payload.get("config", {})
            watch = cfg.get("watch_dir", "./movies")
            out_dir = cfg.get("out_dir", "./live_out")
            actions.append(
                {
                    "description": "Start the live streaming pipeline and QC dashboard",
                    "command": f"tt-microscopy live start --watch {watch} --out {out_dir} --json",
                }
            )
        elif isinstance(payload.get("session"), dict):
            if payload["session"].get("paused"):
                actions.append(
                    {
                        "description": "Resume paused live streaming session",
                        "command": f"tt-microscopy live resume --url {url} --json",
                    }
                )
            stats = payload.get("stats", {})
            if int(stats.get("qc_particles", 0)) > 0:
                actions.append(
                    {
                        "description": "Export QC-passing RELION STAR files from the live session",
                        "command": f"tt-microscopy live export-star --url {url} --json",
                    }
                )

    return actions


def collect_warnings(payload: dict[str, Any], qc_verdict: dict[str, Any]) -> list[str]:
    """Collect deduplicated human-readable warnings from payload and qc_verdict."""
    seen: set[str] = set()
    warnings: list[str] = []

    def _add(msg: str) -> None:
        text = msg.strip()
        if text and text not in seen:
            seen.add(text)
            warnings.append(text)

    for w in payload.get("warnings", []) or []:
        if isinstance(w, str):
            _add(w)
    for c in payload.get("checks", []) or []:
        if isinstance(c, dict) and c.get("status") == "warn":
            _add(f"{c.get('name', 'check')}: {c.get('detail', '')}")
    for c in qc_verdict.get("checks", []) or []:
        if isinstance(c, dict) and c.get("status") == "warn":
            _add(f"{c.get('name', 'qc')}: {c.get('detail', '')}")
    return warnings


def build_envelope(
    command: str,
    payload: dict[str, Any],
    *,
    exit_code: int = EXIT_OK,
    error: str | None = None,
    warnings: list[str] | None = None,
    qc_verdict: dict[str, Any] | None = None,
    next_actions: list[dict[str, str]] | None = None,
    args: Any = None,
) -> dict[str, Any]:
    """Wrap any command payload in the uniform AX JSON envelope.

    Preserves backward-compatible top-level keys from ``payload`` (including
    subprocess ``command: list[str]`` when present) while guaranteeing all
    standard AX top-level fields.
    """
    data_copy = dict(payload)
    err_str = error if error is not None else (
        str(data_copy["error"]) if data_copy.get("error") is not None else None
    )
    if exit_code != EXIT_OK and err_str is None:
        err_str = f"{command} exited with code {exit_code}"

    verdict = qc_verdict if qc_verdict is not None else evaluate_qc(command, data_copy, exit_code=exit_code)
    actions = (
        next_actions
        if next_actions is not None
        else build_next_actions(command, data_copy, exit_code=exit_code, args=args)
    )
    warn_list = warnings if warnings is not None else collect_warnings(data_copy, verdict)

    remediation: str | None = None
    if exit_code != EXIT_OK:
        if data_copy.get("remediation"):
            remediation = str(data_copy["remediation"])
        elif data_copy.get("fix"):
            remediation = str(data_copy["fix"])
        elif actions:
            first_act = actions[0]
            desc = first_act.get("description", "")
            cmd_s = first_act.get("command", "")
            remediation = f"{desc}: {cmd_s}" if (desc and cmd_s) else (cmd_s or desc)
        else:
            schema_cmd = f"tt-microscopy schema {command} --json" if command != "cli" else "tt-microscopy schema --json"
            remediation = f"Inspect valid flags and contracts with `{schema_cmd}`."

    # Preserve subprocess argv list in top-level "command" when payload already defines it as list
    top_command: Any = data_copy["command"] if isinstance(data_copy.get("command"), list) else command

    envelope: dict[str, Any] = {
        "ok": exit_code == EXIT_OK,
        "schema_version": AX_SCHEMA_VERSION,
        "command": top_command,
        "subcommand": command,
        "exit_code": int(exit_code),
        "data": data_copy,
        "qc_verdict": verdict,
        "next_actions": actions,
        "warnings": warn_list,
        "error": err_str,
        "remediation": remediation,
    }

    # Merge backward-compatible top-level payload keys without clobbering AX metadata
    reserved = {
        "ok",
        "schema_version",
        "command",
        "subcommand",
        "exit_code",
        "data",
        "qc_verdict",
        "next_actions",
        "warnings",
        "error",
        "remediation",
    }
    for key, value in data_copy.items():
        if key not in reserved:
            envelope[key] = value

    return envelope


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf/-Inf) to None for RFC-8259 JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if type(value).__module__.startswith("numpy") and hasattr(value, "item"):
        try:
            scalar = value.item()
        except (TypeError, ValueError):
            pass
        else:
            if isinstance(scalar, float):
                return scalar if math.isfinite(scalar) else None
            if isinstance(scalar, (bool, int, str, type(None))):
                return scalar
    return value


def dumps_strict_json(
    payload: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
) -> str:
    """Serialize payload to strict RFC-8259 JSON (NaN/Inf -> null, allow_nan=False)."""
    return json.dumps(
        sanitize_json_value(payload),
        indent=indent,
        sort_keys=sort_keys,
        allow_nan=False,
    )


def emit_output(
    command: str,
    payload: dict[str, Any],
    *,
    as_json: bool,
    text_lines: list[str],
    exit_code: int = EXIT_OK,
    error: str | None = None,
    args: Any = None,
) -> dict[str, Any]:
    """Emit either the AX JSON envelope to stdout or human-readable lines."""
    envelope = build_envelope(command, payload, exit_code=exit_code, error=error, args=args)
    if as_json:
        stream = _JSON_STREAM if (_JSON_STREAM is not None and sys.stdout is sys.__stdout__) else sys.stdout
        stream.write(dumps_strict_json(envelope, indent=2, sort_keys=False) + "\n")
        stream.flush()
    else:
        for line in text_lines:
            print(line)
    return envelope


def _action_type_name(action: argparse.Action) -> str:
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "boolean"
    if action.type is None:
        return "string"
    if isinstance(action.type, type):
        return action.type.__name__
    return getattr(action.type, "__name__", str(action.type))


def _serialize_action(action: argparse.Action) -> dict[str, Any]:
    default = action.default
    if default is argparse.SUPPRESS:
        default = None
    elif not isinstance(default, (str, int, float, bool, list, dict, type(None))):
        default = str(default)

    choices = list(action.choices) if action.choices is not None else None
    nargs = action.nargs
    if nargs is argparse.REMAINDER:
        nargs = "remainder"

    return {
        "flags": list(action.option_strings),
        "dest": action.dest,
        "type": _action_type_name(action),
        "default": default,
        "choices": choices,
        "required": bool(getattr(action, "required", False)) if action.option_strings else (action.nargs not in ("?", "*", argparse.REMAINDER)),
        "nargs": nargs,
        "help": action.help if action.help != argparse.SUPPRESS else "",
    }


def _extract_subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _extract_subparser_helps(parser: argparse.ArgumentParser) -> dict[str, str]:
    helps: dict[str, str] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for pseudo in action._choices_actions:
                helps[pseudo.dest] = pseudo.help or ""
    return helps


def introspect_parser(
    parser: argparse.ArgumentParser,
    *,
    subcommand: str | None = None,
) -> dict[str, Any]:
    """Inspect a live ArgumentParser tree and return machine-readable CLI schema."""
    subparsers = _extract_subparsers(parser)
    sub_helps = _extract_subparser_helps(parser)

    def _describe_subparser(name: str, subp: argparse.ArgumentParser) -> dict[str, Any]:
        options: list[dict[str, Any]] = []
        positionals: list[dict[str, Any]] = []
        for action in subp._actions:
            if isinstance(action, (argparse._HelpAction, argparse._VersionAction)):
                continue
            item = _serialize_action(action)
            if action.option_strings:
                options.append(item)
            else:
                positionals.append(item)
        contract = STAGE_CONTRACTS.get(name, {})
        return {
            "name": name,
            "status": "available",
            "description": subp.description or sub_helps.get(name) or contract.get("summary", ""),
            "category": contract.get("category", "general"),
            "hardware": contract.get("hardware", "cpu"),
            "inputs": contract.get("inputs", []),
            "outputs": contract.get("outputs", []),
            "supports_dry_run": contract.get("supports_dry_run", any("--dry-run" in o["flags"] for o in options)),
            "supports_json": contract.get("supports_json", any("--json" in o["flags"] for o in options)),
            "aiclk_required_mhz": contract.get("aiclk_required_mhz"),
            "positionals": positionals,
            "options": options,
        }

    global_options = [
        _serialize_action(a)
        for a in parser._actions
        if a.option_strings and not isinstance(a, argparse._HelpAction)
    ]

    if subcommand is not None:
        if subcommand in subparsers:
            spec = _describe_subparser(subcommand, subparsers[subcommand])
            return {
                "cli": parser.prog,
                "version": __version__,
                "schema_version": AX_SCHEMA_VERSION,
                "command_spec": spec,
                "exit_codes": {str(k): v for k, v in EXIT_CODES.items()},
                "envelope_schema": ENVELOPE_SCHEMA,
            }
        if subcommand in STAGE_CONTRACTS:
            c = STAGE_CONTRACTS[subcommand]
            return {
                "cli": parser.prog,
                "version": __version__,
                "schema_version": AX_SCHEMA_VERSION,
                "command_spec": {
                    "name": subcommand,
                    "status": "planned",
                    "description": c.get("summary", ""),
                    **c,
                    "positionals": [],
                    "options": [],
                },
                "exit_codes": {str(k): v for k, v in EXIT_CODES.items()},
                "envelope_schema": ENVELOPE_SCHEMA,
            }
        valid = sorted(set(subparsers.keys()) | set(STAGE_CONTRACTS.keys()))
        raise ValueError(f"Unknown subcommand: '{subcommand}'. Valid: {', '.join(valid)}")

    commands: dict[str, dict[str, Any]] = {}
    for name, subp in subparsers.items():
        commands[name] = _describe_subparser(name, subp)

    planned: dict[str, dict[str, Any]] = {}
    for name, contract in STAGE_CONTRACTS.items():
        if name not in commands:
            planned[name] = {
                "name": name,
                "status": "planned",
                "description": contract.get("summary", ""),
                **contract,
            }

    return {
        "cli": parser.prog,
        "version": __version__,
        "schema_version": AX_SCHEMA_VERSION,
        "description": parser.description or "",
        "global_options": global_options,
        "commands": commands,
        "planned_commands": planned,
        "exit_codes": {str(k): v for k, v in EXIT_CODES.items()},
        "envelope_schema": ENVELOPE_SCHEMA,
    }


__all__ = [
    "AXArgumentParser",
    "AXParseError",
    "AX_SCHEMA_VERSION",
    "ENVELOPE_SCHEMA",
    "EXIT_CODES",
    "EXIT_HARDWARE",
    "EXIT_OK",
    "EXIT_PREFLIGHT",
    "EXIT_QC_FAILED",
    "EXIT_RUNTIME",
    "EXIT_USAGE",
    "STAGE_CONTRACTS",
    "build_envelope",
    "build_next_actions",
    "classify_exception",
    "collect_warnings",
    "detect_subcommand",
    "emit_output",
    "evaluate_qc",
    "introspect_parser",
    "wants_json",
]
