"""Host-CPU RELION MotionCorr wrapper (commercial-safe, zero-NVIDIA)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def build_motioncorr_command(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    threads: int = 4,
    ranks: int = 1,
    patch_x: int = 5,
    patch_y: int = 5,
    bfactor: float = 150.0,
    dose_per_frame: float | None = None,
    bin_factor: int = 1,
    relion_bin: str | None = None,
    mpirun: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the command to run RELION's built-in CPU MotionCorr implementation."""
    default_bin = "relion_run_motioncorr_mpi" if ranks > 1 else "relion_run_motioncorr"
    exe = relion_bin or shutil.which(default_bin) or default_bin
    out_str = str(out_dir).rstrip("/") + "/"

    cmd: list[str] = []
    if ranks > 1:
        cmd.extend([mpirun or shutil.which("mpirun") or "mpirun", "-n", str(ranks)])
    cmd.extend(
        [
            str(exe),
            "--i",
            str(input_star),
            "--o",
            out_str,
            "--use_own",
            "--j",
            str(threads),
            "--patch_x",
            str(patch_x),
            "--patch_y",
            str(patch_y),
            "--bfactor",
            str(bfactor),
            "--bin_factor",
            str(bin_factor),
        ]
    )
    if dose_per_frame is not None:
        cmd.extend(["--dose_weighting", "--dose_per_frame", str(dose_per_frame)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def run_motioncorr(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    child_stdout: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute (or dry-run) RELION CPU motion correction."""
    cmd = build_motioncorr_command(input_star, out_dir, **kwargs)
    result: dict[str, Any] = {
        "stage": "motioncorr",
        "status": "dry-run" if dry_run else "ok",
        "input": str(input_star),
        "out": str(out_dir),
        "command": cmd,
    }
    if dry_run:
        return result
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    try:
        rc = subprocess.call(cmd, stdout=child_stdout)
    except FileNotFoundError:
        result["status"] = "error"
        result["returncode"] = 127
        result["error"] = f"Executable not found: {cmd[0]}. Install RELION or check PATH."
        return result
    result["returncode"] = rc
    if rc != 0:
        result["status"] = "error"
    return result
