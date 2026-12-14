"""Host-CPU CTFFIND5 / RELION CTF estimation wrapper.

Runs the user's own CTFFIND binary (Grigorieff lab; Elferich et al., eLife 2024 for CTFFIND5,
Rohou & Grigorieff, J Struct Biol 2015 for CTFFIND4) through RELION's relion_run_ctffind.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def build_ctf_command(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    ctffind_exe: str | None = None,
    ranks: int = 1,
    box_size: int = 512,
    resmin: float = 30.0,
    resmax: float = 5.0,
    dfmin: float = 5000.0,
    dfmax: float = 50000.0,
    dfstep: float = 500.0,
    relion_bin: str | None = None,
    mpirun: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the command to run RELION's CTFFIND wrapper on host CPU."""
    default_bin = "relion_run_ctffind_mpi" if ranks > 1 else "relion_run_ctffind"
    exe = relion_bin or shutil.which(default_bin) or default_bin
    ctf_bin = ctffind_exe or shutil.which("ctffind") or "ctffind"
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
            "--Box",
            str(box_size),
            "--ResMin",
            str(resmin),
            "--ResMax",
            str(resmax),
            "--dFMin",
            str(dfmin),
            "--dFMax",
            str(dfmax),
            "--FStep",
            str(dfstep),
            "--ctffind_exe",
            str(ctf_bin),
            "--is_ctffind4",
        ]
    )
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def run_ctf(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    child_stdout: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute (or dry-run) CTF estimation."""
    cmd = build_ctf_command(input_star, out_dir, **kwargs)
    result: dict[str, Any] = {
        "stage": "ctf",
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
        result["error"] = f"Executable not found: {cmd[0]}. Install RELION/CTFFIND or check PATH."
        return result
    result["returncode"] = rc
    if rc != 0:
        result["status"] = "error"
    return result
