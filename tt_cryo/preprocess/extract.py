"""Host-CPU RELION particle extraction wrapper."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def build_extract_command(
    micrographs_star: str | Path,
    coords_star: str | Path,
    out_dir: str | Path,
    *,
    extract_size: int = 256,
    scale: int | None = None,
    bg_diameter: int | None = None,
    invert_contrast: bool = True,
    norm: bool = True,
    ranks: int = 1,
    relion_bin: str | None = None,
    mpirun: str | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the command to extract particle stacks via ``relion_preprocess``."""
    default_bin = "relion_preprocess_mpi" if ranks > 1 else "relion_preprocess"
    exe = relion_bin or shutil.which(default_bin) or default_bin
    out_str = str(out_dir).rstrip("/") + "/"

    cmd: list[str] = []
    if ranks > 1:
        cmd.extend([mpirun or shutil.which("mpirun") or "mpirun", "-n", str(ranks)])
    cmd.extend(
        [
            str(exe),
            "--i",
            str(micrographs_star),
            "--coord_list",
            str(coords_star),
            "--part_dir",
            out_str,
            "--extract",
            "--extract_size",
            str(extract_size),
        ]
    )
    if scale is not None:
        cmd.extend(["--scale", str(scale)])
    if norm:
        # RELION refuses --norm without --bg_radius, which is in output-box pixels.
        out_box = scale or extract_size
        if bg_diameter is not None:
            bg_px = bg_diameter * out_box // extract_size
        else:
            bg_px = round(0.75 * out_box)  # RELION GUI default: 75% of the box
        cmd.extend(["--bg_radius", str(max(1, min(bg_px // 2, out_box // 2)))])
    if invert_contrast:
        cmd.append("--invert_contrast")
    if norm:
        cmd.append("--norm")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def run_extract(
    micrographs_star: str | Path,
    coords_star: str | Path,
    out_dir: str | Path,
    *,
    dry_run: bool = False,
    child_stdout: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute (or dry-run) particle extraction."""
    cmd = build_extract_command(micrographs_star, coords_star, out_dir, **kwargs)
    result: dict[str, Any] = {
        "stage": "extract",
        "status": "dry-run" if dry_run else "ok",
        "input": str(micrographs_star),
        "coords": str(coords_star),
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
