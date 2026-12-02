"""Command-line interface for tt-relion.

Designed for both cryo-EM users and AI agents: every subcommand supports
``--json`` for structured output and ``--dry-run`` where applicable.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from tt_relion import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent
INTEGRATIONS_DIR = REPO_ROOT / "integrations" / "relion"
BUILD_SCRIPT = REPO_ROOT / "perf" / "rlx" / "build_relion.sh"

# Validated build presets matching perf/rlx/build_relion.sh
BUILD_PRESETS: dict[str, dict[str, str]] = {
    "galaxy": {
        "SUMS_SHARED": "1",
        "REF_CACHE": "1",
        "SUMS_Z": "1",
        "SPLAT_SLAB": "1",
        "SPLAT_SSE": "1",
        "BP_SIMD": "1",
        "WAVG_SIMD": "1",
        "PEER_MEMORY": "1",
        "POOL_EVEN": "1",
    },
    "standard": {},
    "cpu-fixes": {},
}

CPU_FIX_PATCHES = [
    "relion5-mpi-block.patch",
    "relion5-coarse-blocking.patch",
    "relion5-nonzeroprob.patch",
]

# Validated runtime presets (galaxy matches the 1,338 s EMPIAR-10028 run)
REFINE_PRESETS: dict[str, dict[str, str]] = {
    "galaxy": {
        "TT_RELION_BACKEND": "ttnn",
        "TT_RELION_NATIVE": "1",
        "TT_RELION_CAND_WINDOW": "40",
        "TT_RELION_CHIP_TABLE": "1",
        "TT_RELION_WAVG": "248",
        "TT_RELION_WAVG_FUSED": "248",
        "TT_RELION_POOL_DIV": "2",
        "TT_RELION_TABLE_TURNS": "16",
        "TT_RELION_RMIN_EXACT": "auto",
        "TT_RELION_PROJ_OB_G3": "2",
        "TT_RELION_COARSE_PIPE": "1",
        "TT_RELION_COARSE_HIFI4": "1",
        "MAX_MPI_P2P_BLOCK": "1073741824",
    },
    "workstation": {
        "TT_RELION_BACKEND": "ttnn",
        "TT_RELION_NATIVE": "1",
        "TT_RELION_CAND_WINDOW": "40",
        "TT_RELION_CHIP_TABLE": "1",
        "MAX_MPI_P2P_BLOCK": "1073741824",
    },
    "cpu": {
        "MAX_MPI_P2P_BLOCK": "1073741824",
    },
}


def _emit(payload: dict[str, Any], as_json: bool, text_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        for line in text_lines:
            print(line)


def _read_sysfs_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _scan_tt_devices() -> list[dict[str, Any]]:
    """Inspect Tenstorrent devices via /dev and sysfs without opening any card."""
    devs = sorted(glob.glob("/dev/tenstorrent/*"))
    result: list[dict[str, Any]] = []
    for dev in devs:
        idx = Path(dev).name
        sysfs_dir = Path(f"/sys/class/tenstorrent/tenstorrent!{idx}")
        aiclk = _read_sysfs_int(sysfs_dir / "tt_aiclk")
        result.append({"device": dev, "index": idx, "aiclk_mhz": aiclk})
    return result


def _cpu_scaling_driver() -> str | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")
    try:
        return p.read_text().strip()
    except OSError:
        return None


def _cmd_info(args: argparse.Namespace) -> int:
    payload = {
        "version": __version__,
        "repo_root": str(REPO_ROOT),
        "integrations_dir": str(INTEGRATIONS_DIR),
        "build_presets": sorted(BUILD_PRESETS.keys()),
        "refine_presets": sorted(REFINE_PRESETS.keys()),
        "headline": {
            "dataset": "EMPIAR-10028 (105,247 particles, box 360)",
            "galaxy_32_bh_s": 1338,
            "a100_8x_sxm4_s": 2782.7,
            "speedup_vs_8x_a100": 2.08,
            "perf_per_dollar_vs_dgx_a100": 3.31,
            "masked_resolution_angstrom": 3.2376,
        },
    }
    lines = [
        f"tt-relion {__version__}",
        f"  repo root:       {REPO_ROOT}",
        f"  patches:         {INTEGRATIONS_DIR}",
        f"  build presets:   {', '.join(payload['build_presets'])}",
        f"  refine presets:  {', '.join(payload['refine_presets'])}",
        "  EMPIAR-10028:    1,338 s on 32 BH chips (2.08x vs 8x A100, 3.31x/$, 3.24 A)",
    ]
    _emit(payload, args.json, lines)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[dict[str, Any]] = []

    def add(name: str, status: str, detail: str, fix: str | None = None) -> None:
        item: dict[str, Any] = {"name": name, "status": status, "detail": detail}
        if fix:
            item["fix"] = fix
        checks.append(item)

    # Python
    py_ok = sys.version_info >= (3, 10)
    add(
        "python",
        "ok" if py_ok else "error",
        platform.python_version(),
        None if py_ok else "Install Python 3.10 or newer.",
    )

    # Python packages (check spec without importing heavy libraries or opening cards)
    for pkg, required, hint in [
        ("numpy", True, "pip install numpy"),
        ("torch", False, "pip install torch  # needed for host reference / tests"),
        ("ttnn", False, "Install Tenstorrent tt-metal / ttnn for Blackhole device runs."),
    ]:
        found = importlib.util.find_spec(pkg) is not None
        status = "ok" if found else ("error" if required else "warn")
        add(pkg, status, "installed" if found else "not found", None if found else hint)

    # Tenstorrent devices (sysfs only, never opens a card)
    tt_devs = _scan_tt_devices()
    if tt_devs:
        clocks = [d["aiclk_mhz"] for d in tt_devs if d["aiclk_mhz"] is not None]
        clk_str = f", aiclk={min(clocks)}..{max(clocks)} MHz" if clocks else ""
        add("tt_devices", "ok", f"{len(tt_devs)} device(s) under /dev/tenstorrent{clk_str}")
    else:
        add(
            "tt_devices",
            "warn",
            "no /dev/tenstorrent/* devices found (host-only / CPU-fixes mode)",
            "Check tt-kmd driver (modprobe tenstorrent) if this host has Blackhole cards.",
        )

    # CPU scaling driver
    driver = _cpu_scaling_driver()
    if driver == "acpi-cpufreq":
        add(
            "cpu_scaling_driver",
            "warn",
            driver,
            "Switch to amd-pstate-epp on AMD hosts to avoid extra per-op host dispatch latency.",
        )
    elif driver:
        add("cpu_scaling_driver", "ok", driver)
    else:
        add("cpu_scaling_driver", "ok", "unavailable (VM or container)")

    # External tools
    for tool, required, hint in [
        ("git", False, "Install git to clone and patch RELION 5."),
        ("cmake", False, "Install cmake (>= 3.16) to build RELION 5."),
        ("mpirun", False, "Install OpenMPI (mpirun) to run relion_refine_mpi."),
    ]:
        path = shutil.which(tool)
        add(tool, "ok" if path else "warn", path or "not found", None if path else hint)

    # relion_refine_mpi
    relion_bin = args.relion_bin or os.environ.get("RELION_REFINE_MPI") or shutil.which("relion_refine_mpi")
    if relion_bin and Path(relion_bin).is_file():
        add("relion_refine_mpi", "ok", str(relion_bin))
    else:
        add(
            "relion_refine_mpi",
            "warn",
            "not found",
            "Run `tt-relion build-relion --out ./relion-build` or pass --relion-bin PATH.",
        )

    errors = [c for c in checks if c["status"] == "error"]
    warnings = [c for c in checks if c["status"] == "warn"]
    overall = "error" if errors else ("warn" if warnings else "ok")

    payload = {
        "status": overall,
        "version": __version__,
        "devices": tt_devs,
        "checks": checks,
    }
    lines = [f"tt-relion doctor ({overall})"]
    for c in checks:
        tag = {"ok": "OK  ", "warn": "WARN", "error": "ERR "}[c["status"]]
        lines.append(f"  [{tag}] {c['name']}: {c['detail']}")
        if "fix" in c:
            lines.append(f"         fix: {c['fix']}")
    _emit(payload, args.json, lines)
    return 1 if errors else 0


def _cmd_build_relion(args: argparse.Namespace) -> int:
    preset = args.preset
    out_dir = Path(args.out).resolve()
    jobs = args.jobs or max(1, (os.cpu_count() or 4) // 2)

    if out_dir.exists() and not args.force and not args.dry_run:
        msg = f"Output directory already exists: {out_dir} (pass --force to overwrite)."
        _emit({"status": "error", "error": msg}, args.json, [f"error: {msg}"])
        return 1

    if preset == "cpu-fixes":
        patches = [str(INTEGRATIONS_DIR / p) for p in CPU_FIX_PATCHES]
        steps: list[list[str]] = []
        if args.src:
            steps.append(["git", "clone", "--shared", "--no-checkout", str(Path(args.src).resolve()), str(out_dir)])
            steps.append(["git", "-C", str(out_dir), "checkout", args.ref])
        else:
            steps.append(
                ["git", "clone", "--branch", args.ref, "--depth", "1", "https://github.com/3dem/relion.git", str(out_dir)]
            )
        steps.append(["git", "-C", str(out_dir), "apply", *patches])
        build_dir = out_dir / "build"
        steps.append(
            [
                args.cmake,
                "-S",
                str(out_dir),
                "-B",
                str(build_dir),
                "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DALTCPU=ON",
                "-DCUDA=OFF",
                "-DGUI=OFF",
                "-DFETCH_WEIGHTS=OFF",
            ]
        )
        steps.append(["make", "-C", str(build_dir), f"-j{jobs}", "refine_mpi"])
        env_overrides: dict[str, str] = {}
    else:
        env_overrides = dict(BUILD_PRESETS[preset])
        env_overrides["JOBS"] = str(jobs)
        if args.avx512:
            env_overrides["CXXFLAGS_EXTRA"] = "-DTT_BP_AVX512"
        src = str(Path(args.src).resolve()) if args.src else "https://github.com/3dem/relion.git"
        steps = [["bash", str(BUILD_SCRIPT), src, args.ref, str(out_dir), args.cmake]]

    payload: dict[str, Any] = {
        "status": "dry-run" if args.dry_run else "ok",
        "preset": preset,
        "out": str(out_dir),
        "binary": str(out_dir / "build" / "bin" / "relion_refine_mpi"),
        "env": env_overrides,
        "commands": steps,
    }

    if args.dry_run:
        lines = [f"tt-relion build-relion (dry-run, preset={preset})"]
        if env_overrides:
            lines.append("  env: " + " ".join(f"{k}={v}" for k, v in env_overrides.items()))
        for cmd in steps:
            lines.append("  cmd: " + " ".join(cmd))
        lines.append(f"  out: {payload['binary']}")
        _emit(payload, args.json, lines)
        return 0

    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)

    run_env = os.environ.copy()
    run_env.update(env_overrides)
    for cmd in steps:
        rc = subprocess.call(cmd, env=run_env)
        if rc != 0:
            err = f"Command failed with exit code {rc}: {' '.join(cmd)}"
            _emit({"status": "error", "error": err, "command": cmd, "returncode": rc}, args.json, [f"error: {err}"])
            return rc

    _emit(payload, args.json, [f"Built {payload['binary']}"])
    return 0


def _cmd_refine(args: argparse.Namespace) -> int:
    relion_args = list(args.relion_args)
    if relion_args and relion_args[0] == "--":
        relion_args = relion_args[1:]

    if not relion_args:
        msg = "Pass RELION arguments after `--`, e.g.: tt-relion refine -- --i particles.star --o Refine3D/job001/run ..."
        _emit({"status": "error", "error": msg}, args.json, [f"error: {msg}"])
        return 2

    if args.ranks < 3 and not args.allow_single_rank:
        msg = (
            f"--ranks {args.ranks} is too low for gold-standard 3D auto-refine "
            "(RELION requires >= 3 ranks: 1 leader + 2 half-set followers). "
            "Pass --allow-single-rank to override."
        )
        _emit({"status": "error", "error": msg}, args.json, [f"error: {msg}"])
        return 2

    relion_bin = args.relion_bin or os.environ.get("RELION_REFINE_MPI") or shutil.which("relion_refine_mpi")
    if not relion_bin:
        if args.dry_run:
            relion_bin = "relion_refine_mpi"
        else:
            msg = "relion_refine_mpi not found. Pass --relion-bin PATH or run `tt-relion build-relion`."
            _emit({"status": "error", "error": msg}, args.json, [f"error: {msg}"])
            return 1

    # Always ensure --cpu is present so RELION enters src/acc/tt instead of silently running scalar CPU.
    injected_cpu = False
    if "--cpu" not in relion_args:
        relion_args = ["--cpu", *relion_args]
        injected_cpu = True

    if args.threads is not None and "--j" not in relion_args:
        relion_args = ["--j", str(args.threads), *relion_args]
    if args.pool is not None and "--pool" not in relion_args:
        relion_args = ["--pool", str(args.pool), *relion_args]

    env_vars = dict(REFINE_PRESETS[args.preset])
    if args.backend:
        env_vars["TT_RELION_BACKEND"] = args.backend

    existing_py = os.environ.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if repo_str not in existing_py.split(os.pathsep):
        env_vars["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_py}" if existing_py else repo_str
    else:
        env_vars["PYTHONPATH"] = existing_py

    mpirun = args.mpirun or shutil.which("mpirun") or "mpirun"
    cmd: list[str] = [mpirun, "-n", str(args.ranks)]
    for key in sorted(env_vars.keys()):
        cmd.extend(["-x", key])
    cmd.append(str(relion_bin))
    cmd.extend(relion_args)

    payload = {
        "status": "dry-run" if args.dry_run else "ok",
        "preset": args.preset,
        "ranks": args.ranks,
        "injected_cpu_flag": injected_cpu,
        "env": env_vars,
        "command": cmd,
    }

    if args.dry_run:
        lines = [f"tt-relion refine (dry-run, preset={args.preset}, ranks={args.ranks})"]
        if injected_cpu:
            lines.append("  note: added --cpu automatically (required for src/acc/tt dispatch)")
        for k in sorted(env_vars.keys()):
            lines.append(f"  env: {k}={env_vars[k]}")
        lines.append("  cmd: " + " ".join(cmd))
        _emit(payload, args.json, lines)
        return 0

    run_env = os.environ.copy()
    run_env.update(env_vars)
    return subprocess.call(cmd, env=run_env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tt-relion",
        description="RELION 5 cryo-EM single-particle refinement on Tenstorrent Blackhole hardware.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"tt-relion {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version, paths, presets, and headline benchmarks.")
    p_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_info.set_defaults(func=_cmd_info)

    p_doc = sub.add_parser("doctor", help="Check Python, ttnn, devices, CPU driver, and RELION binary.")
    p_doc.add_argument("--relion-bin", help="Path to relion_refine_mpi binary to check.")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_build = sub.add_parser("build-relion", help="Clone, patch, and build RELION 5 with the Tenstorrent backend.")
    p_build.add_argument("--src", help="Local RELION git repo to clone from (default: github.com/3dem/relion).")
    p_build.add_argument("--ref", default="ver5.0", help="RELION git ref to checkout (default: ver5.0).")
    p_build.add_argument("--out", default="./relion-tt-build", help="Output directory for patched RELION build.")
    p_build.add_argument(
        "--preset",
        choices=sorted(BUILD_PRESETS.keys()),
        default="standard",
        help="Patch set: galaxy (full EMPIAR-10028 stack), standard (portable), or cpu-fixes (no TT needed).",
    )
    p_build.add_argument("--avx512", action="store_true", help="Enable AVX-512 SIMD flags (-DTT_BP_AVX512) for galaxy preset.")
    p_build.add_argument("--jobs", type=int, help="Parallel make jobs (default: half of CPU cores).")
    p_build.add_argument("--cmake", default="cmake", help="Path to cmake executable.")
    p_build.add_argument("--force", action="store_true", help="Remove existing --out directory before building.")
    p_build.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_build.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_build.set_defaults(func=_cmd_build_relion)

    p_ref = sub.add_parser("refine", help="Launch relion_refine_mpi with validated Tenstorrent defaults.")
    p_ref.add_argument("--relion-bin", help="Path to relion_refine_mpi (or set RELION_REFINE_MPI).")
    p_ref.add_argument("--mpirun", help="Path to mpirun executable.")
    p_ref.add_argument("--ranks", type=int, default=3, help="MPI rank count (default: 3; 9 for 32-chip Galaxy).")
    p_ref.add_argument("--threads", type=int, help="Convenience alias for RELION --j.")
    p_ref.add_argument("--pool", type=int, help="Convenience alias for RELION --pool.")
    p_ref.add_argument(
        "--preset",
        choices=sorted(REFINE_PRESETS.keys()),
        default="workstation",
        help="Runtime preset: galaxy (32-chip), workstation (1-4 chips), or cpu (CPU fixes only).",
    )
    p_ref.add_argument("--backend", choices=["ttnn", "torch"], help="Override TT_RELION_BACKEND.")
    p_ref.add_argument("--allow-single-rank", action="store_true", help="Allow --ranks < 3.")
    p_ref.add_argument("--dry-run", action="store_true", help="Print the mpirun command without executing.")
    p_ref.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_ref.add_argument("relion_args", nargs=argparse.REMAINDER, help="Arguments passed to relion_refine_mpi after `--`.")
    p_ref.set_defaults(func=_cmd_refine)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
