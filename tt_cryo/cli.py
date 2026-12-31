"""Command-line interface for tt-cryo.

Designed for both cryo-EM users and AI agents: every subcommand supports
``--json`` for a uniform structured envelope, deterministic exit codes,
self-describing ``schema`` / ``--help-json`` introspection, and ``--dry-run``
where applicable.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tt_cryo import __version__
from tt_cryo.ax import (
    AXArgumentParser,
    AXParseError,
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_RUNTIME,
    EXIT_USAGE,
    classify_exception,
    detect_subcommand,
    emit_output,
    introspect_parser,
    redirect_c_stdout_to_stderr_for_json,
    wants_json,
)
from tt_cryo.pipeline.runner import STAGES, plan_pipeline, run_pipeline
from tt_cryo.io.star import read_star
from tt_cryo.preprocess.ctf import run_ctf
from tt_cryo.preprocess.extract import run_extract
from tt_cryo.preprocess.motioncorr import run_motioncorr
from tt_cryo.primitives.device import scan_devices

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

# Validated runtime presets (galaxy matches the earlier 1,338 s EMPIAR-10028 run; the
# 675.8 s headline run is perf/rlx/galaxy_refine3d_empiar10028.sh)
REFINE_PRESETS: dict[str, dict[str, str]] = {
    "galaxy": {
        "TT_RELION_BACKEND": "ttnn",
        "TT_RELION_RESIDENT": "1",
        "TT_RELION_NATIVE": "1",
        "TT_RELION_CAND_WINDOW": "40",
        "TT_RELION_CHIP_TABLE": "1",
        "TT_RELION_OWN_FORM": "1",
        "TT_RELION_OWN_DIRECT": "1",
        "TT_RELION_OWN_FOLD": "1",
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
        "TT_RELION_RESIDENT": "1",
        "TT_RELION_BATCH": "16",
        "TT_RELION_BATCH_WAIT_MS": "1",
        "TT_RELION_NATIVE": "1",
        "TT_RELION_CAND_WINDOW": "40",
        "TT_RELION_CHIP_TABLE": "1",
        "TT_RELION_OWN_FORM": "1",
        "TT_RELION_OWN_DIRECT": "1",
        "TT_RELION_OWN_FOLD": "1",
        "TT_RELION_RMIN_EXACT": "auto",
        "TT_RELION_PROJ_OB_G3": "2",
        "TT_RELION_COARSE_PIPE": "1",
        "TT_RELION_FINE_MIN_WORK": "1000000",
        "MAX_MPI_P2P_BLOCK": "1073741824",
    },
    "cpu": {
        "MAX_MPI_P2P_BLOCK": "1073741824",
    },
}

# A healthy Blackhole card rests at this clock and rises under load, so only a lower reading is a fault.
_IDLE_AICLK_MHZ = 800

_NEURAL_STAGE_BACKENDS: dict[str, tuple[str, str]] = {
    "blush": ("tt_cryo.refine.blush", "Blush 3D U-Net map regularization"),
    "denoise": ("tt_cryo.pick.denoise", "Topaz-Denoise 2D U-Net micrograph denoising"),
    "pick": ("tt_cryo.pick.topaz", "Topaz ResNet8 particle picking"),
    "rank": ("tt_cryo.pick.class_ranker", "RELION ClassRanker 2D class scoring"),
}


def _emit(
    command: str,
    payload: dict[str, Any],
    as_json: bool,
    text_lines: list[str],
    *,
    exit_code: int = EXIT_OK,
    error: str | None = None,
    args: Any = None,
) -> None:
    emit_output(
        command,
        payload,
        as_json=as_json,
        text_lines=text_lines,
        exit_code=exit_code,
        error=error,
        args=args,
    )


def _child_stdout_for_json(as_json: bool) -> Any:
    """Route child stdout away from JSON stdout, falling back safely if stderr has no fileno."""
    if not as_json:
        return None
    try:
        sys.stderr.fileno()
        return sys.stderr
    except Exception:
        return sys.__stderr__ if sys.__stderr__ is not None else subprocess.DEVNULL


def _has_package(pkg: str) -> bool:
    """Check whether a package is importable without importing it or crashing on test stubs."""
    if pkg in sys.modules:
        return True
    try:
        return importlib.util.find_spec(pkg) is not None
    except (ValueError, ModuleNotFoundError):
        return False


def _missing_neural_deps(backend: str) -> list[tuple[str, str]]:
    """Return (package, install hint) for each dependency a neural stage needs but cannot find."""
    needed = [("torch", "pip install torch")]
    if backend == "ttnn":
        needed.append(("ttnn", "install Tenstorrent tt-metal / ttnn, or pass --backend torch to run on the CPU"))
    return [(pkg, hint) for pkg, hint in needed if not _has_package(pkg)]


def _cpu_scaling_driver() -> str | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")
    try:
        return p.read_text().strip()
    except OSError:
        return None


def _detect_default_preset() -> str:
    """Auto-select runtime preset from detected Blackhole chips (>=16 galaxy, 1..15 workstation, 0 cpu)."""
    n_chips = len(scan_devices())
    if n_chips >= 16:
        return "galaxy"
    if n_chips >= 1:
        return "workstation"
    return "cpu"


def _is_conda_path(path_str: str) -> bool:
    low = path_str.lower()
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if conda_prefix and path_str.startswith(conda_prefix):
        return True
    return any(tok in low for tok in ("/conda/", "/miniconda", "/anaconda", "/mamba", "/micromamba"))


def _linked_mpi_library(binary_path: str | Path) -> str | None:
    """Inspect an ELF binary via ``ldd`` and return its resolved ``libmpi.so`` path if present."""
    p = Path(binary_path)
    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            if fh.read(4) != b"\x7fELF":
                return None
    except OSError:
        return None
    ldd_bin = shutil.which("ldd")
    if not ldd_bin:
        return None
    try:
        proc = subprocess.run([ldd_bin, str(p)], capture_output=True, text=True, timeout=5.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in proc.stdout.splitlines():
        if "libmpi" in line and "=>" in line:
            rhs = line.split("=>", 1)[1].strip()
            resolved = rhs.split()[0] if rhs else ""
            if resolved.startswith("/"):
                return resolved
    return None


def _check_mpirun_mismatch(mpirun_path: str | None, relion_bin: str | None) -> dict[str, str] | None:
    """Detect conda/mamba ``mpirun`` paired with a system-OpenMPI-linked ``relion_refine_mpi``."""
    if not mpirun_path or not relion_bin:
        return None
    resolved_mpi = shutil.which(mpirun_path) or mpirun_path
    if not _is_conda_path(resolved_mpi):
        return None
    libmpi = _linked_mpi_library(relion_bin)
    if not libmpi or _is_conda_path(libmpi):
        return None
    return {
        "mpirun": resolved_mpi,
        "libmpi": libmpi,
        "message": (
            f"Conda/mamba mpirun ({resolved_mpi}) mismatches system OpenMPI linked by "
            f"{relion_bin} ({libmpi}), which causes RELION MPI ranks to collapse to 1."
        ),
        "fix": "Pass --mpirun /usr/bin/mpirun or deactivate your conda environment.",
    }


def _extract_relion_input_star(relion_args: list[str]) -> str | None:
    for idx, tok in enumerate(relion_args):
        if tok in ("--i", "-i") and idx + 1 < len(relion_args):
            return relion_args[idx + 1]
        if tok.startswith("--i="):
            return tok.split("=", 1)[1]
    return None


def _validate_star_preflight(star_path: str | Path, stage: str) -> str | None:
    """Validate required STAR blocks/columns before launching RELION or ClassRanker."""
    p = Path(star_path)
    if not p.is_file() or p.suffix.lower() != ".star":
        return None
    try:
        blocks = read_star(p)
    except Exception as exc:
        return f"Failed to parse input STAR file '{p}': {exc}"
    if not blocks:
        return f"Input STAR file '{p}' contains no data blocks."

    if stage in ("refine", "classify2d", "classify3d", "init-model"):
        pblock = blocks.get("particles")
        if pblock is None and len(blocks) == 1:
            pblock = next(iter(blocks.values()))
        if pblock is None:
            return (
                f"Input STAR '{p}' for {stage} is missing a data_particles block "
                f"(found: {', '.join(sorted(blocks.keys()))}). "
                "Produce particles.star with `tt-cryo preprocess --stage extract`."
            )
        cols = set(pblock.columns)
        missing = [c for c in ("_rlnImageName",) if c not in cols]
        if missing:
            return (
                f"Input STAR '{p}' for {stage} is missing required column(s): {', '.join(missing)}. "
                "Produce extracted particles with `tt-cryo preprocess --stage extract`."
            )
        if "_rlnOpticsGroup" in cols and "optics" not in blocks:
            return (
                f"Input STAR '{p}' for {stage} references _rlnOpticsGroup but is missing the data_optics block. "
                "Re-export with `tt-cryo preprocess --stage extract` or `tt-cryo live export-star`."
            )
        return None

    if stage == "rank":
        # Accepts either optimiser.star or model.star
        opt_blk = blocks.get("optimiser_general")
        if opt_blk is not None and "_rlnModelStarFile" in opt_blk.values:
            return None
        mblock = blocks.get("model_classes")
        if mblock is None:
            return (
                f"Input STAR '{p}' for rank is missing data_model_classes (or data_optimiser_general). "
                "Pass a Class2D optimiser.star or model.star produced by `tt-cryo classify2d`."
            )
        cols = set(mblock.columns)
        missing = [c for c in ("_rlnReferenceImage", "_rlnClassDistribution") if c not in cols]
        if missing:
            return (
                f"Input STAR '{p}' for rank is missing required column(s): {', '.join(missing)}. "
                "Produce Class2D model.star with `tt-cryo classify2d`."
            )
    return None


def _cmd_info(args: argparse.Namespace) -> int:
    payload = {
        "package": "tt-cryo",
        "version": __version__,
        "repo_root": str(REPO_ROOT),
        "integrations_dir": str(INTEGRATIONS_DIR),
        "build_presets": sorted(BUILD_PRESETS.keys()),
        "refine_presets": sorted(REFINE_PRESETS.keys()),
        "pipeline_stages": list(STAGES),
        "headline": {
            "dataset": "EMPIAR-10028 (105,247 particles, box 360)",
            "galaxy_32_bh_s": 675.8,
            "rtx_pro_6000_8x_s": 747.09,
            "a100_8x_sxm4_s": 2782.7,
            "speedup_vs_8x_rtx_pro_6000": 1.11,
            "speedup_vs_8x_a100": 4.12,
            "perf_per_dollar_vs_8x_rtx_pro_6000": 1.51,
            "perf_per_dollar_vs_dgx_a100": 6.55,
            "gpu_baseline": "stock RELION 5",
            "masked_resolution_angstrom": 3.2376,
        },
    }
    lines = [
        f"tt-cryo {__version__}",
        f"  repo root:       {REPO_ROOT}",
        f"  patches:         {INTEGRATIONS_DIR}",
        f"  build presets:   {', '.join(payload['build_presets'])}",
        f"  refine presets:  {', '.join(payload['refine_presets'])}",
        f"  pipeline stages: {', '.join(STAGES)}",
        "  EMPIAR-10028:    675.8 s on 32 BH chips, 3.24 A (1.11x vs 8x RTX PRO 6000, 4.12x vs 8x A100 on stock RELION 5)",
    ]
    _emit("info", payload, args.json, lines, exit_code=EXIT_OK, args=args)
    return EXIT_OK


def _cmd_schema(args: argparse.Namespace) -> int:
    parser = build_parser()
    subcmd = getattr(args, "subcommand_name", None)
    try:
        spec = introspect_parser(parser, subcommand=subcmd)
    except ValueError as exc:
        msg = str(exc)
        _emit(
            "schema",
            {"status": "error", "error": msg},
            args.json,
            [f"error: {msg}"],
            exit_code=EXIT_USAGE,
            error=msg,
            args=args,
        )
        return EXIT_USAGE

    if args.json:
        _emit("schema", spec, True, [], exit_code=EXIT_OK, args=args)
        return EXIT_OK

    if subcmd is not None:
        cs = spec["command_spec"]
        lines = [
            f"tt-cryo {cs['name']} ({cs['status']}, hardware={cs.get('hardware', 'cpu')})",
            f"  description: {cs.get('description', '')}",
        ]
        if cs.get("inputs"):
            lines.append("  inputs:      " + ", ".join(cs["inputs"]))
        if cs.get("outputs"):
            lines.append("  outputs:     " + ", ".join(cs["outputs"]))
        for opt in cs.get("options", []):
            flags = ", ".join(opt["flags"])
            req = " (required)" if opt.get("required") else ""
            lines.append(f"  {flags:26s} {opt.get('type', 'string')}{req}: {opt.get('help', '')}")
        _emit("schema", spec, False, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    lines = [
        f"tt-cryo {__version__} CLI schema (v{spec['schema_version']})",
        "Available commands:",
    ]
    for name, cs in spec["commands"].items():
        lines.append(f"  {name:14s} [{cs['hardware']:16s}] {cs['description']}")
    if spec.get("planned_commands"):
        lines.append("Forward-compatible planned commands:")
        for name, cs in spec["planned_commands"].items():
            lines.append(f"  {name:14s} [{cs['hardware']:16s}] {cs['description']}")
    lines.append("Run `tt-cryo schema <command> --json` for full machine-readable flags and contracts.")
    _emit("schema", spec, False, lines, exit_code=EXIT_OK, args=args)
    return EXIT_OK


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
        found = _has_package(pkg)
        status = "ok" if found else ("error" if required else "warn")
        add(pkg, status, "installed" if found else "not found", None if found else hint)

    # Tenstorrent devices (sysfs only, never opens a card)
    tt_devs = scan_devices()
    if tt_devs:
        clocks = [d["aiclk_mhz"] for d in tt_devs if d["aiclk_mhz"] is not None]
        clk_str = f", aiclk={min(clocks)}..{max(clocks)} MHz" if clocks else ""
        add("tt_devices", "ok", f"{len(tt_devs)} device(s) under /dev/tenstorrent{clk_str}")
        if clocks and min(clocks) < _IDLE_AICLK_MHZ:
            add(
                "aiclk_guard",
                "warn",
                f"minimum AICLK is {min(clocks)} MHz, below the {_IDLE_AICLK_MHZ} MHz idle clock",
                "Run `tt-smi -s` to check chip clocks and reset wedged cards before timed runs.",
            )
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
    for tool, hint in [
        ("git", "Install git to clone and patch RELION 5."),
        ("cmake", "Install cmake (>= 3.16) to build RELION 5."),
        ("mpirun", "Install OpenMPI (mpirun) to run relion_refine_mpi."),
        ("ctffind", "Install CTFFIND5/4 for host-CPU CTF estimation."),
    ]:
        path = shutil.which(tool)
        add(tool, "ok" if path else "warn", path or "not found", None if path else hint)

    # relion_refine_mpi
    relion_bin = args.relion_bin or os.environ.get("RELION_REFINE_MPI") or shutil.which("relion_refine_mpi")
    has_relion = bool(relion_bin and Path(relion_bin).is_file())
    if has_relion:
        add("relion_refine_mpi", "ok", str(relion_bin))
    else:
        add(
            "relion_refine_mpi",
            "warn",
            "not found",
            "Run `tt-cryo build-relion --out ./relion-build` or pass --relion-bin PATH.",
        )

    # Conda mpirun vs system OpenMPI mismatch check
    mpirun_found = shutil.which("mpirun")
    mpi_mismatch = _check_mpirun_mismatch(mpirun_found, str(relion_bin) if has_relion else None)
    if mpi_mismatch:
        add("mpi_consistency", "warn", mpi_mismatch["message"], mpi_mismatch["fix"])

    # RELION external reconstruct / Blush hook
    ext_recons = os.environ.get("RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE")
    if ext_recons:
        ext_cmd = ext_recons.split()[0]
        ext_ok = Path(ext_cmd).is_file() or shutil.which(ext_cmd) is not None
        add(
            "blush_hook",
            "ok" if ext_ok else "warn",
            ext_recons if ext_ok else f"executable not found: {ext_cmd}",
            None if ext_ok else "Unset RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE or pass --blush to `tt-cryo refine`.",
        )
    else:
        add("blush_hook", "ok", "automatic via `tt-cryo refine --blush`")

    # Cached neural model weights (informational; auto-downloaded with SHA-256 on first run)
    cache_root = Path(os.environ.get("TT_CRYO_CACHE_DIR") or (Path.home() / ".cache" / "tt-cryo"))
    weights_dir = cache_root / "weights"
    cached_weights: list[str] = []
    if weights_dir.is_dir():
        cached_weights = sorted(
            str(p.relative_to(weights_dir))
            for p in weights_dir.rglob("*")
            if p.is_file() and p.stat().st_size > 0
        )
    add(
        "weights_cache",
        "ok",
        f"{len(cached_weights)} cached in {weights_dir}" if cached_weights else f"empty ({weights_dir}; auto-downloads on first run)",
    )

    has_ttnn = _has_package("ttnn")
    has_torch = _has_package("torch")
    has_dev = bool(tt_devs)
    neural_tt_ready = has_ttnn and has_torch and has_dev
    neural_cpu_ready = has_torch
    stages_ready = {
        "preprocess": bool(shutil.which("ctffind") or has_relion),
        "denoise": neural_tt_ready or neural_cpu_ready,
        "pick": neural_tt_ready or neural_cpu_ready,
        "rank": neural_tt_ready or neural_cpu_ready,
        "blush": neural_tt_ready or neural_cpu_ready,
        "classify2d": has_relion,
        "init_model": has_relion,
        "classify3d": has_relion,
        "refine": has_relion,
        "ttnn_device": neural_tt_ready,
    }

    errors = [c for c in checks if c["status"] == "error"]
    warnings = [c for c in checks if c["status"] == "warn"]
    overall = "error" if errors else ("warn" if warnings else "ok")
    exit_code = EXIT_PREFLIGHT if errors else EXIT_OK

    payload = {
        "status": overall,
        "version": __version__,
        "devices": tt_devs,
        "stages_ready": stages_ready,
        "cached_weights": cached_weights,
        "checks": checks,
    }
    lines = [f"tt-cryo doctor ({overall})"]
    for c in checks:
        tag = {"ok": "OK  ", "warn": "WARN", "error": "ERR "}[c["status"]]
        lines.append(f"  [{tag}] {c['name']}: {c['detail']}")
        if "fix" in c:
            lines.append(f"         fix: {c['fix']}")
    _emit("doctor", payload, args.json, lines, exit_code=exit_code, args=args)
    return exit_code


def _cmd_build_relion(args: argparse.Namespace) -> int:
    preset = args.preset
    out_dir = Path(args.out).resolve()
    jobs = args.jobs or max(1, (os.cpu_count() or 4) // 2)

    if out_dir.exists() and not args.force and not args.dry_run:
        msg = f"Output directory already exists: {out_dir} (pass --force to overwrite)."
        _emit(
            "build-relion",
            {"status": "error", "error": msg},
            args.json,
            [f"error: {msg}"],
            exit_code=EXIT_USAGE,
            error=msg,
            args=args,
        )
        return EXIT_USAGE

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
        steps.append(["make", "-C", str(build_dir), f"-j{jobs}", "refine", "refine_mpi"])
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
        lines = [f"tt-cryo build-relion (dry-run, preset={preset})"]
        if env_overrides:
            lines.append("  env: " + " ".join(f"{k}={v}" for k, v in env_overrides.items()))
        for cmd in steps:
            lines.append("  cmd: " + " ".join(cmd))
        lines.append(f"  out: {payload['binary']}")
        _emit("build-relion", payload, args.json, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    if out_dir.exists() and args.force:
        shutil.rmtree(out_dir)

    run_env = os.environ.copy()
    run_env.update(env_overrides)
    child_stdout = _child_stdout_for_json(args.json)
    for cmd in steps:
        try:
            rc = subprocess.call(cmd, env=run_env, stdout=child_stdout)
        except FileNotFoundError:
            err = f"Executable not found: {cmd[0]}. Install it or check PATH (pass --cmake PATH for cmake)."
            _emit(
                "build-relion",
                {"status": "error", "error": err, "command": cmd, "returncode": 127},
                args.json,
                [f"error: {err}"],
                exit_code=EXIT_PREFLIGHT,
                error=err,
                args=args,
            )
            return EXIT_PREFLIGHT
        if rc != 0:
            err = f"Command failed with exit code {rc}: {' '.join(cmd)}"
            _emit(
                "build-relion",
                {"status": "error", "error": err, "command": cmd, "returncode": rc},
                args.json,
                [f"error: {err}"],
                exit_code=EXIT_RUNTIME,
                error=err,
                args=args,
            )
            return EXIT_RUNTIME

    _emit("build-relion", payload, args.json, [f"Built {payload['binary']}"], exit_code=EXIT_OK, args=args)
    return EXIT_OK


def _parse_chips_arg(raw: str | None, fallback_chip: int) -> list[int]:
    if not raw:
        return [int(fallback_chip)]
    chips = [int(tok.strip()) for tok in str(raw).split(",") if tok.strip()]
    return chips or [int(fallback_chip)]


def _cmd_motioncorr(args: argparse.Namespace) -> int:
    child_stdout = _child_stdout_for_json(args.json)
    chips = _parse_chips_arg(getattr(args, "chips", None), int(args.chip))
    payload = run_motioncorr(
        args.input,
        args.out,
        backend=args.backend,
        patch_x=args.patch_x,
        patch_y=args.patch_y,
        bfactor=args.bfactor,
        dose_per_frame=args.dose_per_frame,
        bin_factor=args.bin_factor,
        pixel_size_angstrom=args.pixel_size,
        voltage_kv=args.voltage,
        device_id=chips[0],
        chips=chips,
        gain_path=args.gain,
        fmint_path=args.fmint,
        eer_grouping=args.eer_grouping,
        eer_sampling=args.eer_sampling,
        eer_threads=args.eer_threads,
        rot_gain=args.rot_gain,
        flip_gain=args.flip_gain,
        invert_gain=args.invert_gain,
        defect_file=args.defect_file,
        fm_ref=args.fm_ref,
        align_precision=args.align_precision,
        threads=args.threads,
        ranks=args.ranks,
        dry_run=args.dry_run,
        child_stdout=child_stdout,
    )
    ok = payload["status"] in ("ok", "dry-run")
    raw_rc = int(payload.get("returncode", 0 if ok else 1))
    if ok:
        exit_code = EXIT_OK
    elif raw_rc == 127 or "not found" in str(payload.get("error", "")).lower():
        exit_code = EXIT_PREFLIGHT
    else:
        exit_code = EXIT_RUNTIME
    lines = [f"tt-cryo motioncorr ({payload['status']}, backend={args.backend})"]
    if payload.get("command"):
        lines.append("  cmd: " + " ".join(payload["command"]))
    if payload.get("output_star"):
        tput = payload.get("throughput_movies_per_hr")
        tput_str = f", {tput:.0f} mov/hr" if tput else ""
        lines.append(f"  star: {payload['output_star']} ({len(payload.get('movies', []))} movies{tput_str})")
    if payload.get("error"):
        lines.append(f"  error: {payload['error']}")
    _emit("motioncorr", payload, args.json, lines, exit_code=exit_code, error=payload.get("error"), args=args)
    return exit_code


def _cmd_preprocess(args: argparse.Namespace) -> int:
    stage = args.stage
    child_stdout = _child_stdout_for_json(args.json)
    if stage == "motioncorr":
        payload = run_motioncorr(
            args.input,
            args.out,
            backend=getattr(args, "backend", "relion"),
            threads=args.threads,
            ranks=args.ranks,
            dry_run=args.dry_run,
            child_stdout=child_stdout,
        )
    elif stage == "ctf":
        payload = run_ctf(
            args.input,
            args.out,
            ctffind_exe=args.ctffind_exe,
            ranks=args.ranks,
            box_size=args.box_size,
            dry_run=args.dry_run,
            child_stdout=child_stdout,
        )
    elif stage == "extract":
        if not args.coords:
            msg = "--coords is required for --stage extract."
            _emit(
                "preprocess",
                {"status": "error", "stage": "extract", "error": msg},
                args.json,
                [f"error: {msg}"],
                exit_code=EXIT_USAGE,
                error=msg,
                args=args,
            )
            return EXIT_USAGE
        payload = run_extract(
            args.input,
            args.coords,
            args.out,
            extract_size=args.box_size,
            ranks=args.ranks,
            dry_run=args.dry_run,
            child_stdout=child_stdout,
        )
    else:
        msg = f"Unknown preprocess stage: {stage}"
        _emit(
            "preprocess",
            {"status": "error", "error": msg},
            args.json,
            [f"error: {msg}"],
            exit_code=EXIT_USAGE,
            error=msg,
            args=args,
        )
        return EXIT_USAGE

    ok = payload["status"] in ("ok", "dry-run")
    raw_rc = int(payload.get("returncode", 0 if ok else 1))
    if ok:
        exit_code = EXIT_OK
    elif raw_rc == 127 or "not found" in str(payload.get("error", "")).lower():
        exit_code = EXIT_PREFLIGHT
    else:
        exit_code = EXIT_RUNTIME
    lines = [
        f"tt-cryo preprocess ({payload['status']}, stage={stage})",
    ]
    if payload.get("command"):
        lines.append("  cmd: " + " ".join(payload["command"]))
    if payload.get("error"):
        lines.append(f"  error: {payload['error']}")
    _emit("preprocess", payload, args.json, lines, exit_code=exit_code, error=payload.get("error"), args=args)
    return exit_code


def _run_relion_stage(args: argparse.Namespace, stage: str, require_three_ranks: bool) -> int:
    relion_args = list(args.relion_args)
    if relion_args and relion_args[0] == "--":
        relion_args = relion_args[1:]

    if not relion_args:
        msg = f"Pass RELION arguments after `--`, e.g.: tt-cryo {stage} -- --i particles.star --o out/run ..."
        _emit(
            stage,
            {"status": "error", "stage": stage, "error": msg},
            args.json,
            [f"error: {msg}"],
            exit_code=EXIT_USAGE,
            error=msg,
            args=args,
        )
        return EXIT_USAGE

    if require_three_ranks and args.ranks < 3 and not args.allow_single_rank:
        msg = (
            f"--ranks {args.ranks} is too low for gold-standard 3D auto-refine "
            "(RELION requires >= 3 ranks: 1 leader + 2 half-set followers). "
            "Pass --allow-single-rank to override."
        )
        _emit(
            stage,
            {"status": "error", "stage": stage, "error": msg},
            args.json,
            [f"error: {msg}"],
            exit_code=EXIT_USAGE,
            error=msg,
            args=args,
        )
        return EXIT_USAGE

    default_bin = "relion_refine_mpi" if args.ranks > 1 else "relion_refine"
    relion_bin = args.relion_bin or os.environ.get("RELION_REFINE_MPI") or shutil.which(default_bin)
    relion_bin_exists = bool(
        relion_bin and (Path(str(relion_bin)).is_file() or shutil.which(str(relion_bin)) is not None)
    )
    if not relion_bin_exists:
        if args.dry_run:
            relion_bin = relion_bin or default_bin
        else:
            missing_desc = f"{default_bin} not found"
            if relion_bin:
                missing_desc = f"{default_bin} not found at '{relion_bin}'"
            msg = (
                f"{missing_desc}. Pass --relion-bin PATH, set RELION_REFINE_MPI, "
                "or run `tt-cryo build-relion --out ./relion-build`."
            )
            _emit(
                stage,
                {"status": "error", "stage": stage, "error": msg},
                args.json,
                [f"error: {msg}"],
                exit_code=EXIT_PREFLIGHT,
                error=msg,
                args=args,
            )
            return EXIT_PREFLIGHT

    # Always ensure --cpu is present so RELION enters src/acc/tt instead of silently running scalar CPU.
    injected_cpu = False
    if "--cpu" not in relion_args:
        relion_args = ["--cpu", *relion_args]
        injected_cpu = True

    if getattr(args, "blush", False) and "--external_reconstruct" not in relion_args:
        relion_args = [*relion_args, "--external_reconstruct"]

    if args.threads is not None and "--j" not in relion_args:
        relion_args = ["--j", str(args.threads), *relion_args]
    if args.pool is not None and "--pool" not in relion_args:
        relion_args = ["--pool", str(args.pool), *relion_args]

    if getattr(args, "vdam", False) and "--grad" not in relion_args:
        relion_args = ["--grad", *relion_args]

    # RELION's gradient (VDAM) algorithm refuses more than one rank.
    if "--grad" in relion_args:
        if args.ranks > 1 and not args.dry_run:
            msg = f"RELION VDAM (--grad) does not support MPI; {stage} needs --ranks 1."
            _emit(stage, {"status": "error", "stage": stage, "error": msg}, args.json, [f"error: {msg}"],
                  exit_code=EXIT_USAGE, error=msg, args=args)
            return EXIT_USAGE

    # relion_refine_mpi aborts with fewer than 2 ranks, so a single rank runs the serial program next to it.
    if args.ranks <= 1 and str(relion_bin).endswith("_mpi"):
        serial = str(relion_bin)[: -len("_mpi")]
        if Path(serial).is_file() or shutil.which(serial):
            relion_bin = serial

    # Input STAR preflight validation before launching RELION
    if not args.dry_run:
        in_star = _extract_relion_input_star(relion_args)
        if in_star:
            star_err = _validate_star_preflight(in_star, stage)
            if star_err:
                _emit(
                    stage,
                    {"status": "error", "stage": stage, "error": star_err},
                    args.json,
                    [f"error: {star_err}"],
                    exit_code=EXIT_USAGE,
                    error=star_err,
                    args=args,
                )
                return EXIT_USAGE

    preset = args.preset or _detect_default_preset()
    env_vars = dict(REFINE_PRESETS[preset])
    if args.backend:
        env_vars["TT_RELION_BACKEND"] = args.backend
    if preset != "cpu":
        env_vars.setdefault("TT_RELION_PYTHON", os.environ.get("TT_RELION_PYTHON") or sys.executable)
    if args.preset != "cpu" and "--denovo_3dref" in relion_args:
        env_vars.setdefault("TT_RELION_COARSE_HIFI4", "2")
    if getattr(args, "blush", False):
        env_vars["RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE"] = "tt-cryo blush"

    existing_py = os.environ.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if repo_str not in existing_py.split(os.pathsep):
        env_vars["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_py}" if existing_py else repo_str
    else:
        env_vars["PYTHONPATH"] = existing_py

    if args.ranks > 1:
        mpirun = args.mpirun or shutil.which("mpirun") or "mpirun"
        mpirun_exists = Path(str(mpirun)).is_file() or shutil.which(str(mpirun)) is not None
        if not args.dry_run and not mpirun_exists:
            msg = f"mpirun not found ('{mpirun}'). Install OpenMPI or pass --mpirun PATH."
            _emit(
                stage,
                {"status": "error", "stage": stage, "error": msg},
                args.json,
                [f"error: {msg}"],
                exit_code=EXIT_PREFLIGHT,
                error=msg,
                args=args,
            )
            return EXIT_PREFLIGHT
        if not args.dry_run:
            mpi_mismatch = _check_mpirun_mismatch(str(mpirun), str(relion_bin))
            if mpi_mismatch:
                msg = f"{mpi_mismatch['message']} {mpi_mismatch['fix']}"
                _emit(
                    stage,
                    {"status": "error", "stage": stage, "error": msg, "fix": mpi_mismatch["fix"]},
                    args.json,
                    [f"error: {msg}"],
                    exit_code=EXIT_PREFLIGHT,
                    error=msg,
                    args=args,
                )
                return EXIT_PREFLIGHT
        cmd: list[str] = [mpirun, "-n", str(args.ranks)]
        for key in sorted(env_vars.keys()):
            cmd.extend(["-x", key])
        cmd.append(str(relion_bin))
    else:
        cmd = [str(relion_bin)]
    cmd.extend(relion_args)

    warnings: list[str] = []
    if not args.dry_run and preset != "cpu":
        clocks = [d["aiclk_mhz"] for d in scan_devices() if d.get("aiclk_mhz") is not None]
        if clocks and min(clocks) < _IDLE_AICLK_MHZ:
            warn_msg = (
                f"Detected Blackhole AICLK {min(clocks)} MHz (below the {_IDLE_AICLK_MHZ} MHz idle clock). "
                "Run `tt-smi -s` or `tt-cryo doctor --json` before relying on timings."
            )
            warnings.append(warn_msg)
            if not args.json:
                print(f"warning: {warn_msg}", file=sys.stderr)

    payload: dict[str, Any] = {
        "status": "dry-run" if args.dry_run else "ok",
        "stage": stage,
        "preset": preset,
        "ranks": args.ranks,
        "injected_cpu_flag": injected_cpu,
        "env": env_vars,
        "command": cmd,
    }
    if warnings:
        payload["warnings"] = warnings
    if getattr(args, "blush", False):
        payload["blush"] = True

    if args.dry_run:
        lines = [f"tt-cryo {stage} (dry-run, preset={preset}, ranks={args.ranks})"]
        if injected_cpu:
            lines.append("  note: added --cpu automatically (required for src/acc/tt dispatch)")
        for k in sorted(env_vars.keys()):
            lines.append(f"  env: {k}={env_vars[k]}")
        lines.append("  cmd: " + " ".join(cmd))
        _emit(stage, payload, args.json, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    run_env = os.environ.copy()
    run_env.update(env_vars)
    child_stdout = _child_stdout_for_json(args.json)
    t0 = time.monotonic()
    rc = subprocess.call(cmd, env=run_env, stdout=child_stdout)
    wall_s = round(time.monotonic() - t0, 3)
    exit_code = EXIT_OK if rc == 0 else EXIT_RUNTIME
    if args.json:
        payload["returncode"] = rc
        payload["wall_s"] = wall_s
        if rc != 0:
            payload["status"] = "error"
            payload["error"] = f"{stage} exited with code {rc}"
        _emit(stage, payload, True, [], exit_code=exit_code, error=payload.get("error"), args=args)
    return exit_code


def _cmd_refine(args: argparse.Namespace) -> int:
    return _run_relion_stage(args, "refine", require_three_ranks=True)


def _cmd_classify2d(args: argparse.Namespace) -> int:
    return _run_relion_stage(args, "classify2d", require_three_ranks=False)


def _cmd_classify3d(args: argparse.Namespace) -> int:
    return _run_relion_stage(args, "classify3d", require_three_ranks=False)


def _cmd_init_model(args: argparse.Namespace) -> int:
    return _run_relion_stage(args, "init-model", require_three_ranks=False)


def _cmd_neural_stage(args: argparse.Namespace) -> int:
    stage = args.command
    mod_name, desc = _NEURAL_STAGE_BACKENDS[stage]
    # Check dependencies first: probing a submodule imports its parent package, which needs torch.
    missing = _missing_neural_deps(getattr(args, "backend", "ttnn"))
    backend_available = not missing and _has_package(mod_name)
    missing_msg = "; ".join(f"{pkg} not found ({hint})" for pkg, hint in missing)

    in_path = getattr(args, "input", None) or getattr(args, "star_file", None)
    payload: dict[str, Any] = {
        "status": "dry-run" if args.dry_run else ("ok" if backend_available else "error"),
        "stage": stage,
        "description": desc,
        "backend_module": mod_name,
        "backend_available": backend_available,
        "missing_dependencies": [pkg for pkg, _ in missing],
        "input": in_path,
        "out": getattr(args, "out", None),
        "chip": args.chip,
    }
    if hasattr(args, "backend"):
        payload["backend"] = args.backend

    if args.dry_run:
        lines = [
            f"tt-cryo {stage} (dry-run)",
            f"  backend: {mod_name} ({'ready' if backend_available else missing_msg or 'module not found'})",
            f"  input:   {in_path}",
            f"  out:     {getattr(args, 'out', None)}",
        ]
        _emit(stage, payload, args.json, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    if not backend_available:
        msg = f"{desc} cannot run: {missing_msg or f'module {mod_name} not found'}."
        payload["error"] = msg
        _emit(stage, payload, args.json, [f"error: {msg}"], exit_code=EXIT_PREFLIGHT, error=msg, args=args)
        return EXIT_PREFLIGHT

    if stage == "rank" and in_path:
        star_err = _validate_star_preflight(in_path, "rank")
        if star_err:
            payload["status"] = "error"
            payload["error"] = star_err
            _emit(stage, payload, args.json, [f"error: {star_err}"], exit_code=EXIT_USAGE, error=star_err, args=args)
            return EXIT_USAGE

    mod = importlib.import_module(mod_name)
    runner = getattr(mod, "run_cli", None)
    if not callable(runner):
        msg = f"{mod_name} does not expose a run_cli(args) entry point."
        payload["status"] = "error"
        payload["error"] = msg
        _emit(stage, payload, args.json, [f"error: {msg}"], exit_code=EXIT_PREFLIGHT, error=msg, args=args)
        return EXIT_PREFLIGHT
    try:
        return int(runner(args))
    except (FileNotFoundError, RuntimeError, ValueError, OSError, ImportError) as exc:
        msg = str(exc)
        exit_code = classify_exception(exc)
        payload["status"] = "error"
        payload["error"] = msg
        _emit(stage, payload, args.json, [f"error: {msg}"], exit_code=exit_code, error=msg, args=args)
        return exit_code


def _cmd_polish(args: argparse.Namespace) -> int:
    from .polish.bayesian import PolishConfig, polish_particles

    train_only = bool(args.train) and not bool(args.polish)
    mode = "train" if train_only else "polish"
    if args.params_file:
        try:
            values = [float(v) for v in Path(args.params_file).read_text(encoding="utf-8").split()]
            args.s_vel, args.s_div, args.s_acc = values
        except (OSError, ValueError) as exc:
            msg = f"--params-file {args.params_file}: expected three numbers 's_vel s_div s_acc' ({exc})"
            _emit("polish", {"status": "error", "stage": "polish", "error": msg}, args.json,
                  [f"error: {msg}"], exit_code=EXIT_PREFLIGHT, error=msg, args=args)
            return EXIT_PREFLIGHT
    payload: dict[str, Any] = {
        "status": "dry-run" if args.dry_run else "ok",
        "stage": "polish",
        "mode": mode,
        "input": args.input,
        "out": args.out,
        "movies_dir": args.movies_dir,
        "half1": args.half1,
        "half2": args.half2,
        "mask": args.mask,
        "backend": args.backend,
        "chip": args.chip,
        "params": {
            "s_vel": args.s_vel,
            "s_div": args.s_div,
            "s_acc": args.s_acc,
            "dose_per_frame": args.dose_per_frame,
        },
    }
    if args.dry_run:
        lines = [
            f"tt-cryo polish ({mode}, dry-run)",
            f"  input:   {args.input}",
            f"  out:     {args.out}",
            f"  backend: {args.backend} (chip={args.chip})",
            f"  prior:   s_vel={args.s_vel}, s_div={args.s_div}, s_acc={args.s_acc}",
        ]
        _emit("polish", payload, args.json, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    cfg = PolishConfig(
        s_vel=args.s_vel,
        s_div=args.s_div,
        s_acc=args.s_acc,
        dose_per_frame=args.dose_per_frame,
        pixel_size_a=args.pixel_size,
        backend=args.backend,
        chip=args.chip,
        precision=args.precision,
    )
    try:
        res = polish_particles(
            args.input,
            args.out,
            movies_dir=args.movies_dir,
            half1_map=args.half1,
            half2_map=args.half2,
            mask_map=args.mask,
            config=cfg,
            train_only=train_only,
            min_particles=args.min_particles,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        msg = str(exc)
        exit_code = classify_exception(exc)
        payload["status"] = "error"
        payload["error"] = msg
        _emit("polish", payload, args.json, [f"error: {msg}"], exit_code=exit_code, error=msg, args=args)
        return exit_code

    if train_only:
        qc = res.to_dict()
        payload["qc"] = qc
        lines = [
            f"Trained polishing prior on {qc['n_particles']} particles ({qc['n_frames']} frames) in {qc['elapsed_s']:.2f}s",
            f"  s_vel={qc['s_vel']:.4f}, s_div={qc['s_div']:.1f}, s_acc={qc['s_acc']:.4f}, aiclk={qc['aiclk_mhz']} MHz",
        ]
    else:
        qc = res.to_qc_dict()
        payload["qc"] = qc
        bf = qc["bfactor_summary"]
        lines = [
            f"Polished {qc['n_particles']} particles ({qc['n_frames']} frames, box={qc['box_size']}) in {qc['elapsed_s']:.2f}s",
            f"  trajectory RMS: {qc['mean_trajectory_rms_px']:.4f} px, B-factor mean: {bf['mean']:.1f} A^2, aiclk: {qc['aiclk_mhz']} MHz",
            f"  output: {qc['shiny_star']}",
        ]
    _emit("polish", payload, args.json, lines, exit_code=EXIT_OK, args=args)
    return EXIT_OK


def _cmd_ctf_refine(args: argparse.Namespace) -> int:
    from .polish.ctf_refine import CtfRefineConfig, refine_ctf

    fit_any = args.fit_defocus or args.fit_beamtilt or args.fit_aberrations or args.fit_aniso_mag
    fit_defocus = bool(args.fit_defocus) or not fit_any
    payload: dict[str, Any] = {
        "status": "dry-run" if args.dry_run else "ok",
        "stage": "ctf-refine",
        "input": args.input,
        "out": args.out,
        "half1": args.half1,
        "half2": args.half2,
        "mask": args.mask,
        "backend": args.backend,
        "chip": args.chip,
        "modes": {
            "fit_defocus": fit_defocus,
            "fit_beamtilt": bool(args.fit_beamtilt),
            "fit_aberrations": bool(args.fit_aberrations),
            "fit_aniso_mag": bool(args.fit_aniso_mag),
        },
    }
    if args.dry_run:
        active = [k for k, v in payload["modes"].items() if v]
        lines = [
            "tt-cryo ctf-refine (dry-run)",
            f"  input:   {args.input}",
            f"  out:     {args.out}",
            f"  backend: {args.backend} (chip={args.chip})",
            f"  modes:   {', '.join(active)}",
        ]
        _emit("ctf-refine", payload, args.json, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    if not args.half1:
        msg = "--half1 is required to execute ctf-refine (use --dry-run to preview)."
        payload["status"] = "error"
        payload["error"] = msg
        _emit("ctf-refine", payload, args.json, [f"error: {msg}"], exit_code=EXIT_USAGE, error=msg, args=args)
        return EXIT_USAGE

    cfg = CtfRefineConfig(
        fit_defocus=fit_defocus,
        fit_beamtilt=bool(args.fit_beamtilt),
        fit_aberrations=bool(args.fit_aberrations),
        fit_aniso_mag=bool(args.fit_aniso_mag),
        defocus_range_a=args.defocus_range,
        min_res_a=args.min_res,
        max_res_a=args.max_res,
        pixel_size_a=args.pixel_size,
        voltage_kv=args.voltage,
        cs_mm=args.cs,
        amp_contrast=args.amp_contrast,
        backend=args.backend,
        chip=args.chip,
        precision=args.precision,
    )
    try:
        res = refine_ctf(
            args.input,
            args.out,
            half1_map=args.half1,
            half2_map=args.half2,
            mask_map=args.mask,
            config=cfg,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        msg = str(exc)
        exit_code = classify_exception(exc)
        payload["status"] = "error"
        payload["error"] = msg
        _emit("ctf-refine", payload, args.json, [f"error: {msg}"], exit_code=exit_code, error=msg, args=args)
        return exit_code

    qc = res.to_qc_dict()
    payload["qc"] = qc
    lines = [
        f"Refined CTF for {qc['n_particles']} particles (box={qc['box_size']}) in {qc['elapsed_s']:.2f}s",
        f"  defocus shift RMS: {qc['defocus_shift_rms_a']:.2f} A, beam tilt: ({qc['beam_tilt_mrad'][0]:.4f}, {qc['beam_tilt_mrad'][1]:.4f}) mrad, aniso mag: {qc['aniso_mag_pct']:.3f}%, aiclk: {qc['aiclk_mhz']} MHz",
        f"  output: {qc['output_star']}",
    ]
    _emit("ctf-refine", payload, args.json, lines, exit_code=EXIT_OK, args=args)
    return EXIT_OK


def _cmd_run(args: argparse.Namespace) -> int:
    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    preset = args.preset or _detect_default_preset()
    try:
        plan = plan_pipeline(
            args.input,
            args.out,
            stages=stages,
            preset=preset,
            blush=args.blush,
            chip=args.chip,
            relion_bin=args.relion_bin,
            threads=args.threads,
            ranks=args.ranks,
            particle_diameter=args.particle_diameter,
            ref=args.ref,
            movies_dir=args.movies_dir,
            n_classes2d=args.classes_2d,
            n_classes3d=args.classes_3d,
            sym=args.sym,
            ini_high=args.ini_high,
        )
    except ValueError as exc:
        msg = str(exc)
        _emit("run", {"status": "error", "error": msg}, args.json, [f"error: {msg}"], exit_code=EXIT_USAGE, error=msg, args=args)
        return EXIT_USAGE

    payload: dict[str, Any] = {
        "status": "dry-run" if args.dry_run else "ok",
        **plan.to_dict(),
    }
    if args.dry_run:
        lines = [f"tt-cryo run (dry-run, preset={preset}, steps={len(plan.steps)})"]
        for step in plan.steps:
            lines.append(f"  [{step.device:9s}] {step.stage}: {' '.join(step.command)}")
        _emit("run", payload, args.json, lines, exit_code=EXIT_OK, args=args)
        return EXIT_OK

    progress_stream = sys.stderr if args.json else sys.stdout
    child_stdout = _child_stdout_for_json(args.json)
    rc, results, err = run_pipeline(
        plan,
        resume=args.resume,
        progress_stream=progress_stream,
        child_stdout=child_stdout,
    )
    payload["results"] = [r.to_dict() for r in results]
    payload["executed"] = [r.stage for r in results if not r.resumed and r.status == "ok"]
    payload["skipped_resumed"] = [r.stage for r in results if r.resumed]
    if rc != 0:
        exit_code = EXIT_USAGE if rc == EXIT_USAGE else EXIT_RUNTIME
        payload["status"] = "error"
        payload["error"] = err
        if results:
            payload["failed_stage"] = results[-1].stage
        payload["returncode"] = rc
        _emit("run", payload, args.json, [f"error: {err}"], exit_code=exit_code, error=err, args=args)
        return exit_code

    _emit(
        "run",
        payload,
        args.json,
        [
            f"Completed {len(results)} pipeline stage(s) in {args.out} "
            f"({len(payload['executed'])} executed, {len(payload['skipped_resumed'])} skipped_resumed)"
        ],
        exit_code=EXIT_OK,
        args=args,
    )
    return EXIT_OK


def _cmd_live(args: argparse.Namespace) -> int:
    from tt_cryo.live import run_live_cli

    return int(run_live_cli(args))


def _add_relion_subparser(
    sub: argparse._SubParsersAction[AXArgumentParser],
    name: str,
    help_text: str,
    default_ranks: int,
    func: Any,
    with_blush: bool = False,
    with_vdam: bool = False,
) -> None:
    p = sub.add_parser(name, help=help_text)
    p.add_argument("--relion-bin", help="Path to relion_refine_mpi / relion_refine (or set RELION_REFINE_MPI).")
    p.add_argument("--mpirun", help="Path to mpirun executable.")
    p.add_argument("--ranks", type=int, default=default_ranks, help=f"MPI rank count (default: {default_ranks}).")
    p.add_argument("--threads", type=int, help="Convenience alias for RELION --j.")
    p.add_argument("--pool", type=int, help="Convenience alias for RELION --pool.")
    p.add_argument(
        "--preset",
        choices=sorted(REFINE_PRESETS.keys()),
        default=None,
        help="Runtime preset: galaxy (>=16 chips), workstation (1-15 chips), or cpu (0 chips). Auto-selected if omitted.",
    )
    p.add_argument("--backend", choices=["ttnn", "torch"], help="Override TT_RELION_BACKEND.")
    p.add_argument("--allow-single-rank", action="store_true", help="Allow --ranks < 3 for refine.")
    if with_blush:
        p.add_argument("--blush", action="store_true", help="Enable Blush 3D U-Net external regularization.")
    if with_vdam:
        p.add_argument("--vdam", action="store_true", help="Enable VDAM gradient algorithm (--grad).")
    p.add_argument("--dry-run", action="store_true", help="Print the command without executing.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p.add_argument("relion_args", nargs=argparse.REMAINDER, help="Arguments passed to RELION after `--`.")
    p.set_defaults(func=func)


def build_parser() -> AXArgumentParser:
    parser = AXArgumentParser(
        prog="tt-cryo",
        description="Fast, commercial-safe cryo-EM platform for Tenstorrent hardware.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"tt-cryo {__version__}")
    parser.add_argument(
        "--help-json",
        action="store_true",
        help="Emit machine-readable CLI schema as JSON and exit.",
    )

    sub = parser.add_subparsers(dest="command", required=True, parser_class=AXArgumentParser)

    p_info = sub.add_parser("info", help="Show version, paths, presets, and headline benchmarks.")
    p_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_info.set_defaults(func=_cmd_info)

    p_doc = sub.add_parser("doctor", help="Check Python, ttnn, devices, CPU driver, and external binaries.")
    p_doc.add_argument("--relion-bin", help="Path to relion_refine_mpi binary to check.")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_schema = sub.add_parser(
        "schema",
        help="Emit machine-readable CLI schema, options, I/O contracts, exit codes, and JSON envelope spec.",
    )
    p_schema.add_argument(
        "subcommand_name",
        nargs="?",
        default=None,
        help="Optional subcommand to inspect in detail (omit for full CLI schema).",
    )
    p_schema.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_schema.set_defaults(func=_cmd_schema)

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

    p_mc = sub.add_parser("motioncorr", help="Run Tenstorrent/CPU MotionCor3 patch-based movie motion correction.")
    p_mc.add_argument("--i", "--movies", dest="input", required=True, help="Input movie (.eer/.tif/.tiff/.mrc/.mrcs), directory, or movies STAR file.")
    p_mc.add_argument("--o", "--out", dest="out", required=True, help="Output directory for aligned sums and STAR metadata.")
    p_mc.add_argument("--backend", choices=["blackhole", "cpu", "relion"], default="blackhole", help="Execution backend (default: blackhole).")
    p_mc.add_argument("--patch-x", type=int, default=5, help="Local patch grid columns (default: 5; 1 for global-only).")
    p_mc.add_argument("--patch-y", type=int, default=5, help="Local patch grid rows (default: 5; 1 for global-only).")
    p_mc.add_argument("--bfactor", type=float, default=150.0, help="Gaussian lowpass B-factor for alignment (default: 150.0).")
    p_mc.add_argument("--dose-per-frame", type=float, default=None, help="Electron dose per frame in e-/A^2 for dose weighting.")
    p_mc.add_argument("--pixel-size", type=float, default=1.0, help="Pixel size in Angstroms (default: 1.0).")
    p_mc.add_argument("--voltage", type=float, default=300.0, help="Microscope accelerating voltage in kV (default: 300.0).")
    p_mc.add_argument("--bin-factor", type=int, default=1, help="Output Fourier binning factor (default: 1).")
    p_mc.add_argument("--gain", default=None, help="Optional gain reference (.mrc/.gain/.tif/.dm4).")
    p_mc.add_argument("--rot-gain", type=int, default=0, help="Gain rotation (0/90/180/270 deg or MotionCor3 0/1/2/3 CCW 90-deg steps).")
    p_mc.add_argument("--flip-gain", type=int, choices=[0, 1, 2], default=0, help="Gain flip (0=none, 1=upside-down, 2=left-right).")
    p_mc.add_argument("--invert-gain", action=argparse.BooleanOptionalAction, default=None, help="Invert gain reference (default: auto, True for .eer, False for .mrc/.tif).")
    p_mc.add_argument("--defect-file", default=None, help="Optional camera defect file (MotionCor3 text or MRC/TIFF mask).")
    p_mc.add_argument("--fmint", default=None, help="MotionCor3 FmIntFile path for EER frame fractionation and per-frame doses.")
    p_mc.add_argument("--eer-grouping", type=int, default=None, help="Raw EER frames per fraction (used if --fmint is omitted).")
    p_mc.add_argument("--eer-sampling", type=int, choices=[1, 2], default=1, help="EER rendering upsampling (1=4k, 2=8k; default: 1).")
    p_mc.add_argument("--eer-threads", type=int, default=4, help="Host CPU decode threads per worker for EER decoding (default: 4).")
    p_mc.add_argument("--fm-ref", default="0", help="Reference frame: 0 (first), middle (N//2), -1 (MotionCor3 native), or frame index.")
    p_mc.add_argument("--align-precision", choices=["fp32", "fast"], default="fp32", help="XCF alignment precision on Blackhole (default: fp32 Ozaki).")
    p_mc.add_argument("--chip", type=int, default=0, help="Tenstorrent device index (default: 0).")
    p_mc.add_argument("--chips", default=None, help="Comma-separated Blackhole chips for multi-chip streaming (e.g. 0,1,2,3).")
    p_mc.add_argument("--threads", type=int, default=4, help="CPU worker threads for relion backend (default: 4).")
    p_mc.add_argument("--ranks", type=int, default=1, help="MPI rank count for relion backend (default: 1).")
    p_mc.add_argument("--dry-run", action="store_true", help="Print plan without executing.")
    p_mc.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_mc.set_defaults(func=_cmd_motioncorr)

    p_pre = sub.add_parser("preprocess", help="Run host-CPU preprocessing (MotionCorr, CTFFIND, particle extraction).")
    p_pre.add_argument("--stage", choices=["motioncorr", "ctf", "extract"], required=True, help="Preprocessing stage.")
    p_pre.add_argument("--backend", choices=["relion", "blackhole", "cpu"], default="relion", help="MotionCorr backend (default: relion).")
    p_pre.add_argument("--i", dest="input", required=True, help="Input STAR file (movies or micrographs).")
    p_pre.add_argument("--coords", help="Coordinates STAR file (required for --stage extract).")
    p_pre.add_argument("--o", dest="out", required=True, help="Output directory.")
    p_pre.add_argument("--threads", type=int, default=4, help="CPU worker threads (default: 4).")
    p_pre.add_argument("--ranks", type=int, default=1, help="MPI rank count (default: 1).")
    p_pre.add_argument("--box-size", type=int, default=256, help="Box size in pixels (default: 256).")
    p_pre.add_argument("--ctffind-exe", help="Path to ctffind executable.")
    p_pre.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p_pre.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_pre.set_defaults(func=_cmd_preprocess)

    _add_relion_subparser(sub, "refine", "Launch RELION-5 3D auto-refinement on Tenstorrent.", 3, _cmd_refine, with_blush=True)
    _add_relion_subparser(sub, "classify2d", "Launch RELION-5 2D classification (EM/VDAM) on Tenstorrent.", 1, _cmd_classify2d, with_vdam=True)
    _add_relion_subparser(sub, "classify3d", "Launch RELION-5 3D classification on Tenstorrent.", 1, _cmd_classify3d)
    _add_relion_subparser(sub, "init-model", "Launch RELION-5 ab-initio 3D InitialModel on Tenstorrent.", 1, _cmd_init_model, with_vdam=True)

    for stage_name, (_, desc) in _NEURAL_STAGE_BACKENDS.items():
        p_nn = sub.add_parser(stage_name, help=f"{desc} on Tenstorrent hardware.")
        if stage_name == "blush":
            p_nn.add_argument("star_file", nargs="?", default=None, help="Optional RELION external_reconstruct.star file.")
            p_nn.add_argument("--i", "--in-map", dest="input", help="Input 3D MRC map or RELION STAR file.")
            p_nn.add_argument("--o", "--out-map", dest="out", help="Output denoised 3D MRC map.")
            p_nn.add_argument("--backend", choices=["ttnn", "torch"], default="ttnn", help="Execution backend (default: ttnn).")
            p_nn.add_argument("--model-name", default="v1.0", help="Blush checkpoint name or path (default: v1.0).")
            p_nn.add_argument("--strides", type=int, default=20, help="Sliding-window stride in voxels (default: 20).")
            p_nn.add_argument("--voxel-size", type=float, default=None, help="Override input voxel size in Angstroms.")
            p_nn.add_argument("--resample", action="store_true", help="Fourier-resample standalone MRC to model 1.5 A voxel size.")
        elif stage_name == "pick":
            p_nn.add_argument("--micrographs", "--i", dest="input", required=True, help="Input micrographs directory, MRC, or STAR file.")
            p_nn.add_argument("--out", "--o", dest="out", required=True, help="Output directory for RELION coordinate STAR files.")
            p_nn.add_argument("--backend", choices=["ttnn", "torch"], default="ttnn", help="Execution backend (default: ttnn).")
            p_nn.add_argument("--model", choices=["resnet8_u64", "resnet8_u32"], default="resnet8_u64", help="Topaz pretrained model (default: resnet8_u64).")
            p_nn.add_argument("--mode", choices=["strided", "dense"], default="strided", help="Scoring mode: strided (fast) or dense (exact fill).")
            p_nn.add_argument("--scale", type=int, default=4, help="Fourier downsampling factor (default: 4).")
            p_nn.add_argument("--threshold", type=float, default=0.0, help="Log-likelihood pick score threshold (default: 0.0).")
            p_nn.add_argument("--radius", type=int, default=8, help="NMS exclusion radius in downsampled pixels (default: 8).")
        elif stage_name == "denoise":
            p_nn.add_argument("--micrographs", "--i", dest="input", required=True, help="Input micrographs directory, MRC, or STAR file.")
            p_nn.add_argument("--out", "--o", dest="out", required=True, help="Output directory for denoised MRC files.")
            p_nn.add_argument("--backend", choices=["ttnn", "torch"], default="ttnn", help="Execution backend (default: ttnn).")
            p_nn.add_argument("--model", choices=["unet", "unet-small"], default="unet", help="Topaz-Denoise model (default: unet).")
            p_nn.add_argument("--patch-size", type=int, default=1024, help="Interior tile size, multiple of 32 (default: 1024).")
            p_nn.add_argument("--padding", type=int, default=128, help="Reflect-padded halo per patch, multiple of 32 (default: 128).")
        elif stage_name == "rank":
            p_nn.add_argument("--optimiser", "--i", dest="input", required=True, help="Input optimiser.star, model.star, or Class2D/Select directory.")
            p_nn.add_argument("--out", "--o", dest="out", required=True, help="Output directory for ranked/selected STAR files.")
            p_nn.add_argument("--min-score", type=float, default=0.5, help="Minimum class score threshold for selection (default: 0.5).")
            p_nn.add_argument("--backend", choices=["ttnn", "torch"], default="ttnn", help="Execution backend (default: ttnn).")
        p_nn.add_argument("--chip", type=int, default=0, help="Tenstorrent device index (default: 0).")
        p_nn.add_argument("--dry-run", action="store_true", help="Print plan without executing.")
        p_nn.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
        p_nn.set_defaults(func=_cmd_neural_stage)

    p_pol = sub.add_parser("polish", help="Tenstorrent-accelerated Bayesian Polishing (RELION-5 compatible).")
    p_pol.add_argument("--i", dest="input", required=True, help="Input particles STAR file.")
    p_pol.add_argument("--o", dest="out", required=True, help="Output directory for shiny.star, .mrcs, and tracks.star.")
    p_pol.add_argument("--movies-dir", help="Directory containing raw movie stacks (default: input STAR directory).")
    p_pol.add_argument("--half1", help="Half-map 1 MRC for gold-standard reference projections.")
    p_pol.add_argument("--half2", help="Half-map 2 MRC for gold-standard reference projections.")
    p_pol.add_argument("--mask", help="Optional 3D solvent mask MRC.")
    p_pol.add_argument("--train", action="store_true", help="Optimize s_vel, s_div, s_acc hyperparameters on a particle subset.")
    p_pol.add_argument("--polish", action="store_true", help="Run full trajectory refinement and dose-weighted re-extraction.")
    p_pol.add_argument("--s-vel", type=float, default=0.2, help="Velocity prior sigma in A/(e-/A^2) (default: 0.2).")
    p_pol.add_argument("--s-div", type=float, default=5000.0, help="Spatial divergence length scale in A (default: 5000).")
    p_pol.add_argument("--s-acc", type=float, default=2.0, help="Acceleration prior sigma in A/(e-/A^2) (default: 2.0).")
    p_pol.add_argument("--params-file", help="opt_params_all_groups.txt written by --train; overrides --s-vel, --s-div, --s-acc.")
    p_pol.add_argument("--dose-per-frame", type=float, default=1.0, help="Electron dose per movie frame in e-/A^2 (default: 1.0).")
    p_pol.add_argument("--pixel-size", type=float, default=1.0, help="Fallback pixel size in A/px if absent in optics table (default: 1.0).")
    p_pol.add_argument("--min-particles", type=int, default=1000, help="Particle count for --train subset (default: 1000).")
    p_pol.add_argument("--precision", choices=["fast", "fp32"], default="fast", help="Blackhole FFT precision mode (default: fast).")
    p_pol.add_argument("--backend", choices=["tt", "cpu"], default="tt", help="Execution backend: tt (Blackhole) or cpu (default: tt).")
    p_pol.add_argument("--chip", type=int, default=0, help="Tenstorrent Blackhole chip index (default: 0).")
    p_pol.add_argument("--dry-run", action="store_true", help="Print plan without executing.")
    p_pol.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_pol.set_defaults(func=_cmd_polish)

    p_ctf = sub.add_parser("ctf-refine", help="Tenstorrent-accelerated CTF Refinement (defocus, aberrations, aniso mag).")
    p_ctf.add_argument("--i", dest="input", required=True, help="Input particles STAR file.")
    p_ctf.add_argument("--o", dest="out", required=True, help="Output directory for particles_ctf_refine.star.")
    p_ctf.add_argument("--half1", help="Half-map 1 MRC for gold-standard reference projections.")
    p_ctf.add_argument("--half2", help="Half-map 2 MRC for gold-standard reference projections.")
    p_ctf.add_argument("--mask", help="Optional 3D solvent mask MRC.")
    p_ctf.add_argument("--fit-defocus", action="store_true", help="Refine per-particle defocus (rlnDefocusU/V).")
    p_ctf.add_argument("--fit-beamtilt", action="store_true", help="Estimate beam tilt (rlnBeamTiltX/Y and odd Zernike).")
    p_ctf.add_argument("--fit-aberrations", action="store_true", help="Estimate odd and even Zernike aberrations (trefoil, Cs, tetrafoil).")
    p_ctf.add_argument("--fit-aniso-mag", action="store_true", help="Estimate 2x2 anisotropic magnification matrix (rlnMagMat00..11).")
    p_ctf.add_argument("--defocus-range", type=float, default=1000.0, help="Per-particle defocus search range in A (default: 1000).")
    p_ctf.add_argument("--min-res", type=float, default=30.0, help="Low-resolution cutoff in A (default: 30).")
    p_ctf.add_argument("--max-res", type=float, default=None, help="Optional high-resolution cutoff in A.")
    p_ctf.add_argument("--pixel-size", type=float, default=1.0, help="Fallback pixel size in A/px (default: 1.0).")
    p_ctf.add_argument("--voltage", type=float, default=300.0, help="Microscope voltage in kV (default: 300).")
    p_ctf.add_argument("--cs", type=float, default=2.7, help="Spherical aberration Cs in mm (default: 2.7).")
    p_ctf.add_argument("--amp-contrast", type=float, default=0.1, help="Amplitude contrast Q0 (default: 0.1).")
    p_ctf.add_argument("--precision", choices=["fast", "fp32"], default="fast", help="Blackhole FFT precision mode (default: fast).")
    p_ctf.add_argument("--backend", choices=["tt", "cpu"], default="tt", help="Execution backend: tt (Blackhole) or cpu (default: tt).")
    p_ctf.add_argument("--chip", type=int, default=0, help="Tenstorrent Blackhole chip index (default: 0).")
    p_ctf.add_argument("--dry-run", action="store_true", help="Print plan without executing.")
    p_ctf.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_ctf.set_defaults(func=_cmd_ctf_refine)

    p_run = sub.add_parser("run", help="Run the STAR-native end-to-end cryo-EM pipeline.")
    p_run.add_argument("--i", dest="input", required=True, help="Input STAR file (movies, micrographs, or particles).")
    p_run.add_argument("--o", dest="out", required=True, help="Output pipeline directory.")
    p_run.add_argument(
        "--stages",
        help=f"Comma-separated subset of stages (default: all: {','.join(STAGES)}).",
    )
    p_run.add_argument(
        "--preset",
        choices=sorted(REFINE_PRESETS.keys()),
        default=None,
        help="Runtime preset for RELION stages (auto-selected from detected chips if omitted).",
    )
    p_run.add_argument("--particle-diameter", type=float, help="Particle mask diameter in Angstrom (required for RELION stages).")
    p_run.add_argument("--ref", help="3D reference map for classify3d/refine when init-model is not in --stages.")
    p_run.add_argument("--movies-dir", help="Directory with raw movie stacks (required for polish).")
    p_run.add_argument("--classes-2d", type=int, default=50, help="2D classes (default: 50).")
    p_run.add_argument("--classes-3d", type=int, default=3, help="3D classes (default: 3).")
    p_run.add_argument("--sym", default="C1", help="Point group for classify3d and refine (default: C1).")
    p_run.add_argument("--ini-high", type=float, default=40.0, help="Low-pass for the 3D reference in Angstrom (default: 40).")
    p_run.add_argument("--blush", action="store_true", help="Enable Blush regularization during refine.")
    p_run.add_argument("--chip", type=int, default=0, help="Tenstorrent device index for neural stages (default: 0).")
    p_run.add_argument("--relion-bin", help="Path to relion_refine_mpi / relion_refine for RELION stages.")
    p_run.add_argument("--threads", type=int, help="Host CPU thread count for RELION stages (--j).")
    p_run.add_argument("--ranks", type=int, help="MPI rank count for RELION stages.")
    p_run.add_argument("--resume", action="store_true", help="Skip completed stages with valid receipts and outputs.")
    p_run.add_argument("--dry-run", action="store_true", help="Print the pipeline plan without executing.")
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_run.set_defaults(func=_cmd_run)

    p_live = sub.add_parser(
        "live",
        help="Microscope-side on-the-fly cryo-EM streaming pipeline and local web QC dashboard.",
    )
    p_live.add_argument(
        "live_action",
        nargs="?",
        choices=["start", "status", "pause", "resume", "export-star"],
        default="start",
        help="Action: start (default), status, pause, resume, or export-star.",
    )
    p_live.add_argument("--watch", help="Directory to watch for incoming EER/TIFF/MRC movies.")
    p_live.add_argument("--out", "--o", dest="out", help="Output directory for live state, micrographs, and STAR files.")
    p_live.add_argument("--pixel-size", type=float, default=1.0, help="Detector pixel size in Angstroms (default: 1.0).")
    p_live.add_argument("--voltage", type=float, default=300.0, help="Microscope voltage in kV (default: 300).")
    p_live.add_argument("--cs", type=float, default=2.7, help="Spherical aberration Cs in mm (default: 2.7).")
    p_live.add_argument("--dose", type=float, default=40.0, help="Total electron dose in e-/A^2 (default: 40.0).")
    p_live.add_argument(
        "--devices",
        default="0,1,2,3",
        help="Comma-separated Blackhole chip indices for lane partitioning (default: 0,1,2,3; use 'cpu' for CPU-only).",
    )
    p_live.add_argument("--host", default="127.0.0.1", help="Dashboard HTTP bind host (default: 127.0.0.1).")
    p_live.add_argument("--port", type=int, default=8765, help="Dashboard HTTP port (default: 8765).")
    p_live.add_argument("--url", help="Target live dashboard URL for status/pause/resume/export-star controls.")
    p_live.add_argument(
        "--small-particle",
        action="store_true",
        help="Enable <100 kDa denoise-assisted preset (Topaz-Denoise + tighter diameter/QC thresholds).",
    )
    p_live.add_argument("--denoise", action="store_true", help="Run Topaz-Denoise before particle picking.")
    p_live.add_argument("--box-size", type=int, default=256, help="Particle box size in pixels (default: 256).")
    p_live.add_argument("--particle-diameter", type=float, default=180.0, help="Particle diameter in Angstroms (default: 180).")
    p_live.add_argument(
        "--class2d-min-particles",
        type=int,
        default=500,
        help="Minimum QC-passing particles before first Class2D round (default: 500).",
    )
    p_live.add_argument(
        "--class2d-interval-particles",
        type=int,
        default=500,
        help="New particles required between subsequent Class2D rounds (default: 500).",
    )
    p_live.add_argument(
        "--rank-threshold",
        type=float,
        default=0.5,
        help="ClassRanker minimum score threshold for Round 2+ selection (default: 0.5).",
    )
    p_live.add_argument("--poll-interval", type=float, default=1.0, help="Watcher poll interval in seconds (default: 1.0).")
    p_live.add_argument(
        "--stable-seconds",
        type=float,
        default=2.0,
        help="Seconds a movie file size must stay unchanged before processing (default: 2.0).",
    )
    p_live.add_argument(
        "--backend",
        choices=["auto", "ttnn", "torch", "cpu"],
        default="auto",
        help="Execution backend for neural stages (default: auto).",
    )
    p_live.add_argument("--gain", default=None, help="Optional gain reference (.mrc/.gain/.tif/.dm4) for live MotionCorr.")
    p_live.add_argument("--rot-gain", type=int, default=0, help="Gain rotation (0/90/180/270 deg or MotionCor3 0/1/2/3).")
    p_live.add_argument("--flip-gain", type=int, choices=[0, 1, 2], default=0, help="Gain flip (0=none, 1=upside-down, 2=left-right).")
    p_live.add_argument("--defect-file", default=None, help="Optional camera defect file for live MotionCorr.")
    p_live.add_argument("--fmint", default=None, help="Optional MotionCor3 FmIntFile for live EER fractionation.")
    p_live.add_argument("--eer-grouping", type=int, default=None, help="Raw EER frames per fraction (default: auto).")
    p_live.add_argument("--eer-sampling", type=int, choices=[1, 2], default=1, help="EER rendering upsampling (1=4k, 2=8k).")
    p_live.add_argument("--max-seconds", type=float, default=None, help="Optional duration limit before clean exit.")
    p_live.add_argument("--dry-run", action="store_true", help="Print live lane plan and configuration without starting.")
    p_live.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_live.set_defaults(func=_cmd_live)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    as_json = wants_json(raw_argv)
    if as_json:
        redirect_c_stdout_to_stderr_for_json()
    parser = build_parser()

    # Global or per-subcommand --help-json bypasses required argument validation
    pre_dd = raw_argv[: raw_argv.index("--")] if "--" in raw_argv else raw_argv
    if "--help-json" in pre_dd:
        sub_tok = detect_subcommand([t for t in pre_dd if t != "--help-json"])
        target = None if sub_tok in ("cli", "schema") else sub_tok
        try:
            spec = introspect_parser(parser, subcommand=target)
        except ValueError as exc:
            msg = str(exc)
            _emit("schema", {"status": "error", "error": msg}, True, [], exit_code=EXIT_USAGE, error=msg)
            return EXIT_USAGE
        _emit("schema", spec, True, [], exit_code=EXIT_OK)
        return EXIT_OK

    try:
        args = parser.parse_args(raw_argv)
        return int(args.func(args))
    except AXParseError as exc:
        cmd_name = exc.command if exc.command != "cli" else detect_subcommand(raw_argv)
        if as_json:
            _emit(
                cmd_name,
                {"status": "error", "error": exc.message},
                True,
                [],
                exit_code=EXIT_USAGE,
                error=exc.message,
            )
        else:
            print(f"error: {exc.message}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:
        cmd_name = detect_subcommand(raw_argv)
        exit_code = classify_exception(exc)
        msg = f"{type(exc).__name__}: {exc}"
        if as_json:
            _emit(
                cmd_name,
                {"status": "error", "error": msg},
                True,
                [],
                exit_code=exit_code,
                error=msg,
            )
        else:
            print(f"error: {msg}", file=sys.stderr)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
