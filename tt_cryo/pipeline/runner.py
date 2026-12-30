"""STAR-native pipeline planner and runner connecting CPU preprocessing to Blackhole stages."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TextIO

from tt_cryo.ax import (
    AX_SCHEMA_VERSION,
    EXIT_OK,
    EXIT_USAGE,
    dumps_strict_json,
    evaluate_qc,
)
from tt_cryo.io.star import read_star

RECEIPT_FILENAME = ".tt_cryo_receipt.json"

STAGES: tuple[str, ...] = (
    "motioncorr",
    "ctf",
    "denoise",
    "pick",
    "extract",
    "classify2d",
    "rank",
    "init-model",
    "classify3d",
    "refine",
    "ctf-refine",
    "polish",
)

ALL_STAGES: tuple[str, ...] = (*STAGES, "blush")

_PREPROCESS_STAGES = frozenset({"motioncorr", "ctf", "extract"})
_NEURAL_STAGES = frozenset({"denoise", "pick", "rank", "blush"})
_POLISH_STAGES = frozenset({"ctf-refine", "polish"})
_RELION_STAGES = frozenset({"classify2d", "init-model", "classify3d", "refine"})

# Iteration counts fix the names RELION gives its outputs (run_it200_*, run_it025_*).
_VDAM_ITERS = 200
_CLASS3D_ITERS = 25

_CTF_ARGS = ["--ctf", "--zero_mask", "--norm", "--scale", "--oversampling", "1"]


def _relion_stage_args(
    stage: str, *, ref: str | None, n_classes2d: int, n_classes3d: int, sym: str, ini_high: float
) -> list[str]:
    """RELION arguments for one stage, beyond --i, --o and --particle_diameter."""
    if stage == "classify2d":
        return [
            "--iter", str(_VDAM_ITERS), "--K", str(n_classes2d), "--tau2_fudge", "2", *_CTF_ARGS,
            "--center_classes", "--psi_step", "12", "--offset_range", "5", "--offset_step", "2",
        ]
    if stage == "init-model":
        # Ab-initio runs in C1; symmetry is imposed by the later 3D stages.
        return [
            "--denovo_3dref", "--iter", str(_VDAM_ITERS), "--K", "1", "--sym", "C1",
            "--tau2_fudge", "4", *_CTF_ARGS, "--flatten_solvent", "--pad", "1",
            "--healpix_order", "1", "--offset_range", "6", "--offset_step", "2", "--auto_sampling",
        ]
    shared = [
        "--ref", str(ref), "--ini_high", f"{ini_high:g}", "--sym", sym, *_CTF_ARGS,
        "--flatten_solvent", "--healpix_order", "2", "--offset_range", "5", "--offset_step", "2",
    ]
    if stage == "classify3d":
        return [*shared, "--iter", str(_CLASS3D_ITERS), "--K", str(n_classes3d), "--tau2_fudge", "4"]
    return [
        *shared, "--auto_refine", "--split_random_halves",
        "--auto_local_healpix_order", "4", "--low_resol_join_halves", "40",
    ]


@dataclass(frozen=True)
class PipelineStep:
    """One stage in a STAR-native cryo-EM workflow."""

    stage: str
    device: str
    input_path: str
    output_dir: str
    expected_output: str
    command: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelinePlan:
    """Ordered plan of stages from raw movies or particles STAR to refined 3D map."""

    input_star: str
    out_dir: str
    preset: str
    steps: list[PipelineStep]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_star": self.input_star,
            "out_dir": self.out_dir,
            "preset": self.preset,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class StepResult:
    """Execution outcome for one pipeline stage."""

    stage: str
    device: str
    status: str
    returncode: int
    elapsed_s: float
    output_dir: str
    expected_output: str
    receipt_path: str | None = None
    resumed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_cli_prefix() -> list[str]:
    """Return the prefix that runs stages with this same install, not whatever ``tt-cryo`` is on PATH."""
    return [sys.executable, "-m", "tt_cryo"]


def compute_input_fingerprint(path: str | Path) -> str:
    """Compute a fast, deterministic SHA-256 fingerprint for a file or directory."""
    p = Path(path)
    if not p.exists():
        return "missing"

    h = hashlib.sha256()
    if p.is_file():
        st = p.stat()
        h.update(f"file:{st.st_size}:{st.st_mtime_ns}:".encode("utf-8"))
        try:
            with p.open("rb") as fh:
                head = fh.read(65536)
                h.update(head)
                if st.st_size > 65536:
                    fh.seek(max(0, st.st_size - 65536))
                    h.update(fh.read(65536))
        except OSError:
            pass
        return h.hexdigest()

    if p.is_dir():
        h.update(b"dir:")
        entries = sorted(
            (sub.relative_to(p).as_posix(), sub)
            for sub in p.rglob("*")
            if sub.is_file() and sub.name != RECEIPT_FILENAME
        )
        for rel, sub in entries:
            try:
                st = sub.stat()
                h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
            except OSError:
                continue
        return h.hexdigest()

    return "unknown"


def receipt_path_for(step: PipelineStep) -> Path:
    """Return the receipt JSON path inside a stage's output directory."""
    return Path(step.output_dir) / RECEIPT_FILENAME


def write_stage_receipt(
    step: PipelineStep,
    *,
    status: str,
    returncode: int,
    elapsed_s: float,
    input_fingerprint: str,
    qc_verdict: dict[str, Any] | None = None,
) -> Path:
    """Write a deterministic per-stage receipt atomically inside step.output_dir."""
    rpath = receipt_path_for(step)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    verdict = qc_verdict or evaluate_qc(
        step.stage,
        {
            "status": status,
            "stage": step.stage,
            "output_dir": step.output_dir,
            "expected_output": step.expected_output,
        },
        exit_code=returncode,
    )
    receipt = {
        "schema_version": AX_SCHEMA_VERSION,
        "stage": step.stage,
        "device": step.device,
        "status": status,
        "returncode": int(returncode),
        "input_path": step.input_path,
        "input_fingerprint": input_fingerprint,
        "output_dir": step.output_dir,
        "expected_output": step.expected_output,
        "cli_args": list(step.command),
        "elapsed_s": float(elapsed_s),
        "qc_verdict": verdict,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = rpath.with_suffix(".json.tmp")
    tmp.write_text(dumps_strict_json(receipt, indent=2) + "\n", encoding="utf-8")
    tmp.replace(rpath)
    return rpath


def read_stage_receipt(step: PipelineStep) -> dict[str, Any] | None:
    """Read and parse a stage's receipt JSON if it exists and is valid JSON."""
    rpath = receipt_path_for(step)
    if not rpath.is_file():
        return None
    try:
        data = json.loads(rpath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def plan_pipeline(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    stages: list[str] | None = None,
    preset: str = "workstation",
    blush: bool = False,
    chip: int = 0,
    relion_bin: str | None = None,
    threads: int | None = None,
    ranks: int | None = None,
    particle_diameter: float | None = None,
    ref: str | None = None,
    movies_dir: str | None = None,
    n_classes2d: int = 50,
    n_classes3d: int = 3,
    sym: str = "C1",
    ini_high: float = 40.0,
) -> PipelinePlan:
    """Build a STAR-native stage plan without executing external tools."""
    selected = list(stages) if stages else list(STAGES)
    unknown = [s for s in selected if s not in ALL_STAGES]
    if unknown:
        raise ValueError(
            f"Unknown pipeline stage(s): {', '.join(unknown)}. Valid: {', '.join(ALL_STAGES)}"
        )

    missing: list[str] = []
    relion_selected = [s for s in selected if s in _RELION_STAGES]
    if relion_selected and particle_diameter is None:
        missing.append(f"--particle-diameter (mask diameter in Angstrom, for {', '.join(relion_selected)})")
    have_map = ref is not None
    for s in selected:
        if s in ("classify3d", "refine") and not have_map:
            missing.append(f"--ref (3D reference map for {s}; or include init-model in --stages)")
            break
        have_map = have_map or s == "init-model"
    if "polish" in selected and movies_dir is None:
        missing.append("--movies-dir (raw movie stacks for polish)")
    if missing:
        raise ValueError("Missing for the selected stages: " + "; ".join(missing))

    base = Path(out_dir)
    current_input = str(input_star)
    micrographs_input = current_input
    coords_input: str | None = None
    ref_map = ref
    class2d_dir: str | None = None
    # Gold-standard half maps come from refine; without it in the plan, from the
    # directory of the input STAR (a finished Refine3D job).
    refine_dir = Path(current_input).parent
    steps: list[PipelineStep] = []

    for idx, stage in enumerate(selected, start=1):
        stage_dir = base / f"{idx:02d}_{stage}"
        # rank reads the 2D classification job; every other stage reads the particles.
        stage_input = (class2d_dir or current_input) if stage == "rank" else current_input
        half_maps = [
            "--half1", str(refine_dir / "run_half1_class001_unfil.mrc"),
            "--half2", str(refine_dir / "run_half2_class001_unfil.mrc"),
        ]
        if stage in _PREPROCESS_STAGES:
            dev = "cpu"
            if stage == "extract":
                mic_in = micrographs_input
                coord_in = coords_input or current_input
                cmd = [
                    "tt-cryo",
                    "preprocess",
                    "--stage",
                    "extract",
                    "--i",
                    mic_in,
                    "--coords",
                    coord_in,
                    "--o",
                    str(stage_dir),
                ]
                next_output = str(stage_dir / "particles.star")
            elif stage == "motioncorr":
                if preset != "cpu":
                    dev = "blackhole"
                    cmd = [
                        "tt-cryo",
                        "motioncorr",
                        "--backend",
                        "blackhole",
                        "--chip",
                        str(chip),
                        "--i",
                        current_input,
                        "--o",
                        str(stage_dir),
                    ]
                else:
                    cmd = [
                        "tt-cryo",
                        "motioncorr",
                        "--backend",
                        "cpu",
                        "--i",
                        current_input,
                        "--o",
                        str(stage_dir),
                    ]
                next_output = str(stage_dir / "corrected_micrographs.star")
                micrographs_input = next_output
            else:
                cmd = [
                    "tt-cryo",
                    "preprocess",
                    "--stage",
                    stage,
                    "--i",
                    current_input,
                    "--o",
                    str(stage_dir),
                ]
                next_output = str(stage_dir / "micrographs_ctf.star")
                micrographs_input = next_output
        elif stage == "blush":
            dev = "blackhole"
            next_output = str(stage_dir / "blush_denoised.mrc")
            cmd = [
                "tt-cryo",
                "blush",
                "--in-map",
                current_input,
                "--out-map",
                next_output,
                "--chip",
                str(chip),
            ]
        elif stage in _NEURAL_STAGES:
            dev = "blackhole"
            cmd = [
                "tt-cryo",
                stage,
                "--i",
                stage_input,
                "--o",
                str(stage_dir),
                "--chip",
                str(chip),
            ]
            if stage == "rank":
                next_output = str(stage_dir / "particles.star")
            elif stage == "pick":
                next_output = str(stage_dir)
                coords_input = next_output
            else:
                # denoise writes *_denoised.mrc into stage_dir, which pick accepts directly
                next_output = str(stage_dir)
        elif stage in _POLISH_STAGES:
            dev = "cpu" if preset == "cpu" else "blackhole"
            backend = ["--backend", "cpu"] if preset == "cpu" else []
            if stage == "ctf-refine":
                next_output = str(stage_dir / "particles_ctf_refine.star")
                cmd = [
                    "tt-cryo",
                    "ctf-refine",
                    "--i",
                    current_input,
                    "--o",
                    str(stage_dir),
                    "--fit-defocus",
                    "--fit-beamtilt",
                    "--fit-aberrations",
                    "--fit-aniso-mag",
                    *half_maps,
                    "--chip",
                    str(chip),
                ]
            else:
                next_output = str(stage_dir / "shiny.star")
                cmd = [
                    "tt-cryo",
                    "polish",
                    "--i",
                    current_input,
                    "--o",
                    str(stage_dir),
                    "--polish",
                    "--movies-dir",
                    str(movies_dir),
                    *half_maps,
                    "--chip",
                    str(chip),
                ]
            cmd.extend(backend)
        else:
            dev = "cpu" if preset == "cpu" else "blackhole"
            cmd = ["tt-cryo", stage, "--preset", preset]
            if relion_bin:
                cmd.extend(["--relion-bin", relion_bin])
            if threads is not None:
                cmd.extend(["--threads", str(threads)])
            if ranks is not None and stage not in ("classify2d", "init-model"):
                cmd.extend(["--ranks", str(ranks)])
            if stage == "refine" and blush:
                cmd.append("--blush")
            if stage in ("classify2d", "init-model"):
                cmd.append("--vdam")
            cmd.extend(["--", "--i", current_input, "--o", str(stage_dir / "run")])
            cmd.extend(["--particle_diameter", f"{particle_diameter:g}"])
            cmd.extend(
                _relion_stage_args(
                    stage,
                    ref=ref_map,
                    n_classes2d=n_classes2d,
                    n_classes3d=n_classes3d,
                    sym=sym,
                    ini_high=ini_high,
                )
            )
            if stage == "classify2d":
                # rank accepts the classify2d directory directly (*model.star / *data.star)
                next_output = str(stage_dir)
                class2d_dir = next_output
            elif stage == "init-model":
                next_output = str(stage_dir / f"run_it{_VDAM_ITERS:03d}_class001.mrc")
                ref_map = next_output
            elif stage == "classify3d":
                next_output = str(stage_dir / f"run_it{_CLASS3D_ITERS:03d}_data.star")
                ref_map = str(stage_dir / f"run_it{_CLASS3D_ITERS:03d}_class001.mrc")
            else:
                next_output = str(stage_dir / "run_data.star")
                refine_dir = stage_dir

        steps.append(
            PipelineStep(
                stage=stage,
                device=dev,
                input_path=stage_input,
                output_dir=str(stage_dir),
                expected_output=next_output,
                command=cmd,
            )
        )
        # classify2d yields classes and init-model a map: neither replaces the particles.
        if stage not in ("classify2d", "init-model"):
            current_input = next_output

    return PipelinePlan(
        input_star=str(input_star),
        out_dir=str(out_dir),
        preset=preset,
        steps=steps,
    )


def _stage_output_ready(step: PipelineStep) -> bool:
    """Return True when a stage's expected output already exists on disk."""
    expected = Path(step.expected_output)
    if step.stage == "denoise":
        return expected.is_dir() and any(expected.glob("*_denoised.mrc"))
    if step.stage == "pick":
        return expected.is_dir() and any(expected.glob("*_topaz.star"))
    if step.stage == "classify2d":
        return (expected / f"run_it{_VDAM_ITERS:03d}_data.star").is_file()
    return expected.is_file()


def _step_fingerprint(step: PipelineStep) -> str:
    """Fingerprint the stage input plus any map inputs named on its command line."""
    parts = [compute_input_fingerprint(step.input_path)]
    for flag, value in zip(step.command, step.command[1:]):
        if flag in ("--ref", "--half1", "--half2"):
            parts.append(compute_input_fingerprint(value))
    return ":".join(parts)


def _most_populated_class_ref(cmd: list[str]) -> list[str]:
    """Point refine's --ref at the largest 3D class instead of blindly at class001."""
    if "--ref" not in cmd:
        return cmd
    i = cmd.index("--ref") + 1
    ref = Path(cmd[i])
    suffix = f"run_it{_CLASS3D_ITERS:03d}_"
    model = ref.parent / f"{suffix}model.star"
    if not ref.name.startswith(suffix) or not model.is_file():
        return cmd
    block = read_star(model).get("model_classes")
    if block is None or not block.rows:
        return cmd
    best = max(block.rows, key=lambda r: float(r["_rlnClassDistribution"]))
    out = list(cmd)
    out[i] = str(best["_rlnReferenceImage"])
    return out


def _stage_resume_ready(step: PipelineStep, input_fingerprint: str) -> tuple[bool, str]:
    """Check whether a stage can be safely skipped under --resume.

    Validates expected outputs AND the per-stage receipt when present.
    Failed/partial receipts or changed inputs/args trigger a clean re-run.
    """
    rpath = receipt_path_for(step)
    if rpath.exists():
        receipt = read_stage_receipt(step)
        if receipt is None:
            return False, "corrupt receipt"
        if receipt.get("status") != "ok" or int(receipt.get("returncode", -1)) != EXIT_OK:
            return False, f"prior stage status={receipt.get('status')}"
        if receipt.get("stage") != step.stage:
            return False, "stage mismatch in receipt"
        if receipt.get("cli_args") != list(step.command):
            return False, "CLI arguments changed"
        if receipt.get("input_fingerprint") != input_fingerprint:
            return False, "input fingerprint changed"
        if not _stage_output_ready(step):
            return False, "expected output missing"
        return True, "valid receipt and output"

    # Backward compatibility for outputs generated before receipt tracking
    if _stage_output_ready(step):
        return True, "expected output present"
    return False, "output not ready"


def run_pipeline(
    plan: PipelinePlan,
    *,
    resume: bool = False,
    progress_stream: TextIO | None = None,
    child_stdout: TextIO | None = None,
    runner: Callable[[list[str]], int] | None = None,
) -> tuple[int, list[StepResult], str | None]:
    """Execute a planned pipeline sequentially, returning (rc, step_results, error_msg)."""
    input_path = Path(plan.input_star)
    if not input_path.exists():
        return (
            EXIT_USAGE,
            [],
            f"Pipeline input does not exist: {plan.input_star}. Check --i or use --dry-run.",
        )

    cli_prefix = resolve_cli_prefix()
    if runner is not None:
        exec_fn = runner
    elif child_stdout is not None:
        exec_fn = lambda c: subprocess.call(c, stdout=child_stdout)
    else:
        exec_fn = subprocess.call
    results: list[StepResult] = []
    total = len(plan.steps)

    for idx, step in enumerate(plan.steps, start=1):
        out_dir = Path(step.output_dir)
        expected = Path(step.expected_output)
        rpath = receipt_path_for(step)
        in_fp = _step_fingerprint(step)

        if resume:
            can_skip, reason = _stage_resume_ready(step, in_fp)
            if can_skip:
                if progress_stream is not None:
                    progress_stream.write(
                        f"[{idx}/{total}] {step.stage} ({step.device}): skipped ({reason}: {expected})\n"
                    )
                    progress_stream.flush()
                results.append(
                    StepResult(
                        stage=step.stage,
                        device=step.device,
                        status="skipped",
                        returncode=EXIT_OK,
                        elapsed_s=0.0,
                        output_dir=step.output_dir,
                        expected_output=step.expected_output,
                        receipt_path=str(rpath) if rpath.is_file() else None,
                        resumed=True,
                    )
                )
                continue

        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = list(step.command)
        if step.stage == "refine":
            cmd = _most_populated_class_ref(cmd)
        if cmd and cmd[0] == "tt-cryo":
            cmd = [*cli_prefix, *cmd[1:]]

        if progress_stream is not None:
            progress_stream.write(f"[{idx}/{total}] {step.stage} ({step.device}): running...\n")
            progress_stream.flush()

        t0 = time.monotonic()
        rc = int(exec_fn(cmd))
        elapsed = round(time.monotonic() - t0, 3)

        status = "ok" if rc == 0 else "error"
        written_receipt = write_stage_receipt(
            step,
            status=status,
            returncode=rc,
            elapsed_s=elapsed,
            input_fingerprint=in_fp,
        )
        results.append(
            StepResult(
                stage=step.stage,
                device=step.device,
                status=status,
                returncode=rc,
                elapsed_s=elapsed,
                output_dir=step.output_dir,
                expected_output=step.expected_output,
                receipt_path=str(written_receipt),
                resumed=False,
            )
        )

        if progress_stream is not None:
            progress_stream.write(
                f"[{idx}/{total}] {step.stage} ({step.device}): {status} ({elapsed:.2f}s, rc={rc})\n"
            )
            progress_stream.flush()

        if rc != 0:
            return (
                rc,
                results,
                f"Pipeline stage '{step.stage}' failed with exit code {rc} (output_dir={step.output_dir}).",
            )

    return EXIT_OK, results, None
