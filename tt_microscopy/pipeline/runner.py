"""STAR-native pipeline planner and runner connecting CPU preprocessing to Blackhole stages."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, TextIO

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_cli_prefix() -> list[str]:
    """Return an executable prefix for invoking the tt-microscopy CLI."""
    exe = shutil.which("tt-microscopy")
    if exe:
        return [exe]
    return [sys.executable, "-m", "tt_microscopy.cli"]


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
) -> PipelinePlan:
    """Build a STAR-native stage plan without executing external tools."""
    selected = list(stages) if stages else list(STAGES)
    unknown = [s for s in selected if s not in ALL_STAGES]
    if unknown:
        raise ValueError(
            f"Unknown pipeline stage(s): {', '.join(unknown)}. Valid: {', '.join(ALL_STAGES)}"
        )

    base = Path(out_dir)
    current_input = str(input_star)
    micrographs_input = current_input
    coords_input: str | None = None
    steps: list[PipelineStep] = []

    for idx, stage in enumerate(selected, start=1):
        stage_dir = base / f"{idx:02d}_{stage}"
        if stage in _PREPROCESS_STAGES:
            dev = "cpu"
            if stage == "extract":
                mic_in = micrographs_input
                coord_in = coords_input or current_input
                cmd = [
                    "tt-microscopy",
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
            else:
                cmd = [
                    "tt-microscopy",
                    "preprocess",
                    "--stage",
                    stage,
                    "--i",
                    current_input,
                    "--o",
                    str(stage_dir),
                ]
                next_output = str(
                    stage_dir
                    / ("corrected_micrographs.star" if stage == "motioncorr" else "micrographs_ctf.star")
                )
                micrographs_input = next_output
        elif stage == "blush":
            dev = "blackhole"
            next_output = str(stage_dir / "blush_denoised.mrc")
            cmd = [
                "tt-microscopy",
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
                "tt-microscopy",
                stage,
                "--i",
                current_input,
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
            dev = "blackhole"
            if stage == "ctf-refine":
                next_output = str(stage_dir / "particles_ctf_refine.star")
                cmd = [
                    "tt-microscopy",
                    "ctf-refine",
                    "--i",
                    current_input,
                    "--o",
                    str(stage_dir),
                    "--fit-defocus",
                    "--fit-beamtilt",
                    "--fit-aberrations",
                    "--fit-aniso-mag",
                    "--chip",
                    str(chip),
                ]
            else:
                next_output = str(stage_dir / "shiny.star")
                cmd = [
                    "tt-microscopy",
                    "polish",
                    "--i",
                    current_input,
                    "--o",
                    str(stage_dir),
                    "--polish",
                    "--chip",
                    str(chip),
                ]
        else:
            dev = "blackhole"
            cmd = ["tt-microscopy", stage, "--preset", preset]
            if relion_bin:
                cmd.extend(["--relion-bin", relion_bin])
            if threads is not None:
                cmd.extend(["--threads", str(threads)])
            if ranks is not None:
                cmd.extend(["--ranks", str(ranks)])
            if stage == "refine" and blush:
                cmd.append("--blush")
            cmd.extend(["--", "--i", current_input, "--o", str(stage_dir / "run")])
            if stage == "classify2d":
                # rank accepts the classify2d directory directly (*model.star / *data.star)
                next_output = str(stage_dir)
            else:
                next_output = str(stage_dir / "run_data.star")

        steps.append(
            PipelineStep(
                stage=stage,
                device=dev,
                input_path=current_input,
                output_dir=str(stage_dir),
                expected_output=next_output,
                command=cmd,
            )
        )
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
        return expected.is_dir() and any(expected.glob("*_data.star"))
    return expected.is_file()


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
            2,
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

        if resume and _stage_output_ready(step):
            if progress_stream is not None:
                progress_stream.write(
                    f"[{idx}/{total}] {step.stage} ({step.device}): skipped (found {expected})\n"
                )
                progress_stream.flush()
            results.append(
                StepResult(
                    stage=step.stage,
                    device=step.device,
                    status="skipped",
                    returncode=0,
                    elapsed_s=0.0,
                    output_dir=step.output_dir,
                    expected_output=step.expected_output,
                )
            )
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = list(step.command)
        if cmd and cmd[0] == "tt-microscopy":
            cmd = [*cli_prefix, *cmd[1:]]

        if progress_stream is not None:
            progress_stream.write(f"[{idx}/{total}] {step.stage} ({step.device}): running...\n")
            progress_stream.flush()

        t0 = time.monotonic()
        rc = int(exec_fn(cmd))
        elapsed = round(time.monotonic() - t0, 3)

        status = "ok" if rc == 0 else "error"
        results.append(
            StepResult(
                stage=step.stage,
                device=step.device,
                status=status,
                returncode=rc,
                elapsed_s=elapsed,
                output_dir=step.output_dir,
                expected_output=step.expected_output,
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

    return 0, results, None
