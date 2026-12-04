"""STAR-native pipeline planner and runner connecting CPU preprocessing to Blackhole stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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
)


@dataclass(frozen=True)
class PipelineStep:
    """One stage in a STAR-native cryo-EM workflow."""

    stage: str
    device: str
    input_path: str
    output_dir: str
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


def plan_pipeline(
    input_star: str | Path,
    out_dir: str | Path,
    *,
    stages: list[str] | None = None,
    preset: str = "workstation",
    blush: bool = False,
) -> PipelinePlan:
    """Build a STAR-native stage plan without executing external tools."""
    selected = list(stages) if stages else list(STAGES)
    unknown = [s for s in selected if s not in STAGES]
    if unknown:
        raise ValueError(f"Unknown pipeline stage(s): {', '.join(unknown)}. Valid: {', '.join(STAGES)}")

    base = Path(out_dir)
    current_star = str(input_star)
    steps: list[PipelineStep] = []

    for idx, stage in enumerate(selected, start=1):
        stage_dir = base / f"{idx:02d}_{stage}"
        if stage in ("motioncorr", "ctf", "extract"):
            dev = "cpu"
            cmd = ["tt-microscopy", "preprocess", "--stage", stage, "--i", current_star, "--o", str(stage_dir)]
            next_star = str(stage_dir / f"{stage}.star")
        elif stage in ("denoise", "pick", "rank"):
            dev = "blackhole"
            cmd = ["tt-microscopy", stage, "--i", current_star, "--o", str(stage_dir)]
            next_star = str(stage_dir / f"{stage}.star")
        else:
            dev = "blackhole"
            cmd = ["tt-microscopy", stage, "--preset", preset]
            if stage == "refine" and blush:
                cmd.append("--blush")
            cmd.extend(["--", "--i", current_star, "--o", str(stage_dir / "run")])
            next_star = str(stage_dir / "run_data.star")

        steps.append(
            PipelineStep(
                stage=stage,
                device=dev,
                input_path=current_star,
                output_dir=str(stage_dir),
                command=cmd,
            )
        )
        current_star = next_star

    return PipelinePlan(
        input_star=str(input_star),
        out_dir=str(out_dir),
        preset=preset,
        steps=steps,
    )
