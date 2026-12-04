"""Unit tests for the STAR-native pipeline planner and runner."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from tt_microscopy.pipeline.runner import ALL_STAGES, STAGES, plan_pipeline, run_pipeline


def test_plan_pipeline_default_and_flags(tmp_path: Path):
    plan = plan_pipeline(
        "movies.star",
        tmp_path / "run1",
        preset="workstation",
        blush=True,
        chip=2,
        relion_bin="/opt/relion/relion_refine_mpi",
        threads=16,
        ranks=3,
    )
    assert [s.stage for s in plan.steps] == list(STAGES)
    pick_step = next(s for s in plan.steps if s.stage == "pick")
    assert ["--chip", "2"] == pick_step.command[-2:]
    refine_step = next(s for s in plan.steps if s.stage == "refine")
    assert "--blush" in refine_step.command
    assert "--relion-bin" in refine_step.command
    assert "--threads" in refine_step.command
    assert "--ranks" in refine_step.command

    ctf_step = next(s for s in plan.steps if s.stage == "ctf")
    extract_step = next(s for s in plan.steps if s.stage == "extract")
    assert "--coords" in extract_step.command
    assert extract_step.command[extract_step.command.index("--coords") + 1] == pick_step.expected_output
    assert extract_step.command[extract_step.command.index("--i") + 1] == ctf_step.expected_output

    rank_step = next(s for s in plan.steps if s.stage == "rank")
    init_step = next(s for s in plan.steps if s.stage == "init-model")
    assert rank_step.expected_output.endswith("particles.star")
    assert init_step.input_path == rank_step.expected_output


def test_plan_pipeline_standalone_blush_stage(tmp_path: Path):
    assert "blush" in ALL_STAGES
    plan = plan_pipeline("half1.mrc", tmp_path / "blush_only", stages=["blush"], chip=1)
    assert len(plan.steps) == 1
    step = plan.steps[0]
    assert step.stage == "blush"
    assert step.device == "blackhole"
    assert "--in-map" in step.command
    assert "--out-map" in step.command
    assert "--chip" in step.command


def test_plan_pipeline_rejects_unknown_stage(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown pipeline stage"):
        plan_pipeline("movies.star", tmp_path / "bad", stages=["nonexistent"])


def test_run_pipeline_missing_input_returns_error(tmp_path: Path):
    plan = plan_pipeline(tmp_path / "missing.star", tmp_path / "out", stages=["pick"])
    rc, results, err = run_pipeline(plan)
    assert rc == 2
    assert results == []
    assert err is not None and "does not exist" in err


def test_run_pipeline_executes_and_supports_resume(tmp_path: Path):
    inp = tmp_path / "input.star"
    inp.write_text("data_\n")
    plan = plan_pipeline(inp, tmp_path / "pipe", stages=["denoise", "pick"], chip=0)

    seen_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> int:
        seen_cmds.append(cmd)
        # Create expected output matching real denoise / pick outputs
        out_idx = cmd.index("--o") + 1
        out_dir = Path(cmd[out_idx])
        if "denoise" in cmd:
            (out_dir / "mic01_denoised.mrc").write_bytes(b"MRC")
        elif "pick" in cmd:
            (out_dir / "mic01_topaz.star").write_text("data_\n")
        return 0

    buf = io.StringIO()
    rc, results, err = run_pipeline(plan, progress_stream=buf, runner=fake_runner)
    assert rc == 0
    assert err is None
    assert [r.status for r in results] == ["ok", "ok"]
    assert len(seen_cmds) == 2

    # Second run with resume=True skips both completed stages
    seen_cmds.clear()
    buf2 = io.StringIO()
    rc2, results2, err2 = run_pipeline(plan, resume=True, progress_stream=buf2, runner=fake_runner)
    assert rc2 == 0
    assert err2 is None
    assert [r.status for r in results2] == ["skipped", "skipped"]
    assert len(seen_cmds) == 0


def test_run_pipeline_stops_on_stage_failure(tmp_path: Path):
    inp = tmp_path / "input.star"
    inp.write_text("data_\n")
    plan = plan_pipeline(inp, tmp_path / "pipe", stages=["denoise", "pick"])

    rc, results, err = run_pipeline(plan, runner=lambda _cmd: 7)
    assert rc == 7
    assert len(results) == 1
    assert results[0].stage == "denoise"
    assert results[0].status == "error"
    assert err is not None and "denoise" in err
