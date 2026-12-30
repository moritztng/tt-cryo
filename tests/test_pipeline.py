"""Unit tests for the STAR-native pipeline planner and runner."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from tt_cryo.pipeline.runner import ALL_STAGES, STAGES, plan_pipeline, run_pipeline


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
        particle_diameter=200,
        movies_dir="Movies",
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


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_plan_relion_stages_have_runnable_args(tmp_path: Path):
    plan = plan_pipeline("movies.star", tmp_path / "p", particle_diameter=180, movies_dir="Movies")
    steps = {s.stage: s for s in plan.steps}
    for stage in ("classify2d", "init-model", "classify3d", "refine"):
        assert _arg(steps[stage].command, "--particle_diameter") == "180"
        assert "--ctf" in steps[stage].command
    assert "--vdam" in steps["classify2d"].command and _arg(steps["classify2d"].command, "--K") == "50"
    assert "--vdam" in steps["init-model"].command and "--denovo_3dref" in steps["init-model"].command

    init_map = steps["init-model"].expected_output
    assert init_map.endswith("run_it200_class001.mrc")
    # init-model writes a map, so classify3d still reads the ranked particles.
    assert _arg(steps["classify3d"].command, "--i") == steps["rank"].expected_output
    assert _arg(steps["classify3d"].command, "--ref") == init_map
    assert steps["classify3d"].expected_output.endswith("run_it025_data.star")
    assert _arg(steps["refine"].command, "--i") == steps["classify3d"].expected_output
    assert "--auto_refine" in steps["refine"].command and "--split_random_halves" in steps["refine"].command

    refine_dir = Path(steps["refine"].output_dir)
    for stage in ("ctf-refine", "polish"):
        assert _arg(steps[stage].command, "--half1") == str(refine_dir / "run_half1_class001_unfil.mrc")
        assert _arg(steps[stage].command, "--half2") == str(refine_dir / "run_half2_class001_unfil.mrc")
    assert _arg(steps["polish"].command, "--movies-dir") == "Movies"


@pytest.mark.parametrize(
    ("stages", "flag"),
    [(["classify2d"], "--particle-diameter"), (["refine"], "--ref"), (["polish"], "--movies-dir")],
)
def test_plan_names_the_missing_flag(tmp_path: Path, stages: list[str], flag: str):
    with pytest.raises(ValueError, match=flag):
        plan_pipeline("in.star", tmp_path, stages=stages)


def test_run_pipeline_refines_from_most_populated_class(tmp_path: Path):
    inp = tmp_path / "particles.star"
    inp.write_text("data_\n")
    plan = plan_pipeline(
        inp, tmp_path / "p", stages=["classify3d", "refine"], particle_diameter=200, ref="init.mrc"
    )
    seen: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> int:
        seen.append(cmd)
        prefix = Path(_arg(cmd, "--o"))
        if "classify3d" in cmd:
            d = prefix.parent
            (d / "run_it025_data.star").write_text("data_\n")
            (d / "run_it025_model.star").write_text(
                "data_model_classes\n\nloop_\n_rlnReferenceImage #1\n_rlnClassDistribution #2\n"
                f"{d}/run_it025_class001.mrc 0.2\n{d}/run_it025_class002.mrc 0.8\n"
            )
        return 0

    rc, _, _ = run_pipeline(plan, runner=fake_runner)
    assert rc == 0
    assert _arg(seen[1], "--ref").endswith("run_it025_class002.mrc")


def test_vdam_stages_get_no_mpi_ranks(tmp_path: Path):
    plan = plan_pipeline(
        "particles.star", tmp_path, stages=["classify2d", "init-model", "refine"], particle_diameter=200, ranks=5
    )
    assert ["--ranks" in s.command for s in plan.steps] == [False, False, True]


def test_particles_flow_past_classify2d_without_rank(tmp_path: Path):
    plan = plan_pipeline(
        "particles.star", tmp_path, stages=["classify2d", "init-model"], particle_diameter=200
    )
    assert _arg(plan.steps[1].command, "--i") == "particles.star"


def test_stages_run_with_this_interpreter_not_path(monkeypatch):
    import shutil
    import sys

    from tt_cryo.pipeline.runner import resolve_cli_prefix

    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: "/other/env/bin/" + name)
    assert resolve_cli_prefix() == [sys.executable, "-m", "tt_cryo"]


@pytest.mark.parametrize("preset,device", [("cpu", "cpu"), ("workstation", "blackhole")])
def test_plan_pipeline_relion_stage_device_follows_preset(tmp_path: Path, preset, device):
    plan = plan_pipeline("particles.star", tmp_path / "out", stages=["classify2d"], preset=preset, particle_diameter=120)
    assert plan.steps[0].device == device
