"""Host-only unit tests for the tt-cryo CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tt_cryo import __version__
from tt_cryo.cli import main


def _run_cli(argv: list[str], capsys) -> tuple[int, dict]:
    rc = main(argv)
    out = capsys.readouterr().out
    return rc, json.loads(out)


def test_info_json(capsys):
    rc, data = _run_cli(["info", "--json"], capsys)
    assert rc == 0
    assert data["package"] == "tt-cryo"
    assert data["version"] == __version__
    assert "galaxy" in data["build_presets"]
    assert "galaxy" in data["refine_presets"]
    assert "refine" in data["pipeline_stages"]
    assert data["headline"]["galaxy_32_bh_s"] == 675.8


def test_doctor_json_does_not_crash(capsys):
    rc, data = _run_cli(["doctor", "--json"], capsys)
    assert rc in (0, 3)
    assert data["status"] in ("ok", "warn", "error")
    names = {c["name"] for c in data["checks"]}
    assert {
        "python",
        "numpy",
        "tt_devices",
        "cpu_scaling_driver",
        "relion_refine_mpi",
        "ctffind",
        "blush_hook",
        "weights_cache",
    } <= names
    assert isinstance(data["stages_ready"], dict)
    assert {"preprocess", "denoise", "pick", "rank", "blush", "classify2d", "refine", "ttnn_device"} <= set(
        data["stages_ready"]
    )
    assert isinstance(data["cached_weights"], list)


def test_doctor_detects_broken_blush_hook(monkeypatch, capsys):
    monkeypatch.setenv("RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE", "/nonexistent/tt-blush-hook")
    rc, data = _run_cli(["doctor", "--json"], capsys)
    assert rc in (0, 3)
    hook = next(c for c in data["checks"] if c["name"] == "blush_hook")
    assert hook["status"] == "warn"
    assert "fix" in hook


def test_build_relion_dry_run_presets(capsys, tmp_path: Path):
    for preset in ("galaxy", "standard", "cpu-fixes"):
        out_dir = tmp_path / f"relion-{preset}"
        rc, data = _run_cli(
            ["build-relion", "--preset", preset, "--out", str(out_dir), "--dry-run", "--json"],
            capsys,
        )
        assert rc == 0
        assert data["status"] == "dry-run"
        assert data["preset"] == preset
        assert data["binary"].endswith("build/bin/relion_refine_mpi")
        assert len(data["commands"]) >= 1
        if preset == "galaxy":
            assert data["env"]["SUMS_SHARED"] == "1"
            assert data["env"]["PEER_MEMORY"] == "1"


def test_build_relion_avx512_flag(capsys, tmp_path: Path):
    rc, data = _run_cli(
        ["build-relion", "--preset", "galaxy", "--avx512", "--out", str(tmp_path / "r"), "--dry-run", "--json"],
        capsys,
    )
    assert rc == 0
    assert data["env"]["CXXFLAGS_EXTRA"] == "-DTT_BP_AVX512"


def test_refine_dry_run_injects_cpu_and_env(capsys):
    rc, data = _run_cli(
        [
            "refine",
            "--preset",
            "galaxy",
            "--ranks",
            "9",
            "--threads",
            "288",
            "--pool",
            "12",
            "--dry-run",
            "--json",
            "--",
            "--i",
            "particles.star",
            "--o",
            "Refine3D/job001/run",
        ],
        capsys,
    )
    assert rc == 0
    assert data["status"] == "dry-run"
    assert data["stage"] == "refine"
    assert data["injected_cpu_flag"] is True
    assert "--cpu" in data["command"]
    assert "--j" in data["command"]
    assert "--pool" in data["command"]
    assert data["env"]["TT_RELION_BACKEND"] == "ttnn"
    assert data["env"]["TT_RELION_COARSE_HIFI4"] == "1"
    assert data["env"]["MAX_MPI_P2P_BLOCK"] == "1073741824"


def test_refine_blush_flag(capsys):
    rc, data = _run_cli(
        ["refine", "--blush", "--dry-run", "--json", "--", "--i", "p.star", "--o", "out/run"],
        capsys,
    )
    assert rc == 0
    assert data["blush"] is True
    assert "--external_reconstruct" in data["command"]
    assert data["env"]["RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE"] == "tt-cryo blush"


def test_refine_rejects_too_few_ranks(capsys):
    rc, data = _run_cli(
        ["refine", "--ranks", "2", "--dry-run", "--json", "--", "--i", "particles.star"],
        capsys,
    )
    assert rc == 2
    assert data["status"] == "error"
    assert "ranks" in data["error"]


def test_refine_requires_relion_args(capsys):
    rc, data = _run_cli(["refine", "--dry-run", "--json"], capsys)
    assert rc == 2
    assert data["status"] == "error"


def test_relion_classification_and_init_model_dry_run(capsys):
    for stage in ("classify2d", "classify3d", "init-model"):
        rc, data = _run_cli(
            [stage, "--dry-run", "--json", "--", "--i", "particles.star", "--o", f"{stage}/run"],
            capsys,
        )
        assert rc == 0
        assert data["status"] == "dry-run"
        assert data["stage"] == stage
        assert "--cpu" in data["command"]


def test_preprocess_dry_run_all_stages(capsys, tmp_path: Path):
    rc, data = _run_cli(
        ["preprocess", "--stage", "motioncorr", "--i", "movies.star", "--o", str(tmp_path / "mc"), "--dry-run", "--json"],
        capsys,
    )
    assert rc == 0
    assert data["status"] == "dry-run"
    assert "--use_own" in data["command"]

    rc, data = _run_cli(
        ["preprocess", "--stage", "ctf", "--i", "mics.star", "--o", str(tmp_path / "ctf"), "--dry-run", "--json"],
        capsys,
    )
    assert rc == 0
    assert data["status"] == "dry-run"
    assert "--is_ctffind4" in data["command"]

    rc, data = _run_cli(
        [
            "preprocess",
            "--stage",
            "extract",
            "--i",
            "mics.star",
            "--coords",
            "coords.star",
            "--o",
            str(tmp_path / "ext"),
            "--dry-run",
            "--json",
        ],
        capsys,
    )
    assert rc == 0
    assert data["status"] == "dry-run"
    assert "--extract" in data["command"]


def test_neural_stage_dry_runs(capsys):
    for stage in ("blush", "denoise", "pick", "rank"):
        rc, data = _run_cli([stage, "--i", "in.star", "--o", "out", "--dry-run", "--json"], capsys)
        assert rc == 0
        assert data["status"] == "dry-run"
        assert data["stage"] == stage


def test_pipeline_run_dry_run(capsys, tmp_path: Path):
    rc, data = _run_cli(
        [
            "run",
            "--i",
            "movies.star",
            "--o",
            str(tmp_path / "pipe"),
            "--stages",
            "motioncorr,ctf,pick,refine",
            "--particle-diameter",
            "200",
            "--ref",
            "init.mrc",
            "--blush",
            "--dry-run",
            "--json",
        ],
        capsys,
    )
    assert rc == 0
    assert data["status"] == "dry-run"
    assert [s["stage"] for s in data["steps"]] == ["motioncorr", "ctf", "pick", "refine"]
    assert "--blush" in data["steps"][-1]["command"]


def test_version_flag():
    proc = subprocess.run(
        [sys.executable, "-m", "tt_cryo.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"tt-cryo {__version__}" in proc.stdout


def test_refine_presets_enable_own_direct_and_guard_hifi4():
    from tt_cryo.cli import REFINE_PRESETS

    ws = REFINE_PRESETS["workstation"]
    for key in ("TT_RELION_RESIDENT", "TT_RELION_OWN_FORM", "TT_RELION_OWN_DIRECT", "TT_RELION_OWN_FOLD"):
        assert ws.get(key) == "1", f"workstation preset missing {key}=1"
    assert ws.get("TT_RELION_RMIN_EXACT") == "auto"
    # Coarse HiFi4 bf16 breaks multi-class Class3D parity (0.73 agreement) and must stay off in workstation
    assert "TT_RELION_COARSE_HIFI4" not in ws

    glx = REFINE_PRESETS["galaxy"]
    for key in ("TT_RELION_RESIDENT", "TT_RELION_OWN_FORM", "TT_RELION_OWN_DIRECT", "TT_RELION_OWN_FOLD"):
        assert glx.get(key) == "1", f"galaxy preset missing {key}=1"


def test_relion_stage_live_json_and_missing_binary_errors(capsys, tmp_path: Path):
    # Missing explicit --relion-bin gives actionable JSON error instead of FileNotFoundError
    rc, data = _run_cli(
        [
            "classify2d",
            "--relion-bin",
            str(tmp_path / "no_such_relion"),
            "--json",
            "--",
            "--i",
            "particles.star",
            "--o",
            "out/run",
        ],
        capsys,
    )
    assert rc == 3
    assert data["status"] == "error"
    assert "build-relion" in data["error"]

    # Missing explicit --mpirun gives actionable JSON error
    stub = tmp_path / "stub_relion.sh"
    stub.write_text("#!/bin/sh\necho child-log-line\nexit 0\n")
    stub.chmod(0o755)
    rc, data = _run_cli(
        [
            "refine",
            "--relion-bin",
            str(stub),
            "--mpirun",
            str(tmp_path / "no_such_mpirun"),
            "--ranks",
            "3",
            "--json",
            "--",
            "--i",
            "particles.star",
        ],
        capsys,
    )
    assert rc == 3
    assert data["status"] == "error"
    assert "mpirun" in data["error"]

    # Live --json run emits structured JSON on stdout while child logs go to stderr
    rc, data = _run_cli(
        [
            "classify2d",
            "--relion-bin",
            str(stub),
            "--json",
            "--",
            "--i",
            "particles.star",
            "--o",
            "out/run",
        ],
        capsys,
    )
    assert rc == 0
    assert data["status"] == "ok"
    assert data["stage"] == "classify2d"
    assert data["returncode"] == 0
    assert isinstance(data["wall_s"], float)


def test_neural_stage_missing_input_emits_json_error(capsys, tmp_path: Path):
    rc, data = _run_cli(
        [
            "pick",
            "--micrographs",
            str(tmp_path / "does_not_exist"),
            "--out",
            str(tmp_path / "out"),
            "--backend",
            "torch",
            "--json",
        ],
        capsys,
    )
    assert rc == 2
    assert data["status"] == "error"
    assert data["stage"] == "pick"
    assert "No .mrc micrographs found" in data["error"]


def test_weight_download_offline_error_is_actionable(monkeypatch, tmp_path: Path):
    import urllib.error
    import urllib.request

    from tt_cryo.pick import _common
    from tt_cryo.refine import blush

    def _fail_urlretrieve(url, filename):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlretrieve", _fail_urlretrieve)
    monkeypatch.setenv("TT_CRYO_CACHE_DIR", str(tmp_path))

    try:
        _common.ensure_weight("https://example.invalid/w.pt", "topaz/w.pt")
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        msg = str(exc)
        assert "TT_CRYO_CACHE_DIR" in msg
        assert str(tmp_path / "weights" / "topaz" / "w.pt") in msg

    try:
        blush.ensure_blush_weights("v1.0", cache_dir=tmp_path / "blush")
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        msg = str(exc)
        assert "TT_CRYO_CACHE_DIR" in msg
        assert "--model-name" in msg


def test_vdam_uses_serial_binary_next_to_mpi_binary(capsys, tmp_path: Path):
    for name in ("relion_refine", "relion_refine_mpi"):
        (tmp_path / name).write_text("#!/bin/sh\n")
        (tmp_path / name).chmod(0o755)
    rc, data = _run_cli(
        ["classify2d", "--preset", "cpu", "--vdam", "--relion-bin", str(tmp_path / "relion_refine_mpi"),
         "--dry-run", "--json", "--", "--i", "p.star", "--o", "out/run"],
        capsys,
    )
    assert rc == 0
    assert data["command"][0] == str(tmp_path / "relion_refine")


def test_single_rank_classify3d_uses_serial_binary(capsys, tmp_path: Path):
    """relion_refine_mpi aborts with one rank: "at least 2 MPI processes are required"."""
    for name in ("relion_refine", "relion_refine_mpi"):
        (tmp_path / name).write_text("#!/bin/sh\n")
        (tmp_path / name).chmod(0o755)
    base = ["classify3d", "--preset", "cpu", "--relion-bin", str(tmp_path / "relion_refine_mpi"), "--dry-run", "--json"]
    tail = ["--", "--i", "p.star", "--o", "out/run"]
    rc, data = _run_cli([*base, "--ranks", "1", *tail], capsys)
    assert rc == 0 and data["command"][0] == str(tmp_path / "relion_refine")
    rc, data = _run_cli([*base, "--ranks", "3", *tail], capsys)
    assert rc == 0 and str(tmp_path / "relion_refine_mpi") in data["command"]
