"""Host-only unit tests for the tt-relion CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tt_relion import __version__
from tt_relion.cli import main


def _run_cli(argv: list[str], capsys) -> tuple[int, dict]:
    rc = main(argv)
    out = capsys.readouterr().out
    return rc, json.loads(out)


def test_info_json(capsys):
    rc, data = _run_cli(["info", "--json"], capsys)
    assert rc == 0
    assert data["version"] == __version__
    assert "galaxy" in data["build_presets"]
    assert "galaxy" in data["refine_presets"]
    assert data["headline"]["galaxy_32_bh_s"] == 1338


def test_doctor_json_does_not_crash(capsys):
    rc, data = _run_cli(["doctor", "--json"], capsys)
    assert rc in (0, 1)
    assert data["status"] in ("ok", "warn", "error")
    names = {c["name"] for c in data["checks"]}
    assert {"python", "numpy", "tt_devices", "cpu_scaling_driver", "relion_refine_mpi"} <= names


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
    assert data["injected_cpu_flag"] is True
    assert "--cpu" in data["command"]
    assert "--j" in data["command"]
    assert "--pool" in data["command"]
    assert data["env"]["TT_RELION_BACKEND"] == "ttnn"
    assert data["env"]["TT_RELION_COARSE_HIFI4"] == "1"
    assert data["env"]["MAX_MPI_P2P_BLOCK"] == "1073741824"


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


def test_version_flag():
    proc = subprocess.run(
        [sys.executable, "-m", "tt_relion.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"tt-relion {__version__}" in proc.stdout
