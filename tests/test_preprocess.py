"""Host-CPU preprocess wrappers: pin the tt_cryo.preprocess.ctf command and run contract."""

from __future__ import annotations

import shutil
import stat

from tt_cryo.preprocess.ctf import build_ctf_command, run_ctf


def _stub(path, rc):
    path.write_text(f"#!/bin/sh\nexit {rc}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_ctf_wrapper_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)

    cmd = build_ctf_command(
        "in.star", "out", relion_bin="/r/relion_run_ctffind", ctffind_exe="/c/ctffind",
        extra_args=["--j", "2"],
    )
    assert cmd == [
        "/r/relion_run_ctffind", "--i", "in.star", "--o", "out/",
        "--Box", "512", "--ResMin", "30.0", "--ResMax", "5.0",
        "--dFMin", "5000.0", "--dFMax", "50000.0", "--FStep", "500.0",
        "--ctffind_exe", "/c/ctffind", "--is_ctffind4", "--j", "2",
    ]
    assert build_ctf_command("in.star", "out//")[4] == "out/"

    mpi = build_ctf_command("in.star", "out", ranks=4, mpirun="mpirun")
    assert mpi[:4] == ["mpirun", "-n", "4", "relion_run_ctffind_mpi"]

    dry_out = tmp_path / "dry"
    res = run_ctf("in.star", dry_out, dry_run=True, relion_bin="x")
    assert res["status"] == "dry-run" and not dry_out.exists()

    res = run_ctf("in.star", tmp_path / "missing", relion_bin=str(tmp_path / "nope"))
    assert res["status"] == "error" and res["returncode"] == 127
    assert str(tmp_path / "nope") in res["error"]

    res = run_ctf("in.star", tmp_path / "bad", relion_bin=_stub(tmp_path / "fail.sh", 3))
    assert res["status"] == "error" and res["returncode"] == 3

    ok_out = tmp_path / "ok"
    res = run_ctf("in.star", ok_out, relion_bin=_stub(tmp_path / "ok.sh", 0))
    assert res["status"] == "ok" and res["returncode"] == 0 and ok_out.is_dir()
