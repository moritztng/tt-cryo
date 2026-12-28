"""Host-CPU gate leg for tt_cryo.preprocess.extract (RELION particle extraction).

RELION rejects ``--norm`` without ``--bg_radius`` (preprocessing.cpp: "please provide a
radius for a circle that defines the background area when normalising"). These tests
encode that contract so a default ``tt-cryo preprocess --stage extract`` cannot ship a
command RELION refuses. Host only, no chip.
"""

from __future__ import annotations

import stat
import sys

import pytest

from tt_cryo.preprocess.extract import build_extract_command, run_extract

STUB = """#!{python}
import sys
args = sys.argv[1:]
open({argv_file!r}, "w").write(" ".join(args))
if "--norm" in args:
    if "--bg_radius" not in args or int(args[args.index("--bg_radius") + 1]) < 0:
        sys.stderr.write("ERROR: please provide a radius for a circle that defines the background area when normalising\\n")
        sys.exit(1)
sys.exit(0)
"""


def _opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


@pytest.mark.parametrize("box,scale", [(256, None), (256, 128), (512, 64)])
def test_extract_command_satisfies_relion_norm_contract(box, scale):
    cmd = build_extract_command("m.star", "c.star", "out", extract_size=box, scale=scale)
    assert "--norm" in cmd
    assert "--bg_radius" in cmd, "RELION rejects --norm without --bg_radius"
    out_box = scale or box
    assert 0 < int(_opt(cmd, "--bg_radius")) <= out_box // 2


def test_explicit_bg_diameter_converted_to_output_pixels():
    cmd = build_extract_command("m.star", "c.star", "out", extract_size=256, scale=128, bg_diameter=192)
    assert _opt(cmd, "--bg_radius") == "48"
    cmd = build_extract_command("m.star", "c.star", "out", extract_size=256, bg_diameter=192)
    assert _opt(cmd, "--bg_radius") == "96"


def test_no_norm_needs_no_bg_radius():
    cmd = build_extract_command("m.star", "c.star", "out", norm=False, invert_contrast=False)
    assert "--norm" not in cmd and "--bg_radius" not in cmd and "--invert_contrast" not in cmd


def test_flag_mapping_ranks_and_part_dir():
    cmd = build_extract_command("m.star", "c.star", "out//", ranks=4, relion_bin="rp", mpirun="mpi")
    assert cmd[:4] == ["mpi", "-n", "4", "rp"]
    assert _opt(cmd, "--part_dir") == "out/"


def test_run_extract_through_relion_stub(tmp_path):
    argv_file = tmp_path / "argv.txt"
    exe = tmp_path / "relion_preprocess"
    exe.write_text(STUB.format(python=sys.executable, argv_file=str(argv_file)))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    res = run_extract("m.star", "c.star", tmp_path / "o", relion_bin=str(exe))
    assert res["status"] == "ok", res
    assert res["returncode"] == 0
    assert "--bg_radius" in argv_file.read_text()


def test_run_extract_missing_executable(tmp_path):
    res = run_extract("m.star", "c.star", tmp_path / "o", relion_bin=str(tmp_path / "nope"))
    assert res["status"] == "error" and res["returncode"] == 127
