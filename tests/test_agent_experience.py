"""End-to-end autonomous agent dogfood tests for the tt-microscopy AX contract."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tt_microscopy.ax import (
    AX_SCHEMA_VERSION,
    EXIT_HARDWARE,
    EXIT_OK,
    EXIT_PREFLIGHT,
    EXIT_QC_FAILED,
    EXIT_RUNTIME,
    EXIT_USAGE,
    classify_exception,
    dumps_strict_json,
    emit_output,
    sanitize_json_value,
)
from tt_microscopy.cli import main
from tt_microscopy.live import LiveConfig, LiveDashboardServer, LiveSession
from tt_microscopy.live.state import LiveStateStore
from tt_microscopy.pipeline.runner import (
    RECEIPT_FILENAME,
    plan_pipeline,
    run_pipeline,
    write_stage_receipt,
)

REQUIRED_ENVELOPE_KEYS = {
    "ok",
    "schema_version",
    "command",
    "subcommand",
    "exit_code",
    "data",
    "qc_verdict",
    "next_actions",
    "warnings",
    "error",
}


def _run_cli_json(argv: list[str], capsys) -> tuple[int, dict[str, Any]]:
    rc = main(argv)
    captured = capsys.readouterr()
    assert captured.out.strip(), f"Expected JSON on stdout for argv={argv}, got empty output (stderr={captured.err!r})"
    parsed = json.loads(captured.out)
    assert isinstance(parsed, dict)
    return rc, parsed


def _assert_valid_envelope(payload: dict[str, Any], *, expected_rc: int, expected_subcommand: str | None = None) -> None:
    missing = REQUIRED_ENVELOPE_KEYS - set(payload.keys())
    assert not missing, f"Envelope missing keys: {missing}"
    assert payload["schema_version"] == AX_SCHEMA_VERSION
    assert payload["exit_code"] == expected_rc
    assert payload["ok"] is (expected_rc == EXIT_OK)
    assert isinstance(payload["subcommand"], str) and payload["subcommand"]
    if expected_subcommand is not None:
        assert payload["subcommand"] == expected_subcommand
    assert isinstance(payload["data"], dict)
    assert isinstance(payload["warnings"], list)
    assert isinstance(payload["next_actions"], list)
    for act in payload["next_actions"]:
        assert isinstance(act, dict)
        assert isinstance(act.get("description"), str) and act["description"]
        assert isinstance(act.get("command"), str) and act["command"]

    verdict = payload["qc_verdict"]
    assert isinstance(verdict, dict)
    assert verdict.get("status") in ("pass", "warn", "fail")
    assert isinstance(verdict.get("summary"), str) and verdict["summary"]
    assert isinstance(verdict.get("checks"), list)
    assert isinstance(verdict.get("metrics"), dict)

    if expected_rc == EXIT_OK:
        assert payload["error"] is None
    else:
        assert isinstance(payload["error"], str) and payload["error"]


# ---- 1. Self-describing schema discovery ----


def test_agent_discovers_full_schema_and_help_json(capsys):
    rc, env = _run_cli_json(["schema", "--json"], capsys)
    _assert_valid_envelope(env, expected_rc=EXIT_OK, expected_subcommand="schema")

    data = env["data"]
    assert data["cli"] == "tt-microscopy"
    cmds = data["commands"]
    expected_cmds = {
        "info",
        "doctor",
        "schema",
        "build-relion",
        "motioncorr",
        "preprocess",
        "denoise",
        "pick",
        "rank",
        "blush",
        "classify2d",
        "init-model",
        "classify3d",
        "refine",
        "live",
        "run",
    }
    assert expected_cmds <= set(cmds.keys())

    # Forward-compatible hooks for polish and ctf-refine are discoverable
    all_known = set(cmds.keys()) | set(data.get("planned_commands", {}).keys())
    assert {"polish", "ctf-refine"} <= all_known

    # Exit codes table and envelope schema are documented
    exit_codes = data["exit_codes"]
    for code in (EXIT_OK, EXIT_USAGE, EXIT_PREFLIGHT, EXIT_HARDWARE, EXIT_QC_FAILED, EXIT_RUNTIME):
        assert str(code) in exit_codes
    assert "qc_verdict" in data["envelope_schema"]
    assert "next_actions" in data["envelope_schema"]

    # Single-command schema lookup
    rc2, pick_env = _run_cli_json(["schema", "pick", "--json"], capsys)
    _assert_valid_envelope(pick_env, expected_rc=EXIT_OK, expected_subcommand="schema")
    cs = pick_env["data"]["command_spec"]
    assert cs["name"] == "pick"
    assert cs["hardware"] == "blackhole_or_cpu"
    assert any("--micrographs" in opt["flags"] for opt in cs["options"])
    assert any("--mode" in opt["flags"] and opt["choices"] == ["strided", "dense"] for opt in cs["options"])

    # Global --help-json and per-subcommand --help-json bypass required args
    rc3, help_all = _run_cli_json(["--help-json"], capsys)
    _assert_valid_envelope(help_all, expected_rc=EXIT_OK, expected_subcommand="schema")
    assert "pick" in help_all["data"]["commands"]

    rc4, help_pick = _run_cli_json(["pick", "--help-json"], capsys)
    _assert_valid_envelope(help_pick, expected_rc=EXIT_OK, expected_subcommand="schema")
    assert help_pick["data"]["command_spec"]["name"] == "pick"


# ---- 2. Doctor QC verdict and actionable next_actions ----


def test_agent_runs_doctor_and_parses_qc_verdict_and_next_actions(capsys):
    rc, env = _run_cli_json(["doctor", "--json"], capsys)
    assert rc in (EXIT_OK, EXIT_PREFLIGHT)
    _assert_valid_envelope(env, expected_rc=rc, expected_subcommand="doctor")
    assert env["qc_verdict"]["metrics"]["checks_ok"] >= 1
    assert len(env["next_actions"]) >= 1
    assert any("tt-microscopy" in a["command"] for a in env["next_actions"])


# ---- 3. Structured JSON errors on EVERY failure path ----


@pytest.mark.parametrize(
    "argv",
    [
        ["--json"],
        ["nonexistent-cmd", "--json"],
        ["pick", "--bogus-flag", "--json"],
        ["pick", "--json"],
        ["build-relion", "--preset", "invalid-preset", "--json"],
        ["schema", "no-such-command", "--json"],
        ["preprocess", "--stage", "extract", "--i", "mics.star", "--o", "out", "--json"],
        ["refine", "--ranks", "2", "--dry-run", "--json", "--", "--i", "p.star"],
        ["live", "start", "--json"],
    ],
)
def test_agent_validation_errors_emit_strict_json_exit_2(argv: list[str], capsys):
    rc, env = _run_cli_json(argv, capsys)
    assert rc == EXIT_USAGE
    _assert_valid_envelope(env, expected_rc=EXIT_USAGE)
    assert env["qc_verdict"]["status"] == "fail"
    assert len(env["next_actions"]) >= 1


def test_agent_missing_binary_emits_json_exit_3(capsys, tmp_path: Path):
    rc, env = _run_cli_json(
        [
            "classify2d",
            "--relion-bin",
            str(tmp_path / "missing_relion"),
            "--json",
            "--",
            "--i",
            "particles.star",
            "--o",
            "out/run",
        ],
        capsys,
    )
    assert rc == EXIT_PREFLIGHT
    _assert_valid_envelope(env, expected_rc=EXIT_PREFLIGHT, expected_subcommand="classify2d")
    assert any("build-relion" in a["command"] or "doctor" in a["command"] for a in env["next_actions"])


def test_agent_uncaught_exception_emits_json_without_traceback(monkeypatch, capsys):
    import tt_microscopy.cli as cli_mod

    def _boom(_args):
        raise RuntimeError("Simulated Tenstorrent device AICLK fault")

    monkeypatch.setattr(cli_mod, "_cmd_info", _boom)
    rc, env = _run_cli_json(["info", "--json"], capsys)
    assert rc == EXIT_HARDWARE
    _assert_valid_envelope(env, expected_rc=EXIT_HARDWARE, expected_subcommand="info")
    assert "AICLK" in env["error"]


def test_exception_classification_codes():
    assert classify_exception(ValueError("bad arg")) == EXIT_USAGE
    assert classify_exception(FileNotFoundError("no file")) == EXIT_USAGE
    assert classify_exception(ModuleNotFoundError("no pkg")) == EXIT_PREFLIGHT
    assert classify_exception(RuntimeError("ttnn Blackhole device hung")) == EXIT_HARDWARE
    assert classify_exception(RuntimeError("generic crash")) == EXIT_RUNTIME


# ---- 4. Every subcommand emits clean JSON envelope with zero stdout noise ----


def test_every_subcommand_emits_valid_json_envelope(capsys, tmp_path: Path):
    invocations: list[tuple[str, list[str]]] = [
        ("info", ["info", "--json"]),
        ("doctor", ["doctor", "--json"]),
        ("schema", ["schema", "--json"]),
        ("build-relion", ["build-relion", "--preset", "standard", "--out", str(tmp_path / "rel"), "--dry-run", "--json"]),
        ("motioncorr", ["motioncorr", "--i", "movies.star", "--o", str(tmp_path / "mc"), "--dry-run", "--json"]),
        ("preprocess", ["preprocess", "--stage", "ctf", "--i", "mics.star", "--o", str(tmp_path / "ctf"), "--dry-run", "--json"]),
        ("denoise", ["denoise", "--i", "mics.star", "--o", str(tmp_path / "den"), "--dry-run", "--json"]),
        ("pick", ["pick", "--i", "mics.star", "--o", str(tmp_path / "pick"), "--dry-run", "--json"]),
        ("rank", ["rank", "--i", "Class2D/job006", "--o", str(tmp_path / "rank"), "--dry-run", "--json"]),
        ("blush", ["blush", "--i", "half1.mrc", "--o", str(tmp_path / "b.mrc"), "--dry-run", "--json"]),
        ("classify2d", ["classify2d", "--dry-run", "--json", "--", "--i", "p.star", "--o", "c2d/run"]),
        ("init-model", ["init-model", "--dry-run", "--json", "--", "--i", "p.star", "--o", "im/run"]),
        ("classify3d", ["classify3d", "--dry-run", "--json", "--", "--i", "p.star", "--o", "c3d/run"]),
        ("refine", ["refine", "--dry-run", "--json", "--", "--i", "p.star", "--o", "ref/run"]),
        ("run", ["run", "--i", "movies.star", "--o", str(tmp_path / "pipe"), "--stages", "denoise,pick", "--dry-run", "--json"]),
        ("live", ["live", "start", "--watch", str(tmp_path / "w"), "--out", str(tmp_path / "l"), "--dry-run", "--json"]),
    ]

    for expected_subcmd, argv in invocations:
        rc, env = _run_cli_json(argv, capsys)
        assert rc == EXIT_OK, f"Failed for {expected_subcmd}: {env}"
        _assert_valid_envelope(env, expected_rc=EXIT_OK, expected_subcommand=expected_subcmd)


# ---- 5. Idempotent resumable pipeline runs with receipts ----


def test_pipeline_receipts_idempotent_resume_and_invalidation(tmp_path: Path, monkeypatch, capsys):
    inp = tmp_path / "movies.star"
    inp.write_text("data_\n_rlnMicrographMovieName\nm01.mrc\n", encoding="utf-8")
    out_dir = tmp_path / "pipe"

    # Dry run via CLI
    rc_dry, env_dry = _run_cli_json(
        ["run", "--i", str(inp), "--o", str(out_dir), "--stages", "denoise,pick", "--dry-run", "--json"],
        capsys,
    )
    _assert_valid_envelope(env_dry, expected_rc=EXIT_OK, expected_subcommand="run")

    # Execute via run_pipeline with fake runner
    plan = plan_pipeline(inp, out_dir, stages=["denoise", "pick"], chip=0)
    calls: list[str] = []

    def fake_runner(cmd: list[str]) -> int:
        out_idx = cmd.index("--o") + 1
        stage_out = Path(cmd[out_idx])
        if "denoise" in cmd:
            calls.append("denoise")
            (stage_out / "m01_denoised.mrc").write_bytes(b"MRC_DENOISED")
            return 0
        if "pick" in cmd:
            calls.append("pick")
            (stage_out / "m01_topaz.star").write_text("data_\n", encoding="utf-8")
            return 0
        return 1

    rc1, res1, err1 = run_pipeline(plan, resume=False, runner=fake_runner)
    assert rc1 == EXIT_OK and err1 is None
    assert calls == ["denoise", "pick"]
    assert all(not r.resumed for r in res1)

    # Verify receipts were written with required fields
    for r in res1:
        rpath = Path(r.output_dir) / RECEIPT_FILENAME
        assert rpath.is_file()
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        assert rec["stage"] == r.stage
        assert rec["status"] == "ok"
        assert rec["returncode"] == 0
        assert rec["input_fingerprint"] and rec["input_fingerprint"] != "missing"
        assert isinstance(rec["cli_args"], list)
        assert rec["qc_verdict"]["status"] == "pass"
        assert rec["timestamp"].endswith("Z")

    # Second run with --resume skips both completed stages
    calls.clear()
    rc2, res2, err2 = run_pipeline(plan, resume=True, runner=fake_runner)
    assert rc2 == EXIT_OK and err2 is None
    assert calls == []
    assert [r.status for r in res2] == ["skipped", "skipped"]
    assert all(r.resumed for r in res2)

    # Corrupt/failed receipt on stage 2 causes --resume to skip stage 1 and re-run stage 2
    pick_receipt = Path(plan.steps[1].output_dir) / RECEIPT_FILENAME
    bad_rec = json.loads(pick_receipt.read_text(encoding="utf-8"))
    bad_rec["status"] = "error"
    bad_rec["returncode"] = 6
    pick_receipt.write_text(json.dumps(bad_rec), encoding="utf-8")

    calls.clear()
    rc3, res3, err3 = run_pipeline(plan, resume=True, runner=fake_runner)
    assert rc3 == EXIT_OK and err3 is None
    assert calls == ["pick"]
    assert [r.resumed for r in res3] == [True, False]

    # Modifying input file invalidates fingerprint and triggers clean re-run
    inp.write_text("data_\n_rlnMicrographMovieName\nm01.mrc\nm02.mrc\n", encoding="utf-8")
    calls.clear()
    rc4, res4, err4 = run_pipeline(plan, resume=True, runner=fake_runner)
    assert rc4 == EXIT_OK and err4 is None
    assert "denoise" in calls

    # Verify CLI `run --resume --json` exposes skipped_resumed and executed lists
    import tt_microscopy.cli as cli_mod

    monkeypatch.setattr(cli_mod, "run_pipeline", lambda p, **kw: run_pipeline(p, runner=fake_runner, **kw))
    rc_cli, env_cli = _run_cli_json(
        ["run", "--i", str(inp), "--o", str(out_dir), "--stages", "denoise,pick", "--resume", "--json"],
        capsys,
    )
    _assert_valid_envelope(env_cli, expected_rc=EXIT_OK, expected_subcommand="run")
    assert env_cli["skipped_resumed"] == ["denoise", "pick"]
    assert env_cli["executed"] == []


# ---- 6. Live server /api/qc-verdict endpoint ----


def test_live_server_qc_verdict_endpoint(tmp_path: Path):
    watch = tmp_path / "watch"
    watch.mkdir()
    out = tmp_path / "live_out"
    cfg = LiveConfig(watch_dir=watch, out_dir=out, devices=[], host="127.0.0.1", port=0, backend="cpu")
    session = LiveSession(cfg)
    server = LiveDashboardServer(session, host="127.0.0.1", port=0)
    url = server.start()
    try:
        with urllib.request.urlopen(f"{url}/api/qc-verdict", timeout=5.0) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        assert body["ok"] is True
        assert body["schema_version"] == AX_SCHEMA_VERSION
        assert body["command"] == "live"
        assert body["qc_verdict"]["status"] in ("pass", "warn", "fail")
        assert isinstance(body["qc_verdict"]["checks"], list)
        assert isinstance(body["next_actions"], list)

        with urllib.request.urlopen(f"{url}/api/classes?include_images=0", timeout=5.0) as resp2:
            assert resp2.status == 200
            cls_body = json.loads(resp2.read().decode("utf-8"))
        assert "classes" in cls_body
        for cls in cls_body["classes"]:
            assert "image_data_url" not in cls
    finally:
        server.stop()
        session.stop()


# ---- 7. Subprocess dogfood + zero em dashes hygiene ----


def test_subprocess_agent_dogfood_strict_json_stdout():
    # Verify real subprocess invocation has zero stray stdout noise on both success and error
    ok_proc = subprocess.run(
        [sys.executable, "-m", "tt_microscopy.cli", "schema", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == EXIT_OK
    ok_data = json.loads(ok_proc.stdout)
    assert ok_data["ok"] is True
    assert "pick" in ok_data["data"]["commands"]

    err_proc = subprocess.run(
        [sys.executable, "-m", "tt_microscopy.cli", "pick", "--not-a-real-flag", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert err_proc.returncode == EXIT_USAGE
    err_data = json.loads(err_proc.stdout)
    assert err_data["ok"] is False
    assert err_data["exit_code"] == EXIT_USAGE
    assert err_data["error"]


def _parse_strict_rfc8259(raw: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"Non-RFC-8259 JSON token: {token}")

    return json.loads(raw, parse_constant=_reject_constant)


def test_strict_json_sanitization_ax_receipt_and_live(tmp_path: Path, capsys, monkeypatch):
    import numpy as np

    sample = {
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "np_nan32": np.float32(np.nan),
        "np_inf64": np.float64(np.inf),
        "np_ok32": np.float32(1.25),
        "np_int": np.int64(7),
        "nested": (1.5, float("nan"), {"x": float("-inf"), "ok": True}),
    }
    sanitized = sanitize_json_value(sample)
    assert sanitized["nan"] is None
    assert sanitized["pos_inf"] is None
    assert sanitized["neg_inf"] is None
    assert sanitized["np_nan32"] is None
    assert sanitized["np_inf64"] is None
    assert sanitized["np_ok32"] == pytest.approx(1.25)
    assert sanitized["np_int"] == 7
    assert sanitized["nested"] == [1.5, None, {"x": None, "ok": True}]

    strict_text = dumps_strict_json(sample)
    parsed = _parse_strict_rfc8259(strict_text)
    assert parsed["nan"] is None
    assert parsed["pos_inf"] is None
    assert parsed["neg_inf"] is None
    assert parsed["nested"][1] is None

    # 1. emit_output(..., as_json=True) produces strict RFC-8259 JSON
    emit_output(
        "pick",
        {"ctf_fit_a": float("nan"), "drift_a": float("inf"), "count": 42},
        as_json=True,
        text_lines=[],
        exit_code=EXIT_OK,
    )
    emitted = _parse_strict_rfc8259(capsys.readouterr().out)
    assert emitted["ctf_fit_a"] is None
    assert emitted["drift_a"] is None
    assert emitted["data"]["ctf_fit_a"] is None
    assert emitted["count"] == 42

    # 2. Pipeline receipt serialization sanitizes non-finite floats
    inp = tmp_path / "movies.star"
    inp.write_text("data_movies\n", encoding="utf-8")
    plan = plan_pipeline(inp, tmp_path / "run_out", stages=["denoise"])
    rpath = write_stage_receipt(
        plan.steps[0],
        status="ok",
        returncode=0,
        elapsed_s=float("nan"),
        input_fingerprint="abc123",
    )
    receipt = _parse_strict_rfc8259(rpath.read_text(encoding="utf-8"))
    assert receipt["elapsed_s"] is None

    # 3. LiveStateStore JSON snapshot + HTTP /api/status sanitize non-finite floats
    store = LiveStateStore(tmp_path / "live_state")
    snap_path = store.write_json_snapshot({"stats": {"ctf_median_a": float("nan"), "drift_a": float("-inf")}})
    snap_data = _parse_strict_rfc8259(snap_path.read_text(encoding="utf-8"))
    assert snap_data["stats"]["ctf_median_a"] is None
    assert snap_data["stats"]["drift_a"] is None
    store.close()

    watch = tmp_path / "watch"
    watch.mkdir()
    cfg = LiveConfig(watch_dir=watch, out_dir=tmp_path / "live_srv", devices=[], host="127.0.0.1", port=0, backend="cpu")
    session = LiveSession(cfg)
    orig_snapshot = session.status_snapshot
    monkeypatch.setattr(
        session,
        "status_snapshot",
        lambda: {**orig_snapshot(), "debug_nonfinite": {"nan": float("nan"), "inf": float("inf")}},
    )
    server = LiveDashboardServer(session, host="127.0.0.1", port=0)
    url = server.start()
    try:
        with urllib.request.urlopen(f"{url}/api/status", timeout=5.0) as resp:
            assert resp.status == 200
            body = _parse_strict_rfc8259(resp.read().decode("utf-8"))
        assert body["debug_nonfinite"] == {"nan": None, "inf": None}
    finally:
        server.stop()
        session.stop()


def test_zero_em_dashes_in_ax_files():
    repo_root = Path(__file__).resolve().parent.parent
    checked = [
        repo_root / "tt_microscopy" / "ax.py",
        repo_root / "tt_microscopy" / "cli.py",
        repo_root / "tt_microscopy" / "pipeline" / "runner.py",
        repo_root / "tt_microscopy" / "live" / "server.py",
        repo_root / "AGENTS.md",
        repo_root / "skills" / "tt-microscopy" / "SKILL.md",
        repo_root / "tests" / "test_agent_experience.py",
    ]
    for path in checked:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found em dash in {path}"
