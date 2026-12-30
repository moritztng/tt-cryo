"""First-run messages: missing dependencies are named, and an idle card is not reported as a fault."""

import json

import pytest

from tt_cryo import cli


def _run(argv, capsys):
    rc = cli.main(argv)
    return rc, json.loads(capsys.readouterr().out)


def _without(monkeypatch, *missing):
    real = cli._has_package
    monkeypatch.setattr(cli, "_has_package", lambda pkg: False if pkg in missing else real(pkg))


@pytest.mark.parametrize("stage", ["blush", "denoise", "pick", "rank"])
def test_dry_run_and_run_name_the_missing_dependency(stage, tmp_path, monkeypatch, capsys):
    _without(monkeypatch, "torch")
    argv = [stage, "--i", str(tmp_path / "in.mrc"), "--o", str(tmp_path / "out"), "--backend", "torch", "--json"]

    _, dry = _run(argv + ["--dry-run"], capsys)
    assert dry["data"]["backend_available"] is False
    assert dry["data"]["missing_dependencies"] == ["torch"]

    rc, data = _run(argv, capsys)
    assert rc == cli.EXIT_PREFLIGHT
    assert "pip install torch" in json.dumps(data)


@pytest.mark.parametrize("mhz, warns", [(800, False), (1350, False), (500, True)])
def test_doctor_only_warns_below_the_idle_clock(mhz, warns, monkeypatch, capsys):
    monkeypatch.setattr(cli, "scan_devices", lambda: [{"aiclk_mhz": mhz}])
    _, data = _run(["doctor", "--json"], capsys)
    names = [c["name"] for c in data["data"]["checks"]]
    assert ("aiclk_guard" in names) is warns
