"""Packaging, module entry-point, and README/schema/link drift guards (host-only, no TT device)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import tt_cryo

REPO_ROOT = Path(__file__).resolve().parents[1]


def _reject_non_rfc8259_constant(token: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {token}")


def _read_pyproject_version() -> str:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(text)
        return str(data["project"]["version"])
    except ModuleNotFoundError:
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
        assert m is not None, "Could not parse [project].version from pyproject.toml"
        return m.group(1)


def _run_module_schema() -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "tt_cryo", "schema", "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"python -m tt_cryo schema --json failed ({proc.returncode}): {proc.stderr}"
    payload = json.loads(proc.stdout, parse_constant=_reject_non_rfc8259_constant)
    json.dumps(payload, allow_nan=False)
    return payload


def test_python_m_tt_cryo_schema_rfc8259_json() -> None:
    """python -m tt_cryo schema --json exits 0 and emits strict RFC-8259 JSON."""
    payload = _run_module_schema()
    assert payload["ok"] is True
    assert payload["exit_code"] == 0
    assert payload["command"] == "schema"
    assert isinstance(payload["data"]["commands"], dict)
    assert len(payload["data"]["commands"]) >= 14


def test_python_m_tt_cryo_propagates_exit_code() -> None:
    """tt_cryo.__main__ must propagate cli.main's return code as the process exit code."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "tt_cryo", "refine", "--dry-run", "--json"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, f"expected exit 2 from cli.main, got {proc.returncode}: {proc.stderr}"
    assert json.loads(proc.stdout)["status"] == "error"


def test_version_matches_pyproject() -> None:
    """tt_cryo.__version__ matches [project].version in pyproject.toml."""
    assert tt_cryo.__version__ == _read_pyproject_version()


def test_readme_doc_links_resolve() -> None:
    """Every relative docs/*.md link in README.md resolves to an existing file."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    links = sorted(set(re.findall(r"\((docs/[^)#\s]+\.md)\)", readme)))
    assert len(links) >= 5, f"Expected >=5 docs/*.md links in README.md, found {links}"
    missing = [rel for rel in links if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"Broken docs/*.md links in README.md: {missing}"


def test_readme_pipeline_stages_commands_exist_in_schema() -> None:
    """Every subcommand named in README.md's Pipeline section exists in schema --json."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"(?ms)^## Pipeline\b(.*?)(?=^## |\Z)", readme)
    assert m is not None, "README.md is missing '## Pipeline' section"
    section = m.group(1)

    # Bullets name commands as `tt-cryo motioncorr` or bare `denoise`; flags and file suffixes are skipped.
    documented = sorted(set(re.findall(r"`(?:tt-cryo\s+)?([a-z][a-z0-9-]*)`", section)))
    assert len(documented) >= 10, f"Expected >=10 subcommands in Pipeline section, found {documented}"

    payload = _run_module_schema()
    schema_commands = set(payload["data"]["commands"].keys())
    missing = [cmd for cmd in documented if cmd not in schema_commands]
    assert not missing, (
        f"README.md Pipeline subcommands missing from schema --json: {missing} "
        f"(available: {sorted(schema_commands)})"
    )
