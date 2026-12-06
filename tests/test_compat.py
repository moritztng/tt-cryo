"""Backward-compatibility tests for the thin tt_relion shim."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

import tt_cryo
import tt_relion


@pytest.mark.parametrize(
    "legacy_name,canonical_name",
    [
        ("tt_relion.cli", "tt_cryo.cli"),
        ("tt_relion.device", "tt_cryo.primitives.device"),
        ("tt_relion.kdir", "tt_cryo.primitives.kdir"),
        ("tt_relion.relion", "tt_cryo.refine.relion"),
        ("tt_relion.device_server", "tt_cryo.refine.device_server"),
        ("tt_relion.fast_ops", "tt_cryo.refine.fast_ops"),
        ("tt_relion.prep", "tt_cryo.refine.prep"),
        ("tt_relion.record", "tt_cryo.refine.record"),
        ("tt_relion.splat", "tt_cryo.refine.splat"),
        ("tt_relion.sums", "tt_cryo.refine.sums"),
        ("tt_relion.wavg_wire", "tt_cryo.refine.wavg_wire"),
    ],
)
def test_legacy_module_aliases_canonical(legacy_name: str, canonical_name: str):
    legacy_mod = importlib.import_module(legacy_name)
    canonical_mod = importlib.import_module(canonical_name)
    assert legacy_mod is canonical_mod


def test_legacy_version_matches():
    assert tt_relion.__version__ == tt_cryo.__version__


def test_legacy_cli_entrypoint():
    proc = subprocess.run(
        [sys.executable, "-m", "tt_relion.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"tt-cryo {tt_cryo.__version__}" in proc.stdout
