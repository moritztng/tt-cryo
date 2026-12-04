"""Backward-compatibility tests for the thin tt_relion shim."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

import tt_microscopy
import tt_relion


@pytest.mark.parametrize(
    "legacy_name,canonical_name",
    [
        ("tt_relion.cli", "tt_microscopy.cli"),
        ("tt_relion.device", "tt_microscopy.primitives.device"),
        ("tt_relion.kdir", "tt_microscopy.primitives.kdir"),
        ("tt_relion.relion", "tt_microscopy.refine.relion"),
        ("tt_relion.device_server", "tt_microscopy.refine.device_server"),
        ("tt_relion.fast_ops", "tt_microscopy.refine.fast_ops"),
        ("tt_relion.prep", "tt_microscopy.refine.prep"),
        ("tt_relion.record", "tt_microscopy.refine.record"),
        ("tt_relion.splat", "tt_microscopy.refine.splat"),
        ("tt_relion.sums", "tt_microscopy.refine.sums"),
        ("tt_relion.wavg_wire", "tt_microscopy.refine.wavg_wire"),
    ],
)
def test_legacy_module_aliases_canonical(legacy_name: str, canonical_name: str):
    legacy_mod = importlib.import_module(legacy_name)
    canonical_mod = importlib.import_module(canonical_name)
    assert legacy_mod is canonical_mod


def test_legacy_version_matches():
    assert tt_relion.__version__ == tt_microscopy.__version__


def test_legacy_cli_entrypoint():
    proc = subprocess.run(
        [sys.executable, "-m", "tt_relion.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"tt-microscopy {tt_microscopy.__version__}" in proc.stdout
