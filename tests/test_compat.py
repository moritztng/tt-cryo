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


_DEVICE_SHIM_PROBE = """
import importlib, sys, types
try:
    import ttnn  # real ttnn on a serving host
except ImportError:  # CPU host: the shim only needs importable names
    sys.modules["ttnn"] = types.SimpleNamespace(TILE_LAYOUT=0, ROW_MAJOR_LAYOUT=1, Tensor=object)
legacy = importlib.import_module(sys.argv[1])
canonical = importlib.import_module(sys.argv[2])
assert legacy is canonical, (legacy, canonical)
assert legacy.__name__.startswith("tt_cryo."), legacy.__name__
for name in sys.argv[3:]:
    assert callable(getattr(legacy, name)), name
print("ok")
"""


@pytest.mark.parametrize(
    "legacy_name,canonical_name,exports",
    [
        ("tt_relion.oz_fused", "tt_cryo.refine.oz_fused", ["oz_fused", "oz_combine"]),
        ("tt_relion.proj_lerp", "tt_cryo.refine.proj_lerp", ["proj_lerp", "corner_table"]),
    ],
)
def test_legacy_device_module_aliases_canonical(legacy_name, canonical_name, exports):
    """Old scripts do ``from tt_relion.oz_fused import oz_fused``; these shims import ttnn at module top, so
    the lazy-shim test above cannot cover them. Fresh process so no stand-in ttnn leaks across tests."""
    proc = subprocess.run(
        [sys.executable, "-c", _DEVICE_SHIM_PROBE, legacy_name, canonical_name, *exports],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr[-2000:]
