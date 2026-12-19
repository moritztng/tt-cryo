#!/usr/bin/env python3
"""Release gate: the device test suite on one Blackhole chip.

    python scripts/release_gate.py --chip N

Runs every test in tests/ with the device opt-ins switched on, pinned to /dev/tenstorrent/N, one pytest
process per file: some host tests install stand-in ttnn modules at import, and in a shared process those
would shadow the real ttnn for every device test collected after them.
A release ships only if this exits 0. It fails on any failed test, and also when a device
test is skipped, since a skipped parity test proves nothing about the chip.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEG = "device-suite"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chip", type=int, required=True, help="/dev/tenstorrent index to run on")
    a, pytest_args = ap.parse_known_args()
    if pytest_args and pytest_args[0] == "--":
        pytest_args = pytest_args[1:]
    env = dict(os.environ, TT_VISIBLE_DEVICES=str(a.chip), TT_CRYO_DEVICE_TESTS="1", TT_RUN_DEVICE_TESTS="1")
    fails, skipped = [], []
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", str(f.relative_to(ROOT)),
               "--chip", str(a.chip), *pytest_args]
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        out = p.stdout + p.stderr
        sys.stdout.write(out)
        sys.stdout.flush()
        if p.returncode not in (0, 5):   # 5: nothing collected, e.g. -k matched no test in this file
            fails.append(f.name)
        # a device test that skips with the opt-ins set means the chip never ran it
        skipped += [l for l in out.splitlines() if l.startswith("SKIPPED") and re.search(r"device|chip|Blackhole|TT_", l)]
    ok = not fails and not skipped
    print(f"{LEG}: {'PASS' if ok else 'FAIL'} chip={a.chip} failed_files={','.join(fails) or '-'} device_skips={len(skipped)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
