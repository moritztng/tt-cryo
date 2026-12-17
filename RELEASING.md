# Releasing

A release is cut only after both of these pass on the release commit:

1. Host tests: `pytest tests/` (no card needed).
2. Device gate, mandatory: `python scripts/release_gate.py --chip N` on a free Blackhole chip.
   It runs the whole suite with the device parity tests switched on and fails if any test
   fails or a device test is skipped.

Then bump the version in `pyproject.toml`, tag `vX.Y.Z`, and push the tag.
