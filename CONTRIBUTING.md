# Contributing to TT-Cryo

Thank you for contributing to TT-Cryo.

## Before Opening a Pull Request

1. Keep changes focused and minimal. Do not commit model weights, MRC/EER micrographs, or STAR data files.
2. Run hygiene and unit tests locally:
   ```bash
   pytest -q tests/test_docs_hygiene.py
   ```
3. Preserve license and SPDX headers (`MIT` for core `tt_cryo/`, `Apache-2.0` for `tt_cryo/primitives/kernels/fft2d/`, `GPL-2.0-only` for `integrations/relion/`).
4. Pin any downloaded weight URLs to immutable commit SHAs or Zenodo records with SHA-256 verification and update `NOTICE`.

## License & Contributions

By submitting a pull request, you agree that your contribution is submitted under the license governing the files you modify (see `LICENSE` and `NOTICE`). Org DCO/CLA requirements may apply after repository transfer.
