# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public GitHub issue.

- **Contact:** Use GitHub Private Vulnerability Reporting on this repository, or email `[security contact pending org transfer]` (placeholder prior to Tenstorrent org transfer).
- **Response target:** We aim to acknowledge reports within 48 hours.

## Weight Download & Deserialization

- Topaz (`tt_cryo/pick/topaz.py`) and Topaz-Denoise (`tt_cryo/pick/denoise.py`) weights are fetched from a pinned `tbepler/topaz` commit SHA, verified against SHA-256 digests on download and cache hit, and loaded with `torch.load(..., weights_only=True)`.
- ClassRanker (`tt_cryo/pick/class_ranker.py`) and Blush (`tt_cryo/refine/blush.py`) weights are SHA-256 verified on download. They currently retain `weights_only=False` until live checkpoint compatibility with `weights_only=True` is verified; only load local checkpoints from trusted sources.
