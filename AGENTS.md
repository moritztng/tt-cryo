# AGENTS.md — Driving `tt-microscopy` with AI agents

Machine-first reference for installing, building, running, and testing `tt-microscopy`.

## CLI contract

Install in editable mode (`pip install -e .`) to expose `tt-microscopy` (and the backward-compatible
`tt-relion` alias). Every subcommand supports `--json` for structured output and returns exit code
`0` on success, non-zero on error.

```bash
tt-microscopy info --json
tt-microscopy doctor --json
tt-microscopy build-relion --preset galaxy --out ./relion-build --dry-run --json
tt-microscopy preprocess --stage motioncorr --i movies.star --o MotionCorr/job001 --dry-run --json
tt-microscopy refine --preset galaxy --ranks 9 --threads 288 --pool 12 --dry-run --json -- --i particles.star --o Refine3D/job001/run
tt-microscopy run --i movies.star --o pipeline_out --dry-run --json
```

### Subcommands

- `info`: version, repository paths, presets, pipeline stages, headline verified benchmarks.
- `doctor`: host-only preflight reading `/dev/tenstorrent/*` and sysfs `tt_aiclk` without opening any card.
- `build-relion`: clone `3dem/relion` `ver5.0`, apply verified patch stack (`galaxy`, `standard`, `cpu-fixes`), build.
- `preprocess`: host-CPU `motioncorr`, `ctf` (CTFFIND5/4), and `extract` wrappers.
- `denoise`, `pick`, `rank`: Tenstorrent ML micrograph denoising, particle picking, and 2D class ranking.
- `classify2d`, `init-model`, `classify3d`, `refine`: RELION-5 stages via `src/acc/tt` (auto-injects `--cpu` and sets `MAX_MPI_P2P_BLOCK=1073741824`; `refine` accepts `--blush` and enforces `--ranks >= 3` unless `--allow-single-rank`).
- `blush`: standalone Blush 3D U-Net map regularization on Tenstorrent.
- `run`: STAR-native end-to-end pipeline planner and runner.

## Hardware and measurement rules

- **Never open a Tenstorrent card implicitly** during host-only checks. `tt-microscopy doctor` reads sysfs only.
- **Record AICLK during timed runs**: Blackhole throughput scales with AICLK. Sample
  `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during the run; below 1200 MHz is a clock-throttling
  artifact, not a valid performance measurement.
- **Parity bar**: final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on the same
  dataset (EMPIAR-10028 band: 3.2266-3.2704 A masked, worst FSC shell within 0.02 of GPU seed floor).

## Repository map

- `tt_microscopy/cli.py`: unified `tt-microscopy` CLI.
- `tt_microscopy/io/`: pure-Python/NumPy RELION STAR (`star.py`) and MRC2014 (`mrc.py`) helpers.
- `tt_microscopy/primitives/`: device management (`device.py`), 2D FFT (`fft2d.py`), content-hashed kernel cache (`kdir.py`), Apache-2.0 Metalium kernels (`kernels/`).
- `tt_microscopy/preprocess/`: host-CPU MotionCorr, CTFFIND, and particle extraction wrappers.
- `tt_microscopy/pick/`: ML particle picking, denoising, and 2D class ranking on Blackhole.
- `tt_microscopy/refine/`: RELION-5 Tenstorrent E-step engine (`relion.py`, `resident.py`, `device_server.py`, `splat.py`, `sums.py`, etc.) and Blush regularization.
- `tt_microscopy/pipeline/`: STAR-native end-to-end orchestration (`runner.py`).
- `tt_relion/`: thin backward-compatibility shim re-exporting from `tt_microscopy`.
- `integrations/relion/`: GPL-2.0 RELION 5 (`ver5.0`) patches and C++ bridge (`src_acc_tt/`).
- `skills/tt-microscopy/SKILL.md`: installable Agent Skill for driving `tt-microscopy`.
- `docs/`: architecture (`architecture.md`), resident E-step (`resident-estep.md`), particle prep (`particle-prep.md`).
- `tests/`: host-side and optional `--chip N` device pytest suite (`pytest tests/`).
