# AGENTS.md: Driving `tt-cryo` with AI agents

Machine-first reference for discovering, installing, building, running, and testing `tt-cryo`.

## Agent Experience (AX) CLI contract

Install in editable mode (`pip install -e .`) to expose `tt-cryo` (and the backward-compatible
`tt-relion` alias). Every subcommand supports `--json` for structured output (clean JSON on stdout;
progress and child logs on stderr).

### 1. Self-describing schema discovery

Discover every command, flag, type, default, choice, I/O contract, hardware target, and exit code in one call:

```bash
tt-cryo schema --json
tt-cryo schema pick --json
tt-cryo --help-json
tt-cryo refine --help-json
```

`schema` inspects the live `argparse` tree plus stage I/O contracts for every subcommand.

### 2. Uniform JSON envelope and structured errors

Every `--json` response (success or failure, including argparse validation errors, unknown flags, invalid presets, missing files, or uncaught exceptions) emits valid JSON on stdout with consistent top-level fields:

- `ok`: `true` when `exit_code == 0`, `false` otherwise.
- `schema_version`: `"1.0"`.
- `subcommand`: canonical CLI subcommand string (e.g. `"doctor"`, `"pick"`, `"refine"`).
- `command`: subcommand string, or the resolved subprocess argv list for subprocess-wrapping stages (`preprocess`, `motioncorr`, `refine`, `classify2d`, `classify3d`, `init-model`).
- `exit_code`: deterministic integer exit code (`0`, `2`, `3`, `4`, `5`, or `6`).
- `data`: command-specific payload dictionary (backward-compatible top-level keys are also preserved).
- `qc_verdict`: `{"status": "pass" | "warn" | "fail", "summary": "...", "checks": [...], "metrics": {...}}`.
- `next_actions`: list of `{"description": "...", "command": "tt-cryo ..."}` copy-pasteable follow-ups.
- `warnings`: list of non-fatal warning strings.
- `error`: actionable error string when `ok` is `false`, else `null`.
- `remediation`: concrete recovery step when `ok` is `false`, else `null`.

### 3. Deterministic exit codes

| Exit code | Name | Meaning |
|---:|---|---|
| `0` | `OK` | Success |
| `2` | `USAGE_ERROR` | Usage, argument, preset, or input validation error |
| `3` | `PREFLIGHT_ERROR` | Preflight check failed, or missing dependency/binary |
| `4` | `HARDWARE_ERROR` | Tenstorrent device or AICLK throttling fault |
| `5` | `QC_FAILED` | QC or numerical parity gate failed |
| `6` | `RUNTIME_ERROR` | Runtime or stage execution error |

### 4. Subcommands

```bash
tt-cryo schema --json
tt-cryo info --json
tt-cryo doctor --json
tt-cryo build-relion --preset galaxy --out ./relion-build --dry-run --json
tt-cryo motioncorr --i movies.star --o MotionCorr/job001 --backend blackhole --chip 0 --dry-run --json
tt-cryo preprocess --stage ctf --i MotionCorr/job001/corrected_micrographs.star --o CtfFind/job002 --dry-run --json
tt-cryo denoise --micrographs CtfFind/job002/micrographs_ctf.star --out Denoise/job003 --chip 0 --dry-run --json
tt-cryo pick --micrographs Denoise/job003 --out Pick/job004 --chip 0 --dry-run --json
tt-cryo rank --optimiser Class2D/job006 --out Select/job007 --chip 0 --dry-run --json
tt-cryo blush --in-map half1.mrc --out-map half1_blush.mrc --chip 0 --dry-run --json
tt-cryo classify2d --preset workstation --vdam --dry-run --json -- --i particles.star --o Class2D/job006/run --K 50
tt-cryo init-model --preset workstation --vdam --dry-run --json -- --i particles.star --o InitialModel/job008/run --denovo_3dref
tt-cryo classify3d --preset workstation --dry-run --json -- --i particles.star --ref init.mrc --o Class3D/job009/run --K 3
tt-cryo refine --preset galaxy --ranks 9 --threads 288 --pool 12 --blush --dry-run --json -- --i particles.star --o Refine3D/job010/run
tt-cryo ctf-refine --i Refine3D/job010/run_data.star --half1 half1.mrc --half2 half2.mrc --o CtfRefine/job011 --fit-defocus --fit-beamtilt --fit-aberrations --fit-aniso-mag --chip 0 --dry-run --json
tt-cryo polish --i Refine3D/job010/run_data.star --movies-dir Movies/ --half1 half1.mrc --half2 half2.mrc --o Polish/job012 --polish --chip 0 --dry-run --json
tt-cryo run --i movies.star --o pipeline_out --preset workstation --particle-diameter 200 --movies-dir Movies/ --blush --resume --dry-run --json
tt-cryo live start --watch ./movies --out ./live_out --devices 0,1,2,3 --dry-run --json
```

- `schema`: live CLI schema, options, I/O contracts, exit codes, and JSON envelope definition.
- `info`: version, repository paths, presets, pipeline stages, headline verified benchmarks.
- `doctor`: host-only preflight reading `/dev/tenstorrent/*` and sysfs `tt_aiclk` without opening any card.
- `build-relion`: clone `3dem/relion` `ver5.0`, apply verified patch stack (`galaxy`, `standard`, `cpu-fixes`), build `relion_refine` and `relion_refine_mpi`. The exact build and run behind the 675.8 s Galaxy Refine3D headline are `perf/rlx/build_relion_galaxy.sh` and `perf/rlx/galaxy_refine3d_empiar10028.sh`.
- `motioncorr`: Blackhole/CPU MotionCor3 patch-based movie alignment and dose weighting.
- `preprocess`: host-CPU `motioncorr`, `ctf` (CTFFIND5/4), and `extract` (`--coords` required) wrappers.
- `denoise`: Topaz-Denoise 2D U-Net (`unet` / `unet-small`) on Blackhole (`ttnn`) or CPU (`torch`).
- `pick`: Topaz ResNet8 (`resnet8_u64` / `resnet8_u32`, `--mode strided|dense`) on Blackhole -> RELION coordinate `.star`.
- `rank`: RELION ClassRanker v1.0 on Blackhole -> `rank_model.star`, `class_averages.star`, `particles.star`.
- `classify2d`, `init-model`, `classify3d`, `refine`: RELION-5 stages via `src/acc/tt` (auto-injects `--cpu` and sets `MAX_MPI_P2P_BLOCK=1073741824`; `classify2d`/`init-model` accept `--vdam`; `refine` accepts `--blush` and enforces `--ranks >= 3` unless `--allow-single-rank`).
- `blush`: standalone Blush 3D U-Net map regularization (`--in-map`/`--out-map` or positional `external_reconstruct.star`) on Blackhole.
- `ctf-refine`: per-particle defocus, beam tilt, higher-order optical aberrations, and anisotropic magnification on Blackhole or CPU -> `particles_ctf_refine.star`.
- `polish`: Bayesian Polishing (`--train` prior optimization and `--polish` trajectory refinement + dose-weighted re-extraction) on Blackhole or CPU -> `shiny.star`, `shiny.mrcs`, `tracks.star`, `bfactors.star`.
- `run`: STAR-native end-to-end pipeline planner and runner with idempotent receipt-based `--resume`.
- `live`: microscope-side streaming pipeline (`start`, `status`, `pause`, `resume`, `export-star`) and local HTTP/SSE QC dashboard.

### 5. Idempotent resumable runs (`run --resume`)

Each executed stage writes `<stage_dir>/.tt_cryo_receipt.json` containing the stage name, SHA-256 input fingerprint, CLI arguments, status, return code, `qc_verdict`, and UTC timestamp.
Re-running with `--resume`:
- Skips completed stages whose receipt is `"ok"`, whose input fingerprint and CLI arguments match, and whose expected output exists.
- Re-runs failed, partial, or input-changed stages cleanly.
- Reports `executed` and `skipped_resumed` stage lists in `--json`.

### 6. Live session HTTP API

When `tt-cryo live start` is running, agents can poll or control it over HTTP:
- `GET /api/qc-verdict`: single machine-readable health/QC verdict (`ok`, `qc_verdict`, `next_actions`, `stats`).
- `GET /api/status`: full session snapshot, throughput, queues, QC distributions, Class2D rounds, hardware lanes.
- `GET /api/movies`: recent movie statuses and per-micrograph QC metrics.
- `GET /api/classes`: latest 2D class averages and ClassRanker scores (pass `?include_images=0` to omit base64 PNG thumbnails).
- `GET /api/events`: Server-Sent Events (SSE) stream of status snapshots.
- `POST /api/control`: `{"action": "pause" | "resume" | "trigger_class2d" | "set_small_particle"}`.
- `POST /api/export-star`: export RELION STAR files (`micrographs_ctf.star`, `particles.star`, `selected_classes.star`).

## Hardware and measurement rules

- **Never open a Tenstorrent card implicitly** during host-only checks. `tt-cryo doctor` reads sysfs only.
- **Record AICLK during timed runs**: Blackhole throughput scales with AICLK. Sample
  `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during the run; below 1200 MHz is a clock-throttling
  artifact, not a valid performance measurement.
- **Parity bar**: final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on the same
  dataset (EMPIAR-10028 band: 3.2266 to 3.2704 A masked, worst FSC shell within 0.02 of GPU seed floor;
  neural stages PCC >= 0.999 vs PyTorch fp32).

## Repository map

- `tt_cryo/ax.py`: unified AX contract (exit codes, JSON envelope, `AXArgumentParser`, `schema` introspection, `evaluate_qc`, `next_actions`).
- `tt_cryo/cli.py`: unified `tt-cryo` CLI.
- `tt_cryo/io/`: pure-Python/NumPy RELION STAR (`star.py`) and MRC2014 (`mrc.py`) helpers.
- `tt_cryo/primitives/`: device management (`device.py`), 2D FFT (`fft2d.py`), kernel cache (`kdir.py`), Apache-2.0 Metalium kernels (`kernels/`).
- `tt_cryo/preprocess/`: MotionCor3 (`motioncorr.py`), CTFFIND (`ctf.py`), and particle extraction (`extract.py`).
- `tt_cryo/pick/`: Topaz (`topaz.py`), Topaz-Denoise (`denoise.py`), and ClassRanker (`class_ranker.py`) on Blackhole.
- `tt_cryo/polish/`: Blackhole-accelerated Bayesian Polishing (`bayesian.py`) and CTF Refinement (`ctf_refine.py`).
- `tt_cryo/refine/`: RELION-5 Tenstorrent E-step engine (`relion.py`, `resident.py`, `device_server.py`, ...) and Blush 3D U-Net (`blush.py`).
- `tt_cryo/pipeline/`: STAR-native end-to-end orchestration and receipt-based resume (`runner.py`).
- `tt_cryo/live/`: microscope-side streaming pipeline and local QC dashboard (`server.py`, `pipeline.py`, `dashboard.py`).
- `tt_relion/`: thin backward-compatibility shim re-exporting from `tt_cryo`.
- `integrations/relion/`: GPL-2.0 RELION 5 (`ver5.0`) patches and C++ bridge (`src_acc_tt/`).
- `skills/tt-cryo/SKILL.md`: installable Agent Skill for driving `tt-cryo`.
- `tests/`: host-side, AX dogfood (`test_agent_experience.py`), and optional device pytest suite (`pytest tests/`).
