---
name: tt-cryo
description: Install, discover, verify, build, and run commercial-safe cryo-EM workflows on Tenstorrent hardware (or CPU-only with RELION speed patches) using the `tt-cryo` CLI. Use when setting up cryo-EM on Tenstorrent, inspecting CLI schema, diagnosing host/device readiness, building patched RELION 5, streaming live microscope data, or launching MotionCor3, denoising, picking, 2D/3D classification, ClassRanker, Blush regularization, 3D auto-refinement, CTF refinement, or Bayesian polishing jobs.
---

# tt-cryo

Run end-to-end single-particle cryo-EM workflows on Tenstorrent hardware (such as a 32-chip Blackhole Galaxy or 1 to 4 card QuietBox 2) and apply standalone RELION 5 CPU speed patches through the `tt-cryo` CLI.

Every `tt-cryo` subcommand supports `--json` for a uniform structured envelope (`ok`, `schema_version`, `command`, `subcommand`, `exit_code`, `data`, `qc_verdict`, `next_actions`, `warnings`, `error`, `remediation`), and every command that writes or runs something supports `--dry-run` for previewing commands before touching disk or launching jobs. Even argument validation failures, uncaught exceptions, and Blackhole UMD/tt-metal C++ logs are isolated so stdout always stays valid JSON when `--json` is passed.

## 1. Discover schema and exit codes

Inspect all commands, options, types, defaults, choices, and STAR/MRC I/O contracts in one call:

```bash
tt-cryo schema --json
tt-cryo schema pick --json
tt-cryo --help-json
```

Deterministic exit codes:
- `0`: success
- `2`: usage, argument, preset, or input validation error
- `3`: preflight failure or missing dependency/binary
- `4`: hardware, Tenstorrent device, or AICLK throttling fault
- `5`: QC or parity gate failed
- `6`: runtime or stage execution error

## 2. Install and preflight

Install in editable mode if `tt-cryo` is not on `PATH`:

```bash
pip install -e .
```

Run preflight checks (reads `/dev/tenstorrent/*` and sysfs `tt_aiclk` without opening any card):

```bash
tt-cryo doctor --json
```

Check:
- `ok` and `qc_verdict.status`: `"pass"`, `"warn"`, or `"fail"`.
- `next_actions`: copy-pasteable commands to resolve missing binaries or proceed to the next step.
- `devices`: Tenstorrent nodes and live `aiclk_mhz` (timed runs require AICLK >= 1200 MHz).
- `stages_ready`: per-stage readiness map (`preprocess`, `denoise`, `pick`, `rank`, `blush`, `classify2d`, `init_model`, `classify3d`, `refine`, `ttnn_device`).
- `cached_weights`: neural weights cached under `~/.cache/tt-cryo/weights` (missing weights auto-download with SHA-256 verification; on offline hosts, set `TT_CRYO_CACHE_DIR` to a directory holding the weights; `tt-cryo blush` also takes `--model-name PATH`).
- `cpu_scaling_driver`: should be `amd-pstate-epp` on AMD hosts (not `acpi-cpufreq`).

## 3. Build patched RELION 5

Preview the clone, patch, and CMake commands first:

```bash
tt-cryo build-relion --preset standard --out ./relion-build --dry-run --json
```

Presets:
- `galaxy`: 32-chip Blackhole Galaxy stack (add `--avx512` on AVX-512 hosts). The exact build and run behind the 675.8 s EMPIAR-10028 headline are `perf/rlx/build_relion_galaxy.sh` and `perf/rlx/galaxy_refine3d_empiar10028.sh` (see `integrations/relion/README.md`).
- `standard`: portable 1 to 4 Blackhole card workstation build.
- `cpu-fixes`: bit-exact RELION 5 CPU speed fixes only (no Tenstorrent hardware required).

## 4. Run cryo-EM stages

Preview any stage with `--dry-run --json` before execution and follow `next_actions` in the JSON output:

```bash
# Motion correction (Blackhole MotionCor3 or host-CPU RELION) and CTF estimation
tt-cryo motioncorr --i movies.star --o MotionCorr/job001 --backend blackhole --chip 0 --dry-run --json
tt-cryo preprocess --stage ctf --i MotionCorr/job001/corrected_micrographs.star --o CtfFind/job002 --dry-run --json

# Denoise, pick, and rank 2D classes (Blackhole ttnn)
tt-cryo denoise --micrographs CtfFind/job002/micrographs_ctf.star --out Denoise/job003 --chip 0 --json
tt-cryo pick --micrographs Denoise/job003 --out Pick/job004 --model resnet8_u64 --mode strided --chip 0 --json
tt-cryo rank --optimiser Class2D/job006 --out Select/job007 --min-score 0.5 --chip 0 --json

# Classification, ab-initio model, and 3D refinement (Blackhole src/acc/tt)
tt-cryo classify2d --preset workstation --vdam --threads 16 --dry-run --json -- --i Extract/job005/particles.star --o Class2D/job006/run --K 50
tt-cryo init-model --preset workstation --vdam --threads 16 --dry-run --json -- --i Select/job007/particles.star --o InitialModel/job008/run --denovo_3dref
tt-cryo classify3d --preset workstation --threads 16 --dry-run --json -- --i Select/job007/particles.star --ref initial.mrc --o Class3D/job009/run --K 3
tt-cryo refine --preset galaxy --ranks 9 --threads 288 --pool 12 --blush --dry-run --json -- --i particles.star --ref ref.mrc --o Refine3D/job010/run --auto_refine --split_random_halves

# Standalone Blush 3D U-Net map regularization (Blackhole ttnn)
tt-cryo blush --in-map half1_unfil.mrc --out-map half1_blush.mrc --chip 0 --strides 32 --json

# CTF Refinement and Bayesian Polishing (Blackhole ttnn or --backend cpu)
tt-cryo ctf-refine --i Refine3D/job010/run_data.star --half1 half1.mrc --half2 half2.mrc --o CtfRefine/job011 --fit-defocus --fit-beamtilt --fit-aberrations --fit-aniso-mag --chip 0 --dry-run --json
tt-cryo polish --i Refine3D/job010/run_data.star --movies-dir Movies/ --half1 half1.mrc --half2 half2.mrc --o Polish/job012 --polish --chip 0 --dry-run --json

# End-to-end STAR-native pipeline with idempotent receipt-based resume
tt-cryo run --i movies.star --o pipeline_out --preset workstation --blush --resume --dry-run --json

# Microscope-side live streaming pipeline and QC dashboard
tt-cryo live start --watch ./movies --out ./live_out --devices 0,1,2,3 --dry-run --json
tt-cryo live status --url http://127.0.0.1:8765 --json
tt-cryo live export-star --url http://127.0.0.1:8765 --json
```

Guardrails enforced by `tt-cryo`:
- Injects `--cpu` automatically on RELION stages so `relion_refine` enters `src/acc/tt`.
- Rejects `--ranks < 3` on `refine` unless `--allow-single-rank` is passed.
- Sets `MAX_MPI_P2P_BLOCK=1073741824` to avoid RELION's 4 GiB MPI truncation bug on large boxes.
- Writes `<stage_dir>/.tt_cryo_receipt.json` per stage in `run` so `--resume` skips valid completed stages (`skipped_resumed`), re-runs failed/partial or input-changed stages (`executed`), and never skips broken outputs.

## 5. Monitor live sessions and verify results

- **Live QC endpoint**: poll `GET http://<host>:<port>/api/qc-verdict` for a single machine-readable `qc_verdict` and `next_actions` while `tt-cryo live` is running.
- **Clock discipline**: sample `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during timed runs; reject measurements below 1200 MHz.
- **Parity**: compare final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on the same dataset; neural stages (`pick`, `denoise`, `rank`, `blush`) target PCC >= 0.999 vs PyTorch fp32.
- **Host tests**: run `pytest tests/` (device tests are skipped unless explicitly enabled).
