---
name: tt-microscopy
description: Install, verify, build, and run zero-NVIDIA cryo-EM workflows on Tenstorrent Blackhole hardware (or CPU-only with RELION speed patches) using the `tt-microscopy` CLI. Use when setting up cryo-EM on Tenstorrent, diagnosing host/device readiness, building patched RELION 5, or launching preprocessing, denoising, picking, 2D/3D classification, ClassRanker, Blush regularization, or 3D auto-refinement jobs.
---

# tt-microscopy

Run zero-NVIDIA single-particle cryo-EM workflows on Tenstorrent Blackhole hardware (32-chip Galaxy or 1 to 4 card QuietBox 2) and apply standalone RELION 5 CPU speed patches through the `tt-microscopy` CLI.

Every `tt-microscopy` subcommand supports `--json` for structured output (including live RELION runs, routing child logs to stderr so stdout stays valid JSON) and `--dry-run` for previewing commands before touching disk or launching jobs.

## 1. Install and preflight

Install in editable mode if `tt-microscopy` is not on `PATH`:

```bash
pip install -e .
```

Run preflight checks (reads `/dev/tenstorrent/*` and sysfs `tt_aiclk` without opening any card):

```bash
tt-microscopy doctor --json
```

Check:
- `status`: `"ok"`, `"warn"`, or `"error"`.
- `devices`: Tenstorrent nodes and live `aiclk_mhz` (timed runs require AICLK >= 1200 MHz).
- `stages_ready`: per-stage readiness map (`preprocess`, `denoise`, `pick`, `rank`, `blush`, `classify2d`, `init_model`, `classify3d`, `refine`, `ttnn_device`).
- `cached_weights`: neural weights already cached locally under `~/.cache/tt-microscopy/weights` (missing weights auto-download with SHA-256 verification; set `TT_MICROSCOPY_CACHE_DIR` or pass `--model-name PATH` on offline hosts).
- `cpu_scaling_driver`: should be `amd-pstate-epp` on AMD hosts (not `acpi-cpufreq`).
- `tools` and `blush_hook`: confirms `git`, `cmake`, `mpirun`, `ctffind`, `relion_refine_mpi`, and `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE`.

## 2. Build patched RELION 5

Preview the clone, patch, and CMake commands first:

```bash
tt-microscopy build-relion --preset standard --out ./relion-build --dry-run --json
```

Presets:
- `galaxy`: full EMPIAR-10028 32-chip Blackhole Galaxy stack (add `--avx512` on AVX-512 hosts).
- `standard`: portable 1 to 4 Blackhole card workstation build.
- `cpu-fixes`: bit-exact RELION 5 CPU speed fixes only (no Tenstorrent hardware required).

## 3. Run cryo-EM stages

Preview any stage with `--dry-run --json` before execution:

```bash
# Preprocessing (host CPU)
tt-microscopy preprocess --stage motioncorr --i movies.star --o MotionCorr/job001 --dry-run --json
tt-microscopy preprocess --stage ctf --i MotionCorr/job001/corrected_micrographs.star --o CtfFind/job002 --dry-run --json

# Denoise, pick, and rank 2D classes (Blackhole ttnn)
tt-microscopy denoise --micrographs CtfFind/job002/micrographs_ctf.star --out Denoise/job003 --chip 0 --json
tt-microscopy pick --micrographs Denoise/job003 --out Pick/job004 --model resnet8_u64 --mode strided --chip 0 --json
tt-microscopy rank --optimiser Class2D/job006 --out Select/job007 --min-score 0.5 --chip 0 --json

# Classification, ab-initio model, and 3D refinement (Blackhole src/acc/tt)
tt-microscopy classify2d --preset workstation --vdam --threads 16 --dry-run --json -- --i Extract/job005/particles.star --o Class2D/job006/run --K 50
tt-microscopy init-model --preset workstation --vdam --threads 16 --dry-run --json -- --i Select/job007/particles.star --o InitialModel/job008/run --denovo_3dref
tt-microscopy classify3d --preset workstation --threads 16 --dry-run --json -- --i Select/job007/particles.star --ref initial.mrc --o Class3D/job009/run --K 3
tt-microscopy refine --preset galaxy --ranks 9 --threads 288 --pool 12 --blush --dry-run --json -- --i particles.star --ref ref.mrc --o Refine3D/job010/run --auto_refine --split_random_halves

# Standalone Blush 3D U-Net map regularization (Blackhole ttnn)
tt-microscopy blush --in-map half1_unfil.mrc --out-map half1_blush.mrc --chip 0 --strides 32 --json

# End-to-end STAR-native pipeline
tt-microscopy run --i movies.star --o pipeline_out --preset workstation --blush --resume --dry-run --json
```

Guardrails enforced by `tt-microscopy`:
- Injects `--cpu` automatically on RELION stages so `relion_refine` enters `src/acc/tt`.
- Rejects `--ranks < 3` on `refine` unless `--allow-single-rank` is passed.
- Sets `MAX_MPI_P2P_BLOCK=1073741824` to avoid RELION's 4 GiB MPI truncation bug on large boxes.

## 4. Verify results

- **Clock discipline**: sample `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during timed runs; reject measurements below 1200 MHz.
- **Parity**: compare final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on the same dataset; neural stages (`pick`, `denoise`, `rank`, `blush`) target PCC >= 0.999 vs PyTorch fp32.
- **Host tests**: run `pytest tests/` (device tests are skipped unless explicitly enabled).
