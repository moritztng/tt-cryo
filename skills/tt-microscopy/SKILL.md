---
name: tt-microscopy
description: Install, verify, build, and run zero-NVIDIA cryo-EM workflows on Tenstorrent Blackhole hardware (or CPU-only with RELION speed patches) using the `tt-microscopy` CLI. Use when setting up cryo-EM on Tenstorrent, diagnosing host/device readiness, building patched RELION 5, or launching preprocessing, classification, picking, Blush, or 3D auto-refinement jobs.
---

# tt-microscopy

Run zero-NVIDIA single-particle cryo-EM workflows on Tenstorrent Blackhole hardware (32-chip Galaxy or 1-4 card workstation) and apply standalone RELION 5 CPU speed patches through the `tt-microscopy` CLI.

Every `tt-microscopy` subcommand supports `--json` for structured output and `--dry-run` for previewing commands before touching disk or launching jobs.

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
- `cpu_scaling_driver`: should be `amd-pstate-epp` on AMD hosts (not `acpi-cpufreq`).
- `tools`: confirms `git`, `cmake`, `mpirun`, `ctffind`, and `relion_refine_mpi`.

## 2. Build patched RELION 5

Preview the clone, patch, and CMake commands first:

```bash
tt-microscopy build-relion --preset galaxy --out ./relion-build --dry-run --json
```

Presets:
- `galaxy`: full EMPIAR-10028 32-chip Blackhole Galaxy stack (add `--avx512` on AVX-512 hosts).
- `standard`: portable 1-4 Blackhole card workstation build.
- `cpu-fixes`: bit-exact RELION 5 CPU speed fixes only (no Tenstorrent hardware required).

## 3. Run cryo-EM stages

Preview any stage with `--dry-run --json` before execution:

```bash
tt-microscopy preprocess --stage motioncorr --i movies.star --o MotionCorr/job001 --dry-run --json
tt-microscopy refine \
  --preset galaxy \
  --relion-bin ./relion-build/build/bin/relion_refine_mpi \
  --ranks 9 --threads 288 --pool 12 \
  --dry-run --json \
  -- --i particles.star --ref ref.mrc --o Refine3D/job001/run \
     --auto_refine --split_random_halves --zero_mask --dont_combine_weights_via_disc
tt-microscopy run --i movies.star --o pipeline_out --dry-run --json
```

Guardrails enforced by `tt-microscopy refine`:
- Injects `--cpu` automatically if omitted (required for RELION to dispatch to `src/acc/tt`).
- Rejects `--ranks < 3` when running gold-standard 3D auto-refine unless `--allow-single-rank` is passed.
- Sets `MAX_MPI_P2P_BLOCK=1073741824` to avoid RELION's 4 GiB MPI truncation bug on large boxes.

## 4. Verify results

- **Clock discipline**: sample `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during timed runs; reject measurements below 1200 MHz.
- **Parity**: compare final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on the same dataset (EMPIAR-10028 band: 3.2266-3.2704 A masked).
- **Host tests**: run `pytest tests/` (device tests are skipped unless `--chip N` is passed).
