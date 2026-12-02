---
name: tt-relion
description: Install, verify, build, and run RELION 5 cryo-EM 3D auto-refinement on Tenstorrent Blackhole hardware (or CPU-only with RELION speed patches) using the `tt-relion` CLI. Use when setting up RELION on Tenstorrent, diagnosing host/device readiness, building patched RELION 5, or launching 3D auto-refinement jobs.
---

# tt-relion

Drive RELION 5 cryo-EM 3D auto-refinement on Tenstorrent Blackhole hardware (32-chip Galaxy or 1-4 card workstation) and apply standalone RELION 5 CPU speed patches via the `tt-relion` CLI.

Every `tt-relion` subcommand supports `--json` for machine-readable output and `--dry-run` for safe previewing before touching disk or launching MPI jobs.

## 1. Install and preflight

Install in editable mode if `tt-relion` is not on `PATH`:

```bash
pip install -e .
```

Run preflight checks (reads `/dev/tenstorrent/*` and sysfs `tt_aiclk` without opening any card):

```bash
tt-relion doctor --json
```

Check:
- `status`: `"ok"`, `"warn"`, or `"error"`.
- `devices`: verifies Tenstorrent nodes and live `aiclk_mhz` (timed runs require AICLK >= 1200 MHz).
- `cpu_scaling_driver`: should be `amd-pstate-epp` on AMD hosts (not `acpi-cpufreq`).
- `tools`: confirms `git`, `cmake`, `mpirun`, and `relion_refine_mpi` (pass `--relion-bin PATH` if built outside `PATH`).

## 2. Build patched RELION 5

Preview the exact clone, patch, and CMake commands first:

```bash
tt-relion build-relion --preset galaxy --out ./relion-build --dry-run --json
```

Presets:
- `galaxy`: full EMPIAR-10028 32-chip Blackhole Galaxy stack (add `--avx512` on AVX-512 hosts).
- `standard`: portable 1-4 Blackhole card workstation build.
- `cpu-fixes`: bit-exact RELION 5 CPU speed fixes only (no Tenstorrent hardware required).

Run without `--dry-run` to build `relion_refine_mpi`.

## 3. Run 3D auto-refinement

Preview the `mpirun` command and environment first:

```bash
tt-relion refine \
  --preset galaxy \
  --relion-bin ./relion-build/build/bin/relion_refine_mpi \
  --ranks 9 --threads 288 --pool 12 \
  --dry-run --json \
  -- --i particles.star --ref ref.mrc --o Refine3D/job001/run \
     --auto_refine --split_random_halves --zero_mask --dont_combine_weights_via_disc
```

Guardrails enforced by `tt-relion refine`:
- Injects `--cpu` automatically if omitted (required for RELION to dispatch to `src/acc/tt`).
- Rejects `--ranks < 3` when `--split_random_halves` is present (1 leader + 2 half-set followers).
- Sets `MAX_MPI_P2P_BLOCK=1073741824` to prevent RELION's 4 GiB MPI truncation bug on large boxes.

## 4. Verify results

- **Clock discipline**: sample `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during timed runs; reject measurements below 1200 MHz.
- **Parity**: compare final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on the same dataset (EMPIAR-10028 reference band: 3.2266-3.2704 Å masked).
- **Host tests**: run `pytest tests/` (device tests are skipped unless a chip is explicitly selected).
