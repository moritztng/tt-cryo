# AGENTS.md — Driving `tt-relion` with AI agents

This file is the machine-first reference for AI agents installing, building, running, or testing
`tt-relion`.

## CLI contract

Install in editable mode (`pip install -e .`) to expose `tt-relion`. Every subcommand supports
`--json` for structured output and returns exit code `0` on success, non-zero on error.

```bash
tt-relion info --json
tt-relion doctor --json
tt-relion build-relion --preset galaxy --out ./relion-build --dry-run --json
tt-relion refine --preset galaxy --ranks 9 --threads 288 --pool 12 --dry-run --json -- --i particles.star --o Refine3D/job001/run
```

### Standard workflow

1. **Preflight**: run `tt-relion doctor --json`.
   - `status` is `"ok"`, `"warn"`, or `"error"`.
   - `devices` lists `/dev/tenstorrent/*` entries and live `aiclk_mhz` from sysfs without opening any card.
   - Check `cpu_scaling_driver` (want `amd-pstate-epp` on AMD hosts, not `acpi-cpufreq`).
2. **Build RELION 5**: run `tt-relion build-relion --preset <galaxy|standard|cpu-fixes> --out <dir>`.
   - Always preview with `--dry-run --json` first if unsure about flags or disk paths.
   - `galaxy` applies the full EMPIAR-10028 patch stack; add `--avx512` on AVX-512 hosts.
   - `cpu-fixes` builds RELION 5 with the bit-exact CPU speed patches only (no TT hardware needed).
3. **Run 3D auto-refinement**: run `tt-relion refine --preset <galaxy|workstation|cpu> ... -- <relion args>`.
   - `--cpu` is injected automatically if omitted (required for RELION to enter `src/acc/tt`).
   - `--ranks` must be `>= 3` for gold-standard `--split_random_halves` (1 leader + 2 half-set followers).
   - `MAX_MPI_P2P_BLOCK=1073741824` is set automatically to avoid RELION's 4 GiB MPI truncation bug.

## Hardware & measurement rules

- **Never open a Tenstorrent card implicitly** during host-only checks. `tt-relion doctor` reads
  sysfs only.
- **Record AICLK during timed runs**: Blackhole throughput scales directly with AICLK. Sample
  `/sys/class/tenstorrent/tenstorrent!<idx>/tt_aiclk` during the run; a run below 1200 MHz is a
  clock-throttling artifact, not a valid performance measurement.
- **Parity bar**: final masked/unmasked resolution and map-to-map FSC against RELION CPU/GPU on
  the same dataset (EMPIAR-10028 band: 3.2266-3.2704 Å masked, worst FSC shell within 0.02 of GPU
  seed floor).

## Repository map

- `tt_relion/cli.py`: `tt-relion` CLI (`info`, `doctor`, `build-relion`, `refine`).
- `skills/tt-relion/SKILL.md`: installable Agent Skill for driving `tt-relion`.
- `tt_relion/resident.py`, `tt_relion/relion.py`, `tt_relion/device_server.py`: Tenstorrent E-step backend.
- `tt_relion/fft2d.py`: box-256 bf16 2D FFT on Blackhole.
- `integrations/relion/`: RELION 5 (`ver5.0`) patches and C++ bridge (`src_acc_tt/`).
- `docs/resident-estep.md`, `docs/particle-prep.md`: architecture and accuracy methodology.
- `results/full5/README.md`: full EMPIAR-10028 32-chip Galaxy benchmark record.
- `tests/`: host-side unit tests (`pytest tests/`).
