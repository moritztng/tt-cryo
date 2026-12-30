# Bayesian Polishing and CTF Refinement on Tenstorrent

`tt-cryo polish` and `tt-cryo ctf-refine` accelerate the final two refinement stages of a single-particle cryo-EM pipeline on Tenstorrent hardware. Both commands read and write standard RELION-5 STAR and MRC files and integrate directly into `tt-cryo run`.

## Quick Usage

### Bayesian Polishing

Optimize the spatial-temporal motion prior (`s_vel`, `s_div`, `s_acc`) on a particle subset:

```bash
tt-cryo polish \
  --i Refine3D/job001/run_data.star \
  --movies-dir Movies/ \
  --half1 Refine3D/job001/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job001/run_half2_class001_unfil.mrc \
  --mask MaskCreate/job002/mask.mrc \
  --o Polish/train \
  --train --min-particles 1000 --chip 0 --json
```

Run full per-particle trajectory refinement and dose-weighted re-extraction:

```bash
tt-cryo polish \
  --i Refine3D/job001/run_data.star \
  --movies-dir Movies/ \
  --half1 Refine3D/job001/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job001/run_half2_class001_unfil.mrc \
  --params-file Polish/train/opt_params_all_groups.txt \
  --o Polish/job003 \
  --polish --chip 0 --json
```

Outputs written to `--o`:
- `shiny.star`: RELION-5 particles and optics STAR pointing to the polished stack.
- `shiny.mrcs`: dose-weighted, motion-corrected particle stack.
- `tracks.star`: per-particle, per-frame refined trajectories in pixels.
- `bfactors.star`: per-frame B-factor and dose curve summary.

### CTF Refinement

Refine per-particle defocus, higher-order optical aberrations (beam tilt, trefoil, 4th-order spherical/tetrafoil), and anisotropic magnification:

```bash
tt-cryo ctf-refine \
  --i Refine3D/job001/run_data.star \
  --half1 Refine3D/job001/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job001/run_half2_class001_unfil.mrc \
  --mask MaskCreate/job002/mask.mrc \
  --o CtfRefine/job004 \
  --fit-defocus --fit-beamtilt --fit-aberrations --fit-aniso-mag \
  --chip 0 --json
```

Outputs `particles_ctf_refine.star` with updated `_rlnDefocusU`, `_rlnDefocusV`, `_rlnBeamTiltX`, `_rlnBeamTiltY`, `_rlnOddZernike`, `_rlnEvenZernike`, and `_rlnMagMatrix00..11`.

### Inputs and limits

- Run from the RELION project directory, or keep the inputs inside it: paths in a STAR file are project-relative.
- At low signal per frame the velocity prior shrinks tracks toward no motion, so train `s_vel` rather than relying on the default. The values are specific to TT-Cryo, whose data term is normalised differently from RELION's: do not reuse parameters trained in RELION.
- `polish` reads each particle's frames from the MRC stack named in `_rlnMicrographName` (or a file of that name in `--movies-dir`). It does not read a motion-corrected micrograph STAR, TIFF or EER.
- Per-particle defocus is tested against RELION's Euler, CTF and origin conventions. Beam tilt, Zernike and anisotropic magnification are written in RELION's units, signs and matrix order, checked against its source but not yet by running a RELION job on the output: compare them before relying on them. Only the fitted terms are written.

### End-to-End Pipeline

Both `ctf-refine` and `polish` are registered stages in `tt-cryo run`:

```bash
tt-cryo run --i movies.star --o run01 --stages refine,ctf-refine,polish \
  --ref init.mrc --particle-diameter 200 --movies-dir Movies/ --chip 0 --dry-run
```

Use `--backend cpu` on either command to run the float64 NumPy/SciPy reference implementation on host CPU.

## Accuracy Parity (Blackhole vs Float64 Reference)

Measured on QuietBox 2 (single Blackhole chip, active `AICLK 1350 MHz`, full JSON in `results/polish_ctf_qb2.json`):

| Stage | Workload | Metric | Measured | Gate |
|---|---|---|---:|---:|
| Bayesian Polishing | Box 128, 30 frames | Shift RMS vs fp64 | 0.00037 px | < 0.05 px |
| Bayesian Polishing | Box 256, 30 frames | Shift RMS vs fp64 | 0.00035 px | < 0.05 px |
| Bayesian Polishing | Box 360, 30 frames | Shift RMS vs fp64 | 0.00030 px | < 0.05 px |
| Bayesian Polishing | Box 128/256/360 | Trajectory error vs ground truth | 0.064-0.123 px | < 0.15 px |
| Bayesian Polishing | Box 128/256/360 | Polished stack PCC vs fp64 | 0.999999-1.000000 | >= 0.999 |
| CTF Refinement | Box 256 | Defocus RMS vs fp64 | 0.0150 A | < 5.0 A |
| CTF Refinement | Box 256 | Beam tilt error | 0.000002 mrad | < 0.01 mrad |
| CTF Refinement | Box 256 | Odd / Even Zernike rel error | 0.0002% / 0.0107% | < 1.0% |
| CTF Refinement | Box 256 | Anisotropic mag max error | 0.000005% | < 0.05% |

All parity runs produced 0 NaNs.

## Throughput Benchmarks (Blackhole vs 16-Core Host CPU)

Measured on QuietBox 2 (single Blackhole chip at `AICLK 1350 MHz`, min sampled `>= 1312 MHz`, vs 16-core host CPU):

| Workload | 1x Blackhole | 16-Core CPU | 1-Chip Speedup | 100k Particles, projected from the 1-chip rate (1x Blackhole / 4x QuietBox 2 / 32x Galaxy) |
|---|---:|---:|---:|---:|
| Polish box 128, 40 frames (256 ptcl, 10,240 frames) | **0.35 s** (28,854 fr/s) | 11.77 s (870 fr/s) | **33.17x** | 2.3 / 0.6 / 0.07 min |
| Polish box 256, 40 frames (128 ptcl, 5,120 frames) | **0.37 s** (13,729 fr/s) | 18.67 s (274 fr/s) | **50.05x** | 4.9 / 1.2 / 0.15 min |
| CTF Refine box 256, defocus only (1,024 ptcl) | **0.26 s** (3,933 ptcl/s) | 5.87 s (174 ptcl/s) | **22.55x** | 0.4 / 0.1 / 0.01 min |
| CTF Refine box 256, all 4 modes (1,024 ptcl) | **0.38 s** (2,704 ptcl/s) | 10.16 s (101 ptcl/s) | **26.82x** | 0.6 / 0.15 / 0.02 min |

