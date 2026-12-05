# Bayesian Polishing and CTF Refinement on Blackhole

`tt-microscopy polish` and `tt-microscopy ctf-refine` accelerate the final two refinement stages of a single-particle cryo-EM pipeline on Tenstorrent Blackhole. Both commands read and write standard RELION-5 STAR and MRC files and integrate directly into `tt-microscopy run`.

## Quick Usage

### Bayesian Polishing

Optimize the spatial-temporal motion prior (`s_vel`, `s_div`, `s_acc`) on a particle subset:

```bash
tt-microscopy polish \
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
tt-microscopy polish \
  --i Refine3D/job001/run_data.star \
  --movies-dir Movies/ \
  --half1 Refine3D/job001/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job001/run_half2_class001_unfil.mrc \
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
tt-microscopy ctf-refine \
  --i Refine3D/job001/run_data.star \
  --half1 Refine3D/job001/run_half1_class001_unfil.mrc \
  --half2 Refine3D/job001/run_half2_class001_unfil.mrc \
  --mask MaskCreate/job002/mask.mrc \
  --o CtfRefine/job004 \
  --fit-defocus --fit-beamtilt --fit-aberrations --fit-aniso-mag \
  --chip 0 --json
```

Outputs `particles_ctf_refine.star` with updated `_rlnDefocusU`, `_rlnDefocusV`, `_rlnBeamTiltX`, `_rlnBeamTiltY`, `_rlnOddZernike`, `_rlnEvenZernike`, and `_rlnMagMatrix00..11`.

### End-to-End Pipeline

Both `ctf-refine` and `polish` are registered stages in `tt-microscopy run`:

```bash
tt-microscopy run --i movies.star --o run01 --stages refine,ctf-refine,polish --chip 0 --dry-run
```

Use `--backend cpu` on either command to run the float64 NumPy/SciPy reference implementation on host CPU.

## Accuracy Parity (Blackhole vs Float64 Reference)

Measured on `tt-quietbox2` (Blackhole chip 2, active `AICLK 1350 MHz`, full JSON in `results/polish_ctf_qb2.json`):

| Stage | Workload | Metric | Measured | Gate |
|---|---|---|---:|---:|
| Bayesian Polishing | Box 128, 30 frames | Shift RMS vs fp64 | 0.00044 px | < 0.05 px |
| Bayesian Polishing | Box 256, 30 frames | Shift RMS vs fp64 | 0.00078 px | < 0.05 px |
| Bayesian Polishing | Box 360, 30 frames | Shift RMS vs fp64 | 0.00034 px | < 0.05 px |
| Bayesian Polishing | Box 128/256/360 | Trajectory error vs ground truth | 0.017-0.021 px | < 0.15 px |
| Bayesian Polishing | Box 128/256/360 | Polished stack PCC vs fp64 | 1.000000 | >= 0.999 |
| CTF Refinement | Box 256 | Defocus RMS vs fp64 | 0.00067 A | < 5.0 A |
| CTF Refinement | Box 256 | Beam tilt error | 0.00020 mrad | < 0.01 mrad |
| CTF Refinement | Box 256 | Odd / Even Zernike rel error | 0.0002% / 0.011% | < 1.0% |
| CTF Refinement | Box 256 | Anisotropic mag max error | 0.00003% | < 0.05% |

All parity runs produced 0 NaNs.

## Throughput Benchmarks (Blackhole vs 16-Core Host CPU)

Measured on `tt-quietbox2` (single Blackhole chip at `AICLK 1350 MHz`, min sampled `>= 1337 MHz`, vs 16-core host CPU):

| Workload | 1x Blackhole | 16-Core CPU | 1-Chip Speedup | 100k Particles (1x BH / 4x QB2 / 32x Galaxy) |
|---|---:|---:|---:|---:|
| Polish box 128, 40 frames (256 ptcl, 10,240 frames) | 7.71 s (1,328 fr/s) | 11.77 s (870 fr/s) | 1.53x (3.66x xcorr) | 50.2 / 12.6 / 1.6 min |
| Polish box 256, 40 frames (128 ptcl, 5,120 frames) | 8.59 s (596 fr/s) | 18.67 s (274 fr/s) | 2.17x (4.69x xcorr) | 111.9 / 28.0 / 3.5 min |
| CTF Refine box 256, defocus only (1,024 ptcl) | 3.42 s (299.8 ptcl/s) | 5.87 s (174.4 ptcl/s) | 1.72x | 5.6 / 1.4 / 0.2 min |
| CTF Refine box 256, all 4 modes (1,024 ptcl) | 5.22 s (196.3 ptcl/s) | 10.16 s (100.8 ptcl/s) | 1.95x | 8.5 / 2.1 / 0.3 min |

For reference, on CB1-Gi (EMPIAR-10288, ~100k particles), upstream CPU-only RELION 5 takes 237.9 min for polishing (298.5 min including training) and 43.0 min for two rounds of CTF refinement on a 48-vCPU node.
