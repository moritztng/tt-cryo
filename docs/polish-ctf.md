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

Outputs `particles_ctf_refine.star` with updated `_rlnDefocusU`, `_rlnDefocusV`, `_rlnBeamTiltX`, `_rlnBeamTiltY`, `_rlnOddZernike`, `_rlnEvenZernike`, and `_rlnMagMat00..11`.

### Inputs and limits

- Run from the RELION project directory, or keep the inputs inside it: paths in a STAR file are project-relative.
- At low signal per frame the velocity prior shrinks tracks toward no motion, so train `s_vel` rather than relying on the default. The values are specific to TT-Cryo, whose data term is normalised differently from RELION's: do not reuse parameters trained in RELION.
- `polish` reads each particle's frames from the MRC stack named in `_rlnMicrographName` (or a file of that name in `--movies-dir`). It does not read a motion-corrected micrograph STAR, TIFF or EER.
- Per-particle defocus is tested against RELION's Euler, CTF and origin conventions. Beam tilt, Zernike terms and the magnification matrix were checked against stock RELION's forward model on synthetic noise-free particles (box 128, 1 A/px, CPU backend). With the fitted tilt and Zernike terms, RELION predicts the data to 0.13% or better. Only the fitted terms are written.
- Magnification is a linear fit, so run it more than once, feeding each output back in. An injected `[[1.010, 0.004], [0.002, 0.992]]` came out as `[[1.0078, 0.0029], [0.0016, 0.9948]]` after one run and `[[1.0115, 0.0040], [0.0021, 0.9933]]` after three.
- If the data has real magnification anisotropy that the input STAR does not describe (no `rlnMagMat`), the beam tilt and aberration fits can have several solutions, and the CPU and device backends may pick different ones. Fit magnification first, then run the tilt and aberration fits on that output.

### End-to-End Pipeline

Both `ctf-refine` and `polish` are registered stages in `tt-cryo run`:

```bash
tt-cryo run --i movies.star --o run01 --stages refine,ctf-refine,polish \
  --ref init.mrc --particle-diameter 200 --movies-dir Movies/ --chip 0 --dry-run
```

Use `--backend cpu` on either command to run the float64 NumPy/SciPy reference implementation on host CPU.

## Accuracy Parity (Blackhole vs Float64 Reference)

Measured on QuietBox 2 (single Blackhole chip, active `AICLK 1350 MHz`, full JSON in `results/polish_ctf_parity_qb2.json`; the noisy-data rows come from `tests/test_polish_ctf.py`):

| Stage | Workload | Metric | Measured | Gate |
|---|---|---|---:|---:|
| Bayesian Polishing | Box 128, 30 frames | Shift RMS vs fp64 | 0.00037 px | < 0.05 px |
| Bayesian Polishing | Box 256, 30 frames | Shift RMS vs fp64 | 0.00035 px | < 0.05 px |
| Bayesian Polishing | Box 360, 30 frames | Shift RMS vs fp64 | 0.00030 px | < 0.05 px |
| Bayesian Polishing | Box 128/256/360 | Trajectory error vs the synthetic truth | 0.064-0.123 px | < 0.15 px |
| Bayesian Polishing | Box 128/256/360 | Polished stack PCC vs fp64 | 0.999999-1.000000 | >= 0.999 |
| CTF Refinement | Box 256 | Defocus RMS vs fp64 | 0.0108 A | < 5.0 A |
| CTF Refinement | Box 256 | Beam tilt error | 0.000002 mrad | < 0.01 mrad |
| CTF Refinement | Box 256 | Odd / Even Zernike rel error | 0.0002% / 0.0074% | < 1.0% |
| CTF Refinement | Box 256 | Anisotropic mag max error | 0.000006% | < 0.05% |
| CTF Refinement | Box 256, noise 20x stronger | Beam tilt error | 0.000003 mrad | < 0.01 mrad |
| CTF Refinement | Box 256, noise 20x stronger | Odd / Even Zernike rel error | 0.0003% / 0.0053% | < 1.0% |
| CTF Refinement | Box 256, noise 20x stronger | Anisotropic mag max error | 0.000012% | < 0.05% |

All parity runs produced 0 NaNs.

## Speed

No speed comparison is published for these two stages. The figures quoted up to v0.2.3 were measured on code with the wrong RELION conventions and have been removed.
