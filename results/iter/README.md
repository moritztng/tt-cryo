# Host time between iterations and the first iteration

Job: the full refinement on 32 chips, 9 ranks x 288 threads. Tools: `perf/rlx/iter/gaps.py RUN_DIR` (wall with no chip
request, from the job's own log and file times) and `perf/rlx/iter/phases.py RUN_DIR` (per-rank phases, needs
`TT_RELION_ITER_CLOCK=1`).

## First iteration (cross-correlation, CPU)

| build | start to it001 files | poses against the earlier job |
|---|---|---|
| job series | 235.7 s | |
| + `relion5-cc-coarse.patch` + `relion5-cc-ref.patch` | 54.9 s | 0 of 105,247 rows differ in 8 columns |
| + `relion5-ref-pruned.patch` | 52.3 s | 0 of 105,247 rows differ in 8 columns |

Half maps of it001 against the earlier job: relative L2 6.7e-8. The third job ran with the first two patches and read 52.6 s.

## Between iterations

Wall with no chip request, it002 to the end: 310 s in the second job (28 iterations), 300 s in the third (27 iterations),
10.7 s per iteration in both: 4.7 to 6.6 s before the first chip request, 3 to 5 s after the last, 0.6 s of files.

`relion5-ref-pruned.patch` computes only the kept coefficients of the reference transform before each E-step. Arms on 8
chips at the job's rank layout, continued from it025, steady iteration it027:

| arm | particles | reference transform | setup phase | host-only per iteration |
|---|---|---|---|---|
| g1 | every 8th | stock | 3.3 s | 8.0 s |
| g2 | every 8th | pruned | 1.2 s | 5.8 s |
| g3 | every 2nd | pruned | 1.7 s | 7.6 s |
| g4 | all | pruned | 2.1 s | 9.6 s |

g2 against g1: 0 of 13,156 rows differ in Rot, Tilt, Psi, OriginX, OriginY and NrOfSignificantSamples at it026 and it027;
half maps relative L2 2.3e-7 and 5.9e-7. AICLK sampled during the arms: no sample under 1200 MHz, minimum 1318 (g1),
1325 (g2, g3), 1350 (g4).

By `gaps.py`, g4's it027 has 3.8 s before the first chip request against 6.0 to 6.6 s in the third job's late iterations,
and the same 5.2 s after the last. Taking 2.1 s out of each of the third job's 26 setups projects 245 s per job. That
is a projection from the 8-chip arms, not a 32-chip measurement.

What is left in a steady iteration at full size (g4, it027): the two reconstructing ranks write model and half map while
the rest wait 0.7 s, expectation setup 2.1 s, first chip request 1.1 s, combine of the weighted sums 2.1 s, FSC 0.4 s,
reconstruction 1.9 s, writes 1.0 s. The combine is one `MPI_Allreduce` per half over packed sums.
