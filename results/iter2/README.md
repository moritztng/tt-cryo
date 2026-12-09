# Host seconds between E-steps, second pass (relion5-peer-memory)

3D auto-refine, one class, split halves, 9 MPI ranks (leader + 4 followers per half), all on one host.
Build with `PEER_MEMORY=1` (`perf/rlx/build_relion.sh`). `TT_RELION_PEER_MEMORY=0` at run time takes RELION's code,
`TT_RELION_PEER_CHECK=1` has every follower make the reference transform itself and report whether it received the same bits.

## What changes

1. Combine. RELION packs the weighted-sum volumes on every follower, MPI_Allreduces them per half and unpacks them on
   every follower. Only the first follower of a half reads the sum (FSC, reconstruction). With the lever it adds the other
   followers' volumes to its own straight from their memory (process_vm_readv); the small sums still go through MPI.
   The sum order is fixed: own, then the other followers by rank.
2. Reference transform. The followers of a half all transform the same reference before the E-step. One of them does it,
   the others read the result from its memory at the same time.
3. Last iteration. Rank 1 adds rank 2's volumes the same way instead of a 4.5 GB broadcast to all followers.
4. Setup during the write. The second follower of a half makes the transform, and no rank waits at the top of an
   iteration: the others set up while the first follower writes the last iteration's files.
5. One heap trim. RELION calls malloc_trim on every follower after every setup. With the lever only the first one of a
   run happens; `TT_RELION_TRIM=1` gives RELION's behaviour. No arithmetic changes, the followers keep more memory.

Used only with one class and one body; otherwise, or where the kernel refuses the read, the MPI path runs.

## Gate for 1-3 (chain6_status.txt)

Twins are one binary, lever off / on, both continued from the same state: it026 + it027 from the full job's it025 on
every 8th particle (13,156), 8 Blackhole chips at the job's rank layout (9 ranks x --j 288). AICLK min 1343 MHz during the
arms, none under 1200; load1 74-133 (shared box).

| pair | Rot / Tilt / Psi / origin rows changed | half maps, relative L2 |
|---|---|---|
| off vs on, it026 | 0 | 1.9e-7 |
| off vs on, it027 | 0 | 5.8e-7 / 6.5e-7 |
| on vs on + check, it027 (rerun noise) | 0 | 5.8e-7 / 6.1e-7 |
| off vs on, final iteration | 1 of 13,156 (Rot 0.18, Tilt 0.15 deg) | 2.6e-5, 1 - corr 3.3e-10 |

The check mode reported the same transform bits on every follower: 18 of 18. CPU twins at it001: 0 rows, maps 2.5e-8
(RELION against itself: 1.9e-8).

## Seconds (same arms, loaded box, one pair each)

| phase | off | on |
|---|---|---|
| combine, it026 / it027 | 3.8 / 1.2 | 0.4 / 0.1 |
| combine, final iteration | 10.7 | 0.8 |
| setup (leader), it026 / it027 | 2.0 / 2.5 | 1.7 / 2.7 |

The volumes are sized by the current image size, so the combine gain grows through the job: 1.6 GB per rank at size
256, 4.5 GB at the final 360.

## The full job with 1-3

105,247 particles, 32 Blackhole chips, 28 iterations, quiet host, AICLK min 1337 MHz (results/full3, full10, 2,175 s).
Seconds with no chip busy, by `perf/rlx/iter/gaps.py`:

| job | tail | write | setup | final iteration | sum |
|---|---|---|---|---|---|
| full6, before the reference pruning | | | | | 300 |
| full7, pruned reference, no peer memory | 116.5 | 15.8 | 111.5 | not read | 244 + final |
| full9, with 1-3, loaded host | 99.3 | 16.6 | 101.3 | 22.8 + 15.9 | 256 |
| full10, with 1-3 | 82.7 | 14.7 | 86.0 | 14.4 + 13.4 | 211 |

The combine takes 3.9 s over the whole job. What is left in it002-it027 of full10 (`perf/rlx/iter2/intervals.py`):
leader setup 38.7 s, of which 20.8 s is the heap trim after every follower has its reference; M-step 42.2; the followers'
close-out after their last job 20.1; write 13.9.

## Gate for 4 and 5

Same arms as above (it026 + it027, 13,156 particles, chips 16-23, 9 ranks x --j 288). AICLK min 1325 MHz, none under
1200; load1 37-111.

| pair | Rot / Tilt / Psi / origin rows changed | half maps, relative L2 |
|---|---|---|
| RELION's code vs 1-5, it026 / it027 | 0 / 0 | not kept |
| 1-3 vs 1-5, it026 / it027 | 0 / 0 | not kept |
| trim every iteration vs once, it026 / it027 | 0 / 0 | not kept (chain13 repeats the pair) |
| 1-5 vs 1-5, it027 (rerun noise) | 0 | 5.3e-7 |
| CPU twins it001, RELION's code vs 1-4 | 0 | 2.1e-8 |
| CPU twins it001, trim every iteration vs once | 0 | 1.9e-8 |

Check mode with 4: the same transform bits on every follower, 12 of 12.

Leader setup at it027 / it028 in these arms (loaded box, one arm each, not interleaved): RELION's code 3.6 / 2.6 s,
with 1-3 3.4 / 2.5, with 4 added 2.0 / 1.8, with 5 added 1.2-1.6 / 0.8-1.0. Peak resident memory of the nine ranks:
82 GB trimming every iteration, 87-99 GB trimming once. The job with 4 and 5 has not run yet.

## full12 and gate for levers 6 + 8 (chain18)

full12 (28 iterations, 2,006 s PASS, AICLK min 1337 MHz, `TT_RELION_TRIM=1`) measured **202.5 s** with no chip busy
(`gaps.py`: tail 98.2, write 20.4, setup 48.0, final setup 22.2, final tail 13.7; `intervals.py` it002-it027: setup 23.9,
trim 20.7, close 21.8, M 43.6, write 19.2).

Levers 6 (follower close-out volume sum on big-array threads) and 8 (MlDataBundle reference copy and
`AccBackprojector::initMdl` zeroFill on big-array threads) were graded together in `chain18` (`relion-yi`, chips 16-23,
9 ranks x --j 288, 13,156 particles, AICLK min 1343 MHz, 0 samples under 1200):

| pair | Rot / Tilt / Psi / origin rows changed | half maps, relative L2 |
|---|---|---|
| CPU it001 (`m0` vs `q1`) | 0 (0 in all 8 columns) | 1.95e-8 (rerun noise 1.9e-8) |
| chips it026 (`n0` vs `n1`) | 0 (0 in all 8 columns) | 2.02e-7, 1 - corr 0 |
| chips it027 (`n0` vs `n1`) | 0 | 5.67e-7 / 6.45e-7, 1 - corr <= 1e-13 |
| final (`f2` vs `e1`) | 1 of 13,156 (Rot 0.41, Tilt 0.19, Psi 0.47 deg) | 2.76e-5 / 2.68e-5, 1 - corr <= 3.8e-10 (matches on-on `f1-f1b`) |

Final iteration (`f2` -> `e1`): `x_bundle` 1.3 -> 0.8 s, `x_close` 0.9 -> 0.3 s, `setup_before` 9.4 -> 7.5 s, host-only
it028 29.0 -> 23.3 s.

## Gate for levers 4b + 9 (chain19)

Lever 4b trims the heap on iteration 1 and before the final iteration only (skipping `malloc_trim(0)` on it002-it027,
preserving final-iteration memory headroom; `TT_RELION_TRIM=1` restores stock). Lever 9 parallelises the remaining
serial 3D loops in M-step reconstruction and `solventFlatten` on `bigArrayThreads()` with deterministic `k`-order
reductions (`windowFourierTransform`, 3D `MultidimArray::window`, `coreArrayByArray`/`Scalar`, `softMaskOutsideMap`
background mean, `solventFlatten` mask build, `BackProjector::updateSSNRarrays`).

Graded in `chain19` (`relion-yj`, chips 16-23, 9 ranks x --j 288, 13,156 particles, AICLK min 1343 MHz, 0 samples
under 1200, 0 fallback, load1 18.7-58.0):

| pair | Rot / Tilt / Psi / origin rows changed | half maps, relative L2 |
|---|---|---|
| CPU it001 (`q1` vs `r0`) | 0 (0 in all 8 columns) | - |
| chips it026 (`n1` vs `r1`, `r1` vs `r2`) | 0 / 0 (0 in all 8 columns) | 1.98e-7, 1 - corr <= 1.9e-12 |
| chips it027 (`n1` vs `r1`, `r1` vs `r2`) | 0 / 0 (0 in Rot/Tilt/Psi/Origin/LogLik/Sig) | 5.72e-7 / 6.22e-7, 1 - corr <= 2.0e-13 |
| final (`e1` vs `e2`) | 1 of 13,156 (Rot 0.41, Tilt 0.19, Psi 0.47 deg) | 2.65e-5 / 2.66e-5, 1 - corr <= 3.6e-10 (matches on-on `f1-f1b`) |

Timing:
- Lever 9 (`n1` -> `r1` at it026 / it027): `max` 3.1 -> 1.7 s and 2.4 -> 1.2 s (0.50x), `RcS17_WindowReal` 1.10 -> 0.58 s
  and 1.21 -> 0.68 s, `solv` 0.4 -> 0.2 s, `tail` 5.9 -> 3.1 s and 3.7 -> 1.8 s. Final (`e1` -> `e2`): `max` 8.4 -> 6.8 s.
- Lever 4b (`r2` `TRIM=1` -> `r1` iter1+final): `x_setup` slowest follower 0.8 -> 0.1 s (it027) and 1.1 -> 0.1 s (it028),
  `setup_before` 2.3 -> 1.6 s (it027), identical peak rank RSS (81 GB).

Projected full-job no-chip wall from `full12` (202.5 s measured with levers 1-3, `TRIM=1`):
202.5 - 11 (levers 6+8) - 20.7 (lever 4b, exact `full12` it002-it027 trim sum) - 24 (lever 9, `M` 50.2 s and `solv` 7.1 s
at measured ratios) = **147 s** (target <= 170 s).


