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
4. (not graded yet) The second follower of a half makes the transform, and no rank waits at the top of an iteration:
   the others set up while the first follower writes the last iteration's files.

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
256, 4.5 GB at the final 360. Projected over the full job's sizes this is 30-40 s of the 245 s between E-steps. A job
with the lever and the iteration clock on is the measurement; this file gets its number when it has run.
