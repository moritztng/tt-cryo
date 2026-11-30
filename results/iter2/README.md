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
