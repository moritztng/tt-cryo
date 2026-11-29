# Direct form: image pages made on the chip (wk/rlx-global2)

K=4 RELION arms continued from the full job's it003 state (every 8th particle, 13,156), 8 Blackhole chips,
3 ranks on 16 cores, 2026-11-29. Chip-ms per particle = E-step span x 8 / particles. AICLK min 1331-1343 MHz
with 0 samples under 1200 during every arm (h04_0b: one empty sysfs read counted as 0), load1 11-42.

| arm | tree | image pages | it004 | it005 | fine pass it004 | of it: host | page build / upload |
|---|---|---|---|---|---|---|---|
| g04_0, g04_0b | d34e5717 | host | 13.60, 13.68 | 11.15, 11.18 | 7.49, 7.50 | 2.22, 2.21 | 1.31, 1.31 |
| h04_0, h04_0b | 34d78bcc | host | 14.20, 13.71 | 11.08, 11.14 | 7.64, 7.54 | 2.32, 2.23 | 1.32, 1.30 |
| i04_0 | 727dd07a | host | 14.01 | 10.92 | 7.46 | 2.24 | 1.29 |
| g04_1, g04_1b | d34e5717 | chip, shape per program | 14.42, 12.78 | 11.51, 9.86 | 7.92, 6.43 | 0.13, 0.12 | 3.88, 2.42 |
| h04_1 | 34d78bcc | chip, one shape | 13.80 | 11.58 | 6.43 | 0.12 | 2.44 |
| i04_1 | 727dd07a | chip, one shape, permuted once per batch | 11.95 | 9.65 | 5.66 | 0.32 | 1.47 |

Every chip-pages arm against the host-pages arm of its tree at it004: 0 of 13,156 rows differ in Rot, Tilt, Psi,
OriginX, OriginY and the significant-sample count; half maps 1 - corr <= 7.8e-13 (host arm against host arm:
2e-14 to 1e-13). Float64 replay gate of the it004 fine calls on one chip, each tree: 160 of 160 same best
orientation, 160 of 160 same significant set, largest error 1.06e-3 (host pages 9.4e-4) on scores near 9,000.

Files: `wg2a.status` (replay gates), `wg2c.status` / `wg2d.status` / `wg2e.status` (arms g, h, i),
`pages_time_*.txt` (`perf/rlx/global/pages_time.py`: wall of one page build by ttnn call; the chip idled at
800 MHz in that probe, so its chip-side figure is an upper reading).

## 32 chips, it004 of the full job (105,247 particles, 8 ranks x K=4, --j 288)

Run by the full-job row in its 32-chip window, 2026-11-29 14:20Z-14:26Z, merged tree `6538b397`.
Chip-ms per particle = E-step span x 32 / particles.

| arm | image pages | span s | total | busy | idle | fine host | fine page build / upload | AICLK min | load1 median |
|---|---|---|---|---|---|---|---|---|---|
| a04_288c (tree 49aec0e2) | host | 68.7 | 20.92 | 14.23 | 6.69 | | | 1343 | 128 |
| a04_s0 (`TT_RELION_CHIP_SHIFT=0`) | host | 69.8 | 21.24 | 14.23 | 7.01 | | | 1331 | 74 |
| a04_s1 | chip | 47.1 | 14.34 | 9.21 | 5.13 | 0.39 | 1.56 | 1343 | 47 |

0 AICLK samples under 1200 MHz in any arm. The two arms did not run at the same host load; the base read
20.5 to 21.2 over load1 51 to 128 in four arms, so load does not explain the difference. One pair, not an ABBA.

a04_s1 against a04_s0 at it004, all 105,247 rows: 0 differ in Rot, Tilt, Psi. 4 particles moved their best
translation by one 1.34 A step, 2 changed the significant-sample count by 1. The old tree against a04_s0: 0 pose
rows. Neither arm matches the full job's own it004 row for row: an arm continues from the it003 files, and a
continued RELION run draws another sampling perturbation than the job did, so every angle differs. Arms are
graded against each other.

Where a04_s1's idle 5.13 sits (`perf/rlx/global/idle.py`): first tenth of the span 0.92, the middle 2.30, the
last two tenths 1.91.

## Equal jobs per follower (relion5-pool-even), 8 chips

5 ranks x K=2 on chips 16-23, one binary, `TT_RELION_POOL_EVEN=0` against the default, order on / off / off / on.

| arm | pool-even | it004 | it004 idle | it005 | it005 idle |
|---|---|---|---|---|---|
| p04_1, p04_1b | on | 10.18, 10.19 | 1.40, 1.40 | 7.72, 7.64 | 0.90, 0.80 |
| p04_0, p04_0b | off | 13.55, 11.24 | 2.34, 2.44 | 8.83, 8.84 | 1.96, 2.00 |

p04_0 had one slow batch (2.2 s) and a slower fine pass; p04_0b is the cleaner base. Busy is level (8.78-8.80,
6.82-6.88), the gain is idle. AICLK min 1343 MHz, 0 samples under 1200, load1 19-45. Every arm against p04_0 at
it004: 0 of 13,156 rows differ in any pose column, Pmax or log-likelihood; half maps 1 - corr <= 2.6e-12.

## Equal jobs on 32 chips: no win, and why

Same pair at it004 on 32 chips (8 followers x K=4, --j 288, full-job row's window, 2026-11-29 16:33Z-16:36Z).

| arm | jobs | span s | total | busy | idle | AICLK min | load1 median |
|---|---|---|---|---|---|---|---|
| a04_p0 (`TT_RELION_POOL_EVEN=0`) | RELION's | 45.4 | 13.83 | 9.22 | 4.61 | 1343 | 16 |
| a04_p1 | equal | 48.6 | 14.81 | 9.19 | 5.63 | 1343 | 54 |

0 AICLK samples under 1200 MHz. a04_p0 was the first arm after the chip reset on a quiet host. Busy is level;
idle is worse with equal jobs. p0 against p1, 105,247 rows: 0 differ in Rot, Tilt, Psi, OriginX; one particle
moved one 1.34 A step in OriginY.

Followers take jobs first come. With 16 equal jobs per half set the four followers of a half took 5 / 3 / 5 / 3
and 4 / 4 / 3 / 5, and five of eight ranks ended 7 to 14 s before the span did (`perf/rlx/global/rankgaps.py`).
Per rank, in chip-ms per particle: time after the last batch 1.5 with RELION's jobs and 2.5 with equal jobs, the
24 job boundaries 1.2 (1.2 to 1.7 s each where a rank's four chips wait), time before the first batch 0.7 to 1.1.
With two followers per half set (the 8-chip arms above) equal jobs cannot split 3 / 1, which is why they won there.

The patch now shrinks the last jobs instead: a job is at most what is left of the half set divided by its
followers, never under one particle per thread. Arms pending.

## One fine program for up to three translation groups (`TT_RELION_PAGE_GROUPS`, default 3)

The fine pass scores each particle on 16 translations per program and projected the reference once per program. One
program now projects an orientation once and scores up to three groups of 16 translations against it. Off / on in
ABBA order at it004 of the job (every 8th particle), 6 chips as 3 ranks x K=3 on 16 cores, 2026-11-29 21:35Z-21:39Z.

| arm | groups | it004 | it005 | fine proj it004 | load1 |
|---|---|---|---|---|---|
| n04_g3 | 3 | 8.05 | 8.68 | 1.79 | 12.7 |
| n04_g1 | 1 | 10.87 | 8.54 | 3.78 | 19.1 |
| n04_g1b | 1 | 10.21 | 8.13 | | 15.2 |
| n04_g3b | 3 | 8.20 | 6.96 | | 12.6 |

Chip-ms per particle, busy + idle. n04_g3 built the three-group program for it005's pixel set on its first use
(6 batches over 1 s); n04_g3b is the warm reading. AICLK min 1343 MHz, 0 samples under 1200 in all four. Against
n04_g1 at it004, both three-group arms: 0 of 13,156 rows differ in any pose column, Pmax, log-likelihood or
significant samples; half maps 1 - corr <= 2.5e-12. The float64 replay of the job's it004 fine calls reads the same
with the lever as without (160 / 160 argmin, 160 / 160 sets, err 1.06e-3).

On 32 chips at it004 (four arms in a row, 22:08Z-22:13Z, 9 ranks, K=4, --j 288, chip-ms per particle of span):

| arm | groups | total | busy | idle | span s | load1 median |
|---|---|---|---|---|---|---|
| q04_g1 | 1 | 14.11 | 9.24 | 4.87 | 46.3 | 17 |
| q04_g3 | 3 | 13.24 | 7.19 | 6.05 | 43.5 | 21 |
| q04_g3b | 3 | 12.34 | 7.24 | 5.11 | 40.5 | 32 |
| q04_g1b | 1 | 15.25 | 9.50 | 5.75 | 50.0 | 58 |

Mean 14.68 -> 12.79. The fine projection falls from 3.86 to 1.89 as on 6 chips; a third of that returns as idle,
because the chips now wait longer for the ranks. AICLK min 1343 MHz, 0 samples under 1200 in all four. Against
q04_g1, of 105,247 rows: q04_g3 0 in Rot, Tilt, Psi and both origins; q04_g3b 0 in Rot, Tilt, Psi, 1 OriginY row
(one 1.34 A step); q04_g1b (the same setting again) 0 pose rows, 4 Pmax rows.

At it014 (22:13Z-22:19Z, same layout): one group 34.20 (25.52 busy + 8.67 idle, span 112.7 s), three groups 28.55 and
29.28 (22.4-22.7 busy, 93.9 and 96.2 s). AICLK min 1331-1343 MHz, 0 samples under 1200, load1 median 28-44. Both
three-group arms against the one-group arm: 0 of 105,247 rows in Rot, Tilt, Psi and both origins. One off arm, so
this is off / on / on. The coarse product is 13.1 of what is left at it014.

Files: `wg2g.status`, `proj_time_groups.txt`.

`probe6_coarse_subphase.txt`: the coarse product at a late-global shape, split by sub-phase on one chip
(22 batches, AICLK min 1337 inside the calls): 58 % is the image-side product, 22 % the norm-side product.

Files: `a04_32chip.status`, `a04_pool_32chip.status`, `wg2p.status`.

## Idle chips: shrinking last jobs and guest chips, 6 chips

Both levers leave the batches and kernels alone and only change which chip is fed when. 7 ranks x K=1 on six chips,
--j 80 --pool 6 (jobs of 480 particles, about fourteen a half set), it004 and it005 continued from the job's it003
state, off / on in ABBA order. Chip-ms per particle of E-step span, busy + idle:

| lever | arm | it004 | it005 | load1 |
|---|---|---|---|---|
| shrinking last jobs (relion5-pool-even) | on q04_1 | 8.03 = 6.76 + 1.27 | 6.46 | 45-57 |
| | off q04_0 | 8.83 = 6.79 + 2.04 | 6.97 | 54-57 |
| | off q04_0b | 12.52 = 9.47 + 3.05 | 8.40 | 99-127, not a reading |
| | on q04_1b | 7.78 = 6.71 + 1.07 | 6.92 | 88-98 |
| guest chips (TT_RELION_GUEST=1) | on u04_1 | 7.99 = 6.81 + 1.18 | 6.45 | 30-36 |
| | off u04_0 | 8.54 = 6.75 + 1.79 | 6.99 | 36-69 |
| | off u04_0b | 8.39 = 6.75 + 1.63 | 6.88 | 53-69 |
| | on u04_1b | 7.91 = 6.75 + 1.17 | 6.54 | 47-49 |

Busy is level, idle falls 0.5-0.8 with either. q04_0b ran with another job on all cores (cores 0.98 busy), so the
shrinking-jobs reading is two on arms against one off arm. Guest batches were 123 and 132 of ~2,400 an arm. AICLK min
1343 MHz, 0 samples under 1200 in all eight. Every arm against the first off arm of its set: 0 of 13,156 rows differ
in Rot, Tilt, Psi, both origins, Pmax, log-likelihood and significant samples; half maps 1 - corr <= 2.7e-12.
The two levers aim at the same idle (a rank that ends early), so they are not expected to add up; the pair together
has its own arms.

Files: `wg2q.status`, `wg2u.status`.

## Product K for a one-chunk pixel set: float64 gate

`TT_RELION_K_PACK` (default 1) builds the coarse product's K from the tiles a pixel set of at most 1,024 pixels
fills, 576 instead of 2,048 columns at 285 pixels. Replay of two records of the job's it004 on one chip, packed and
unpacked: every output array is equal between the two (argmin, minimum, significant counts, offsets, indices and
values). Against float64 both read the same: coarse 16 / 16 and 8 / 8 argmin and sets, fine 15 / 16 and 8 / 8 argmin.
The one fine miss is in both legs and in a record made of particles whose two best translations tie within the
kernel's fp32 error. AICLK 1350 MHz inside the calls.

Files: `wg2k.status`, `wg2a_kpack.status`.

## it018 shape on 6 chips

`wg2s.status`: two arms of one tree from the job's it017 state, 3 ranks x K=3. it018 reads 7.60 chip-ms per particle,
4.12 busy + 3.48 idle (the first arm 8.90, it builds the programs), AICLK min 1343 MHz. A rank spends 6.1 cpu-ms per
particle and its 160 threads are inside the two weight-pass calls for 0.25 s (coarse) and 0.19 s (fine) per particle
while a batch takes 26 and 53-71 ms: the chips are idle with every thread waiting in the bridge.
