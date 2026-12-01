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

## Product K for a one-chunk pixel set

`TT_RELION_K_PACK` (default 1) builds the coarse product's K from the tiles a pixel set of at most 1,024 pixels
fills, 576 instead of 2,048 columns at 285 pixels. Replay of two records of the job's it004 on one chip, packed and
unpacked: every output array is equal between the two (argmin, minimum, significant counts, offsets, indices and
values). Against float64 both read the same: coarse 16 / 16 and 8 / 8 argmin and sets, fine 15 / 16 and 8 / 8 argmin.
The one fine miss is in both legs and in a record made of particles whose two best translations tie within the
kernel's fp32 error. AICLK 1350 MHz inside the calls.

Through RELION on 8 chips, 3 ranks x K=4, one tree, 2026-11-30 00:24Z-01:31Z. Chip-ms per particle, busy + idle:

| state | arm | iteration | next iteration | coarse product | load1 |
|---|---|---|---|---|---|
| it014 (36,864 orientations, 285 px) | packed k13_k1 | 18.60 = 15.46 + 3.15 | 20.87 | 6.74 | 59 |
| | unpacked k13_k0 | 27.99 = 23.95 + 4.04 | 18.32 | 13.70 | 41 |
| | unpacked k13_k0b | 25.37 = 21.94 + 3.44 | 18.09 | 13.17 | 52 |
| | packed k13_k1b | 18.21 = 15.06 + 3.15 | 18.19 | 6.55 | 27 |
| it004 (4,608 orientations, 285 px) | packed k03_k1 | 10.51 = 6.37 + 4.14 | 8.32 | 1.41 | 26 |
| | unpacked k03_k0b | 10.75 = 7.08 + 3.67 | 9.11 | 1.96 | 65 |
| | packed k03_k1b | 10.20 = 5.98 + 4.22 | 8.90 | 1.02 | 38 |

At it014 the iteration falls 26.7 -> 18.4 (x0.69) and the product halves. The iteration after it014 runs 1,021
pixels, where K is unchanged, and reads level. At it004 busy falls 0.7-1.1 and 0.5 of it comes back as idle: at that
shape the chips already wait for the ranks (see the full-job reading below). The first unpacked it004 arm was cut by a
window after 5,946 particles (10.38) and is not in the table. AICLK min 1337-1343 MHz, 0 samples under 1200 in all
seven. Packed against unpacked: 0 of 13,156 rows in Rot, Tilt, Psi and both origins at it014 and it004; Pmax differs
on 4 rows (1.1e-4) at it014 and on 0-1 rows (5e-6) at it004, as two unpacked arms do (5 rows, 1.8e-4).

Files: `wg2k.status`, `wg2a_kpack.status`, `wg2k14.status`, `wg2kb.status`.

## Candidate readback sized from the recent peak: no gain, removed

Reading back a candidate block of 256 or 1,024 entries a core instead of 4,096 (`e665eba0`, reverted) read level in
ABBA on the same 8 chips: it014 25.60 / 24.47 sized against 25.99 / 25.30, coarse read 2.39 / 2.11 against 2.26 /
2.21; it004 11.73 / 15.37 against 11.41 / 10.54. 0 pose rows either way. Files: `wg2r14.status`, `wg2r.status`.

## Page groups inside a full job: the chips got faster, the iterations did not

The fourth full job ran with page groups on (it stopped on host memory in its final iteration, so it has no wall).
Per E-step on 32 chips against the job before it (`full6.split`, `full7.split`), chip-ms per particle:

| iterations | before: busy + idle | with page groups: busy + idle | E-step span s |
|---|---|---|---|
| it004 | 9.33 + 4.11 | 7.49 + 5.92 | 44.1 -> 44.0 |
| it005-it013 | 8.0-10.2 + 3.7-4.9 | 7.0-8.7 + 5.6-6.3 | 39-50 -> 42-49 |
| it014 | 25.76 + 9.44 | 22.73 + 5.18 | 115.8 -> 91.9 |
| it015-it017 | 18.3-20.4 + 2.5-2.6 | 18.9-20.0 + 2.9-3.4 | 69-75 -> 73-75 |

The lever is active in the job: fine projection 3.89 -> 1.94 at it004 and busy falls 1.1-1.8 in every iteration up
to it013. All of it returns as idle. In those iterations the chips' busy share is 0.49-0.67 in every tenth of the
span, not only at the end, so the span is set by how fast the ranks hand particles out, and a faster kernel does not
shorten it. The one-iteration arms read 14.68 -> 12.79 because their off arms ran at 14.11 and 15.25 where the job
itself ran 13.44 at the same setting; the on arms (13.24, 12.34) are what the job then showed (13.41). At it014,
where the chips are the bound (busy share 0.81), the gain holds in the job.

## The job with the hand-out in the bridge, packed K and one page build a program

The fifth full job (`full9.split`) carried the three levers read since. It ran beside another group's 8-rank CPU
solver, load1 63-134 through these iterations, so its wall is a loaded reading. Per E-step on 32 chips, chip-ms per
particle, against the third job (`full6.split`, load1 37-118):

| iterations | third job: busy + idle | this job: busy + idle | E-step span s |
|---|---|---|---|
| it004 | 9.33 + 4.11 | 8.18 + 3.41 | 44.1 -> 38.0 |
| it005-it013 | 8.0-10.2 + 3.7-4.9 | 7.8-10.2 + 2.9-3.3 | 39-50 -> 36-43 |
| it014 | 25.76 + 9.44 | 18.57 + 6.42 | 115.8 -> 82.3 |
| it015-it017 | 18.3-20.4 + 2.5-2.6 | 20.8-22.4 + 2.8-3.4 | 69-75 -> 79-83 |
| it018 | 6.30 + 7.77 | 9.87 + 4.04 | 46.2 -> 45.7 |

AICLK min 1337 MHz inside the it004 and it014 spans and 1343 at it018, no sample under 1200 (`aiclk_estep.py`).
The job passed the map gate (FSC against the seed runs to the reported 3.24 A).

At it004 the idle that is left is whole ranks waiting: 24 job boundaries of 0.4-2.5 s where a rank's four chips
all stand (171 chip-s, 1.63 chip-ms a particle) and ranks that finish up to 6.3 s before the span ends (138 chip-s,
1.31). Together 3.0 of the 3.41. The boundaries are RELION reading the next job's images in one thread
(`relion5-read-threads.patch` moves that read into the particle threads). Busy at it004 is fine projection 2.10,
page build 1.75, candidate readback 1.36, coarse product 1.06, server host 1.05.

`wg2rt.status` is the first 8-chip ABBA of the read patch at it004. The four arms ran at load1 67-264 beside other
jobs, so the spans do not rank the settings. Whole-rank boundary gaps: 2 with RELION's read, 0 with the patch.
0 of 13,156 rows differ in any column between all four arms.

### Image reads by the particle threads, on 32 chips

rlx-full3's window, 30 Nov 07:51-08:00 UTC, 9 ranks x K=4, 288 threads a rank, one binary (the job's patch series
with `relion5-pool-even` and `relion5-read-threads`), `TT_RELION_READ_THREADS=0` against unset, order off, on, on,
off after a warm-up (raw lines in results/full3/r_status.txt). Whole-rank idle is from `rankgaps.py <log> 4 0.3 1`:
chip-seconds in which all four chips of a rank stand, before its first batch (head), between two of its batches for
over 0.3 s (gaps, count in brackets) and after its last (tail).

| arm | read | E-step span s | chip-ms/p | busy | idle | head | gaps | tail | AICLK min MHz | load1 median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r04_0 | RELION's | 33.4 | 10.18 | 6.68 | 3.50 | 113 | 147 (26) | 57 | 1337 | 156 |
| r04_1 | threads | 30.4 | 9.28 | 7.28 | 2.00 | 99 | 0 | 54 | 1337 | 207 |
| r04_1b | threads | 30.3 | 9.24 | 7.20 | 2.05 | 100 | 0 | 56 | 1337 | 227 |
| r04_0b | RELION's | 31.5 | 9.61 | 6.65 | 2.96 | 87 | 141 (26) | 36 | 1337 | 126 |
| r18_0 | RELION's | 36.5 | 11.11 | 6.20 | 4.91 | 108 | 155 (32) | 45 | 1343 | 252 |
| r18_1 | threads | 34.0 | 10.36 | 6.87 | 3.49 | 78 | 4 (3) | 8 | 1343 | 165 |
| r18_1b | threads | 35.1 | 10.68 | 6.75 | 3.93 | 117 | 15 (10) | 21 | 1343 | 274 |
| r18_0b | RELION's | 36.6 | 11.15 | 6.09 | 5.06 | 128 | 193 (35) | 11 | 1343 | 251 |

No AICLK sample under 1200 MHz in any arm. Every on arm gives all 105,247 particles the same orientation as the
off arm before it (rlx-full3's comparison). The boundary gaps go: 141-147 chip-s at it004 and 155-193 at it018
become 0-15. A third of that returns as busy time (6.7 -> 7.2 at it004), because the reads now run on the host's
cores beside the device servers; the span falls 0.94x at it004 and 0.95x at it018. load1 here is mostly RELION's
own 2,592 threads.

All eight arms hand out shrinking last jobs (`relion5-pool-even`). Against the page-build arms an hour earlier,
which used RELION's jobs, the tail is 36-57 chip-s at it004 where it was 155-176. That is two windows, not a pair.

The head (87-128 chip-s, about 1 chip-ms a particle) belongs to a one-iteration arm: the ranks open their chips one
after another before the first E-step. Inside a job it is 6-7 chip-s. Without it the it004 arms read about 8.3.

## it018 shape on 6 chips

`wg2s.status`: two arms of one tree from the job's it017 state, 3 ranks x K=3. it018 reads 7.60 chip-ms per particle,
4.12 busy + 3.48 idle (the first arm 8.90, it builds the programs), AICLK min 1343 MHz. A rank spends 6.1 cpu-ms per
particle and its 160 threads are inside the two weight-pass calls for 0.25 s (coarse) and 0.19 s (fine) per particle
while a batch takes 26 and 53-71 ms: the chips are idle with every thread waiting in the bridge.

## it004 on 8 chips: where the chips idle, and the batch wait

`wg2j.status`: one tree, 3 ranks x K=4 on chips 16-23, 2026-11-30 02:36Z to 03:07Z. Chip-ms per particle at it004,
busy + idle. AICLK min 1337-1343 MHz, no sample under 1200, in every arm.

| arm | threads a rank | batch wait ms | chip-ms/p | busy | idle | particles a batch | load1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| j03_k4 | 160 | 20 | 12.04 | 6.60 | 5.44 | 23 | 52 |
| j03_j288 | 288 | 20 | 10.37 | 6.41 | 3.96 | 23 | 90 |
| j03_w5 | 160 | 5 | 17.33 | 8.61 | 8.72 | 13.5 | 76 |
| j03_j288w5 | 288 | 5 | 20.66 | 9.39 | 11.27 | 18 | 82 |

A shorter batch wait makes smaller batches and more of them, and both busy and idle rise: it stays at 20 ms. The
batch lines in the file split the idle by cause. At 288 threads a rank the largest part is a chip that is reserved
while its batch is stacked and written (61-65 ms a batch for 9.6 ms of CPU): the thread doing it waits to run again
behind the rank's other threads. `TT_RELION_NATIVE=1` moves the hand-out out of the interpreter for that reason.

## The hand-out in the bridge (`TT_RELION_NATIVE=1`), it004 on 8 chips

`wg2n.status`: four arms in the order Python, native, native, Python, 3 ranks x K=4 on chips 16-23, 288 threads a
rank, from the job's it003 state. Chip-ms per particle is the E-step span x 8 chips / 13,156 particles.

| arm | hand-out | E-step s | chip-ms/p | busy | idle | particles a batch | AICLK min MHz | cores busy | load1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n03_p | Python | 29.4 | 17.86 | 8.34 | 9.51 | 21.1 | 1337 | 0.69 | 91 |
| n03_n | bridge | 14.2 | 8.65 | 6.98 | 1.67 | 24.7 | 1343 | 0.64 | 82 |
| n03_nb | bridge | 13.5 | 8.21 | 7.07 | 1.15 | 24.6 | 1337 | 0.64 | 87 |
| n03_pb | Python | 42.1 | 25.60 | 11.08 | 14.53 | 19.5 | 1337 | 0.88 | 90 |

No AICLK sample under 1200 MHz in any arm. Other jobs loaded the host more in this window than in the one above,
where the same Python setting (j03_j288) read 10.37: the Python hand-out slows with host load and the two bridge arms
between the Python ones did not. Against the best Python arm the gain is 10.37 to 8.2-8.7, and the chips' idle share
falls from 0.38 to 0.14-0.19.

The three later arms give every one of the 13,156 particles the same row as n03_p in orientation, origin, Pmax,
log-likelihood and significant-sample count, and the half maps agree to 1-corr <= 2.7e-12. The batches, the chip
rule and the kernels are the same; only the threads that cut and stack the batches changed.

The same four arms from the job's it017 state (it018, 13,156 particles in two half sets):

| arm | hand-out | E-step s | chip-ms/p | chip busy share | AICLK min MHz | cores busy | load1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n17_p | Python | 47.0 | 28.55 | 0.30 | 1343 | 0.90 | 123 |
| n17_n | bridge | 23.8 | 14.4 | 0.87 / 0.78 | 1343 | 0.93 | 97 |
| n17_nb | bridge | 22.2 | 13.5 | 0.89 / 0.84 | 1343 | 0.92 | 85 |
| n17_pb | Python | 38.1 | 23.19 | 0.32 | 1343 | 0.62 | 106 |

Against n17_p no arm moves a particle's orientation or origin. Pmax differs on 173 and 161 rows with the bridge
hand-out (at most 5.4e-4) and on 227 rows between the two Python arms (4.9e-4), so that is what two runs of one
setting differ by here. With the chips full the host is the next bound at this shape: card time per particle is
11.9-12.7 ms busy against 7.5-8.5, most of the rise in the server's host work and the image page build.

## One page build per fine program (8 chips, it004)

`wg2w.status`: the direct form builds a program's translated image pages in one tensor instead of one per group of 16
translations (`TT_RELION_PAGE_WIDE`, default 1; 0 gives the per-group build). Four arms in the order off, on, on, off,
bridge hand-out on in all four, 3 ranks x K=4 on chips 16-23, 288 threads a rank, cores 48-63, 30 Nov 03:36-03:42 UTC.

| arm | page build | E-step s | chip-ms/p | busy | idle | page build chip-ms/p | AICLK min MHz | cores busy | load1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w03_0 | per group | 23.1 | 14.06 | 11.86 | 2.20 | 2.89 | 1343 | 0.68 | 92 |
| w03_1 | one | 20.3 | 12.33 | 10.54 | 1.79 | 2.49 | 1337 | 0.62 | 108 |
| w03_1b | one | 20.8 | 12.65 | 10.53 | 2.12 | 2.37 | 1343 | 0.62 | 103 |
| w03_0b | per group | 24.0 | 14.56 | 11.38 | 3.18 | 3.18 | 1337 | 0.61 | 98 |

No AICLK sample under 1200 MHz in any arm. The host was loaded by other jobs in this window (load1 92-108 on 64
cores): the same per-group setting read 8.2-8.7 half an hour earlier (n03_n, n03_nb above) at load1 82-87, with the
candidate readback at 0.95 chip-ms a particle against 1.7-1.9 here. So the table ranks the two settings inside one
window and is not a reading of the level. Iteration 5 in the same arms: page build 1.91 / 1.99 with one build against
2.69 / 3.55.

All three later arms give every one of the 13,156 particles the same orientation, origin and significant-sample
count as w03_0; Pmax and log-likelihood differ on one row of w03_0b (5e-6), none with one build. Half maps agree to
1-corr <= 2.6e-12. The float64 replay of the recorded fine calls passes the same for both settings: 160 of 160 best
translations and significant sets, error 1.059e-3.

### The same pair on 32 chips

rlx-full3's window, 30 Nov 06:05-06:13 UTC, 9 ranks x K=4, 288 threads a rank, bridge hand-out on, iteration 4, six
arms in the order off, on, off, on, on, off (results/full3 has the raw status).

| arm | page build | E-step span s | chip-ms/p | busy | idle | page build chip-ms/p | AICLK min MHz | load1 median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p04_w0 | per group | 45.9 | 13.99 | 8.67 | 5.32 | 2.38 | 1337 | 66 |
| p04_w1 | one | 42.8 | 13.03 | 7.99 | 5.05 | 1.78 | 1337 | 109 |
| p04_0 | per group | 45.2 | 13.77 | 8.62 | 5.15 | 2.35 | 1337 | 106 |
| p04_1 | one | 42.7 | 13.00 | 8.07 | 4.93 | 1.79 | 1337 | 103 |
| p04_1b | one | 42.6 | 12.98 | | | | 1337 | 104 |
| p04_0b | per group | 44.9 | 13.69 | | | | 1337 | 118 |

Mean 13.82 per group, 13.00 with one build. No AICLK sample under 1200 MHz (p04_0b has one empty sysfs read). The
last two arms have no busy / idle split: the split tool of that tree stopped on a log line two ranks wrote into each
other. Against p04_w0 every arm gives all 105,247 particles the same orientation and origin; Pmax differs on 1-2
rows (at most 5.9e-5) with either setting. About 28 of the host's 64 cores were taken by another campaign's host
jobs through the whole window, so the level is a loaded one.

## The same tree on a quiet host

`full10.split` is the sixth full job: the fifth job's tree again, alone on the host (2,175 s against 2,711 s).
Chip-ms per particle per E-step on 32 chips:

| iterations | busy + idle | E-step span s | load1 median |
|---|---|---|---|
| it004 | 6.66 + 2.84 = 9.50 | 31.2 | 71 |
| it005-it013 | 6.4-6.9 + 2.4-2.9 | 29.8-31.2 | 59-96 |
| it014 | 15.58 + 5.78 = 21.36 | 70.2 | 56 |
| it015-it017 | 18.2-18.6 + 2.5-2.7 | 68.2-69.9 | 35-43 |
| it018 | 6.84 + 3.69 = 10.53 | 34.6 | 112 |
| it019-it023 | 9.7-19.7 + 2.4-2.7 | 40.5-73.6 | 70-126 |

AICLK min 1343 MHz inside the it004 and it018 spans and 1337 at it014, no sample under 1200. it015-it017 read the
third job's level again (69-75 s), so the fifth job's 79-83 s there was the loaded host.

At it004 the 2.84 idle is 23 job boundaries where a rank's four chips all stand (128 chip-s, 1.22 chip-ms a
particle) and ranks that end before the span does (140 chip-s, 1.33). This job has neither the read patch nor the
shrinking last jobs; the one-iteration arms with both read 0 chip-s of boundaries and 36-57 of tail. Busy 6.66:
fine projection 1.99, page build 1.45, candidate readback 0.98, coarse product 0.97, server host 0.78.
At it014 the tail is 369 chip-s of the 5.78 idle (3.5), and the coarse pass is product 6.52 + candidate readback 2.60.

## Image reads by the particle threads, in a full job

`full11.split` is the seventh full job (rlx-full3's tree a00196b2, 2,134 s): the sixth job plus the image reads
moved into the particle threads and the shrinking last jobs of a rank.

| iterations | busy + idle | E-step span s | load1 median | sixth job |
|---|---|---|---|---|
| it004 | 7.60 + 1.09 = 8.69 | 28.5 | 119 | 6.66 + 2.84 = 9.50 |
| it005-it013 | 7.1-7.7 + 0.6-0.8 | 25.5-27.5 | 101-143 | 9.1-9.5 |
| it014 | 16.02 + 2.40 = 18.42 | 60.6 | 88 | 21.36 |
| it015-it017 | 18.8-19.0 + 0.9-1.0 | 64.6-65.4 | 48-64 | 20.8-21.3 |
| it018 | 7.45 + 2.67 = 10.13 | 33.2 | 73 | 10.53 |
| it019-it023 | 10.5-16.8 + 1.0-1.6 | 39.9-58.5 | 89-135 | 12.3-22.4 |

AICLK min 1337 MHz at it004 and it014, 1343 at it018, no sample under 1200. Idle at it004 fell from 2.84 to 1.09
and is now mostly the last tenth of the span; busy rose 0.94, as in the one-iteration arms: the reads share the host
cores with the chip servers. it004 busy 7.60: fine projection 2.06, page build 1.64, candidate readback 1.26, coarse
product 1.03, server host 0.97.

### The eighth job, with the candidate window cut

`full12.split` is rlx-full3's full12 (tree 7131300b, 2,006 s, map gate PASS): the seventh job plus the candidate window
cut and rlx-iter2's reference transform on a second follower.

| iterations | busy + idle | E-step span s | load1 median | seventh job |
|---|---|---|---|---|
| it004 | 6.86 + 0.90 = 7.76 | 25.5 | 116 | 8.69 |
| it005-it013 | 6.5-7.3 + 0.65-0.96 | 23.8-26.5 | | 7.8-8.4 |
| it014 | 14.88 + 2.46 = 17.35 | 57.1 | 70 | 18.42 |
| it015-it017 | 18.2-18.7 + 0.85-1.05 | 63.3-64.3 | | 19.7-19.9 |
| it018 | 7.58 + 2.59 = 10.17 | 33.4 | 76 | 10.13 |
| it019-it023 | 10.7-20.8 + 0.86-1.59 | 40.2-72.8 | | 12.2-17.8 |

AICLK min 1337 MHz at it004 and it014, 1343 at it018, no sample under 1200. At it004 the candidate readback fell
1.26 -> 0.83 and the fine page build 1.64 -> 1.55; busy 6.86 is now fine 4.36 (projection 2.03, page build 1.55,
host 0.55, read 0.20) and coarse 2.50 (product 1.00, read 0.83, host 0.32, image digest 0.25).

## Candidate window cut and page-build sleep (8 chips, it004)

`wg2sl.status`: tree A without, tree B with the radix window cut and the sleeping page-build wait, 3 ranks x K=4.

| arm | tree | chip-ms/p | busy | idle | coarse read | fine cpu | load1 start-end | cores busy | AICLK min |
|---|---|---|---|---|---|---|---|---|---|
| s03_0 | A | 7.59 | 7.20 | 0.39 | 1.06 | 2.43 | 329-199 | 0.66 | 1331 |
| s03_1 | B | 7.93 | 7.04 | 0.89 | 0.81 | 2.07 | 199-155 | 0.64 | 1343 |
| s03_1b | B | 14.92 | 12.58 | 2.33 | 1.93 | 4.08 | 57-99 | 0.76 | 1337 |
| s03_0b | A | 8.49 | 8.11 | 0.39 | 1.32 | 2.74 | 27-66 | 0.69 | 1337 |

No sample under 1200 MHz. s03_1b and s03_0b ran two hours after the first pair, and s03_1b shared its cores with
another arm (every term doubled, the product too), so it is not a reading. That leaves one B arm between two A arms:
coarse read 1.06 / 1.32 -> 0.81 and fine cpu 2.43 / 2.74 -> 2.07, the two terms the change touches. The totals do
not rank. 0 of 13,156 rows differ in any column in all three arms against s03_0, half maps 1-corr <= 2.4e-12.

### The same pair at it014 (8 chips, 10:14Z-10:21Z)

| arm | tree | it014 chip-ms/p | busy | idle | coarse read | coarse cpu | it015 chip-ms/p | it015 coarse read | load1 start-end | cores busy | AICLK min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s13_0 | A | 24.03 | 20.58 | 3.46 | 4.75 | 8.64 | 20.69 | 2.81 | 66-102 | 0.59 | 1337 |
| s13_1 | B | 22.51 | 19.30 | 3.21 | 3.33 | 7.21 | 18.77 | 1.91 | 54-51 | 0.59 | 1337 |

One pair, so it ranks the touched term only: the candidate readback falls 1.4 chip-ms a particle at it014 (9 orientation
chunks a batch, 217-226 dense) and 0.9 at it015, and the coarse product is level (7.02 / 6.99 and 11.72 / 11.80).
s13_0 has one sample under 1200 MHz of 696, the last one, as the chips close after the second E-step.
s13_1 against s13_0 at it014: 0 of 13,156 rows in Rot / Tilt / Psi / OriginX / OriginY / LogLikeli / significant samples,
3 Pmax rows <= 1.8e-4, half maps 1-corr <= 2.2e-12. The closing A arm is queued.

### The window cut on 32 chips (rlx-full3's arms, 13:00Z-13:11Z)

Tree A `a00196b2` without, tree B `7131300b` with the window cut and the sleeping page-build wait; binary relion-xs,
9 ranks x K=4, --j 288, native hand-out, `TT_RELION_TRIM=1` in all. Split by `ttsplit.py <log> 32`, first E-step.

| arm | tree | chip-ms/p | busy | idle | coarse read | fine cpu | E-step s | load1 median | AICLK min |
|---|---|---|---|---|---|---|---|---|---|
| x14_wa | A | 18.65 | 15.74 | 2.92 | 2.66 | 3.96 | 61.4 | 36 | 1337 |
| x14_wb | B | 17.23 | 14.72 | 2.51 | 1.79 | 2.99 | 56.7 | 48 | 1337 |
| x14_a | A | 18.48 | 15.71 | 2.78 | 2.64 | 3.98 | 60.7 | 101 | 1337 |
| x14_b | B | 17.88 | 14.72 | 3.17 | 1.79 | 3.01 | 58.9 | 58 | 1337 |
| x14_bb | B | 17.97 | 14.73 | 3.24 | 1.79 | 3.04 | 59.1 | 129 | 1337 |
| x14_aa | A | 19.60 | 15.72 | 3.88 | 2.65 | 3.99 | 64.5 | 93 | 1337 |
| x04_a | A | 9.22 | 6.99 | 2.23 | 1.09 | 2.72 | 30.3 | 120 | 1337 |
| x04_w | B | 8.35 | 6.68 | 1.67 | 0.79 | 2.32 | 27.4 | 174 | 1331 |
| x04_b | B | 8.90 | 6.62 | 2.28 | 0.76 | 2.31 | 29.2 | 93 | 1337 |

No AICLK sample under 1200 in any arm. Busy falls 1.0 chip-ms a particle at it014 (15.72 to 14.72 in all six) and
0.3-0.4 at it004; the coarse readback falls 0.86 and 0.31, the coarse product does not move (6.52-6.55, 1.02-1.03).
Against x14_wa (x04_a at it004): 0 of 105,247 rows in Rot / Tilt / Psi / OriginX / OriginY in all eight, at most 6 Pmax
rows <= 2.2e-4 and 1 LogLikeli row (A against A: 3-4 Pmax rows).

## Product K fit, half page build, and host-operand overlap (8 chips, chain39)

One tree (`9d5b6e7b`, all three switches default off), 3 ranks x K=4, --j 288, native hand-out, 1/8 job subset (13,156 particles). First runs on a new shape carry kernel compiles (`k03_0`, `k13_0`, `o17_0`, and `k13_1` estep 2); warm arms set the rates.

### K runs sized to K (`TT_RELION_K_FIT=1`)

| arm | K_FIT | iter | chip-ms/p | busy | idle | coarse prod | load1 start-end | cores busy | AICLK min |
|---|---|---|---|---|---|---|---|---|---|
| k03_1 | 1 (cold P 285) | it004 / it005 | 10.88 / 7.49 | 9.01 / 6.94 | 1.87 / 0.55 | 1.24 / 0.87 | 53-72 | 0.66 | 1337 |
| k03_1b | 1 (warm) | it004 / it005 | 9.71 / 7.37 | 8.57 / 7.03 | 1.15 / 0.34 | 1.01 / 0.91 | 44-75 | 0.68 | 1337 |
| k03_0b | 0 (warm) | it004 / it005 | 10.01 / 7.67 | 8.88 / 7.31 | 1.13 / 0.36 | 1.22 / 1.11 | 45-49 | 0.68 | 1343 |
| k13_1 | 1 (warm it014) | it014 / it015 | 20.04 / 22.79 | 16.93 / 20.38 | 3.10 / 2.40 | 5.25 / 13.03 | 62-79 | 0.62 | 1337 |
| k13_1b | 1 (warm) | it014 / it015 | 20.18 / 18.08 | 17.17 / 16.77 | 3.01 / 1.31 | 5.26 / 10.65 | 69-60 | 0.60 | 1337 |
| k13_0b | 0 (warm) | it014 / it015 | 21.53 / 18.51 | 18.56 / 18.02 | 2.96 / 0.49 | 6.92 / 11.75 | 69-47 | 0.58 | 1337 |

No AICLK sample under 1200 MHz in any arm. Warm coarse product falls 1.22 -> 1.01 at it004, 1.11 -> 0.87-0.91 at it005, 6.92 -> 5.25-5.26 at it014 (-24 %), and 11.75 -> 10.65 at it015. Accuracy against `k03_0` / `k13_0`: 0 of 13,156 rows differ in Rot / Tilt / Psi / OriginX / OriginY in all arms (at it004: 0 in every column; at it014 `k13_1` 0 in every column, `k13_1b` 1 Pmax row 3.1e-5, 1 significant count, half maps 1-corr <= 2.6e-12).

### Half-width page build (`TT_RELION_PAGE_HALF=1`)

Float64 replay gate at it004 (160 fine calls): PASS 160/160 argmin, 160/160 sets, err 1.059e-3 (identical to off), AICLK min 1343 MHz inside calls.

| arm | PAGE_HALF | iter | chip-ms/p | busy | idle | fine page build | fine cpu | load1 start-end | cores busy | AICLK min |
|---|---|---|---|---|---|---|---|---|---|---|
| h03_1 | 1 | it004 / it005 | 6.70 / 5.67 | 5.83 / 5.29 | 0.87 / 0.38 | 0.96 / 0.85 | 1.60 / 1.36 | 20-35 | 0.61 | 1343 |
| h03_1b | 1 | it004 / it005 | 9.69 / 7.38 | 8.44 / 6.98 | 1.25 / 0.40 | 1.40 / 1.17 | 2.47 / 1.90 | 32-94 | 0.69 | 1343 |
| h03_0b | 0 | it004 / it005 | 9.39 / 7.70 | 8.96 / 7.31 | 0.43 / 0.39 | 2.17 / 1.81 | 2.84 / 2.27 | 35-46 | 0.67 | 1343 |

No AICLK sample under 1200 MHz. `h03_0` was cut short before its star file by a scheduled whole-box window. At matched cores_busy (`h03_1b` vs `h03_0b`), fine page build falls 2.17 -> 1.40 at it004 and 1.81 -> 1.17 at it005 (-35 %); fine server CPU falls 2.84 -> 2.47 and 2.27 -> 1.90. Accuracy against `h03_0b`: 0 of 13,156 rows differ in Rot / Tilt / Psi / OriginX / OriginY / Pmax / LogLikeli in both `h03_1` and `h03_1b` (1 significant count row in `h03_1`, 0 in `h03_1b`).

### Host-operand overlap (`TT_RELION_OVERLAP=1`)

| arm | OVERLAP | iter | chip-ms/p | busy | idle | fine host | fine page build | load1 start-end | cores busy | AICLK min |
|---|---|---|---|---|---|---|---|---|---|---|
| o03_0 | 0 | it004 / it005 | 10.15 / 7.65 | 8.82 / 7.26 | 1.33 / 0.39 | 0.79 / 0.64 | 2.08 / 1.75 | 33-64 | 0.68 | 1337 |
| o03_1 | 1 | it004 / it005 | 9.64 / 7.35 | 8.70 / 6.93 | 0.94 / 0.42 | 0.36 / 0.26 | 2.32 / 1.82 | 42-84 | 0.69 | 1343 |
| o03_1b | 1 | it004 / it005 | 9.14 / 7.58 | 8.73 / 7.14 | 0.41 / 0.44 | 0.39 / 0.31 | 2.24 / 1.89 | 52-79 | 0.68 | 1343 |
| o03_0b | 0 | it004 / it005 | 11.02 / 7.66 | 9.06 / 7.22 | 1.95 / 0.44 | 0.83 / 0.64 | 2.10 / 1.73 | 47-72 | 0.66 | 1343 |
| o17_1 | 1 (warm) | it018 / it019 | 10.71 / 7.94 | 8.10 / 7.27 | 2.61 / 0.68 | 0.96 / 0.83 | 3.06 / 1.78 | 31-66 | 0.71 | 1343 |
| o17_1b | 1 (warm) | it018 / it019 | 10.48 / 8.41 | 8.78 / 7.64 | 1.69 / 0.77 | 1.06 / 0.88 | 3.44 / 1.99 | 41-65 | 0.71 | 1343 |
| o17_0b | 0 (warm) | it018 / it019 | 10.72 / 8.32 | 8.74 / 7.78 | 1.97 / 0.54 | 2.10 / 1.39 | 2.83 / 1.66 | 42-76 | 0.70 | 1343 |

No AICLK sample under 1200 MHz. At it004/it005, fine host drops 0.81 -> 0.38 and 0.64 -> 0.28 while page build absorbs ~0.18 of overshoot, leaving a net -0.22 busy (-0.4 to -1.2 total in ABBA). Accuracy: 0 of 13,156 rows differ in every column at it004 (`o03_1`, `o03_1b` vs `o03_0`, half maps 1-corr <= 1.2e-13); 0 pose and origin rows at it018 (15 Pmax rows <= 2.3e-4, inside the 17 Pmax rows of `o17_0b` vs `o17_0`). All three levers are now default on.

## In a full job: full14 (32 chips, tree `e5eb6e5b`, relion-xu, 1,802 s, 28 iterations)

K_FIT, PAGE_HALF, and OVERLAP default on (`c8c78b47`) plus iter2 levers 6+8 (`e5eb6e5b`), 9 ranks x K=4, --j 288, native hand-out, `TT_RELION_WAVG=252`, `TT_RELION_WAVG_FUSED=252`. Raw split: `full14.split`.

| it (estep) | span s | total chip-ms/p | busy | idle | load1 median | AICLK min |
|---|---|---|---|---|---|---|
| it004 (estep 3) | 25.3 | 7.69 | 6.06 | 1.64 | 88 | 1337 |
| it005-it012 (esteps 4-11) | 23.0-27.8 | 7.00-8.45 | 5.56-7.05 | 1.40-1.73 | 81-93 | 1337 |
| it013 (estep 12, first 3.75 deg) | 42.0 | 12.79 | 9.59 | 3.20 | - | 1337 |
| it014 (estep 13, P 1021) | 39.3 | 11.97 | 10.81 | 1.15 | 110 | 1337 |
| it015-it017 (esteps 14-16) | 39.8-41.7 | 12.12-12.72 | 10.90-11.64 | 1.09-1.29 | 93 | 1337 |
| it018 (estep 17, 1.875 deg) | 32.6 | 9.93 | 7.16 | 2.77 | 100 | 1343 |

0 AICLK samples under 1200 MHz across it004 (768 samples), it014 (1,152), and it018 (928). At it004, busy falls from 6.86 (full12) to 6.06 (fine 3.56: proj 2.03, page build 0.91, host 0.36, read 0.23; coarse 2.50: read 0.91, prod 0.83, imgdig 0.26, host 0.25), while idle is 1.64 (0.94 in the last two tenths: tail 89 chip-s, 0 job-boundary gaps). At it014, total falls from 17.35 (full12) to 11.97 (busy 10.81: coarse prod 6.27, read 1.43, fine proj 1.05, page build 0.70).

## Chain41 (8 chips, `3b3dc960`): PAGE_FMA flat, CAND_SLICE rejected

- `TT_RELION_CAND_SLICE=1`: dynamic `ttnn.slice` on per-batch `max_n` triggers kernel recompiles and doubles coarse `read` at it004 (0.55 -> 1.16-1.98) and it014 (1.53 -> 7.08-29.48). Removed.
- `TT_RELION_PAGE_FMA=1`: float64 replay gate PASS (160/160 argmin and sets, err 0.0009381 vs 0.001059 off, AICLK min 1350); 0/13,156 pose/origin rows in ABBA at it004; fine page build 0.96/0.95 off vs 0.92/0.96 on (flat within noise). Kept opt-in.

## Levers 15-18 and `--pool 6` (8 chips, chains 42-45)

All arms on 8 BH chips (K=4, 3 ranks x --j 288, native hand-out, 1/8 job subset 13,156 particles), AICLK min 1331-1350 MHz, 0 samples under 1200 MHz.

- **Lever 15 (`ea10f8f1`, `proj_rot` fused x+y lerps + unrolled L1 scatter)**: warm `proj` it004 `1.85/1.83 -> 1.80`, it005 `1.31/1.29 -> 1.27`, it018 `1.30 -> 1.26`, it019 `0.81 -> 0.72`. Float64 gate PASS 160/160 (`err 0.001059`), 0/13,156 pose/origin rows across all three shapes.
- **Lever 16 (`03fce75b` + `4ea1a8ef`, `_candidates` small-chunk direct read + `proj_rot` `images(0)` overlap)**: warm it004 fine `proj` `1.86/1.83 -> 1.76`, coarse `read` `0.66/0.57 -> 0.52`, busy `5.32/4.99 -> 4.85`; it005 busy `4.04 -> 3.94`; it014 fine `proj` `2.88/2.90 -> 2.81`; it019 coarse `proj` `2.11/2.10 -> 1.79`, busy `4.46/4.37 -> 4.18`. Float64 gate PASS 160/160, 0/13,156 pose/origin rows across all three shapes.
- **`--pool 6` vs `--pool 12`**: zero busy overhead on 8 chips (`4.88` vs `4.88-4.96`), 0/13,156 pose/origin rows; targets the `0.94` chip-ms/p ragged tail idle at it004 on 32 chips.
- **Lever 17 (`68e2f5d1`, `TT_RELION_PROJ_AHEAD=1`)**: regressed `proj` in all three shapes (`1.77 -> 1.90` it004, `2.68 -> 3.02` it014, `1.78 -> 2.27` it019). Reverted (`9e150372`).
- **Lever 18 (`TT_RELION_PAGE_KERN=1`, fused `direct_pages` `ttnn.generic_op` kernel, `wg2k18.status`, now default on)**: replaces ~29 ttnn ops in `_direct_pages` (~840 MB -> ~86 MB DRAM traffic, 1 op dispatch). 1-chip unit check bit-exact (`max_abs=0.0`, 5.35x `zero=False`, 7.37x `zero=True`). Float64 replay gate `pk1` PASS 160/160 argmin and sets (`err 0.001059`, identical to off, AICLK min 1350, `cpu_s 1.72 -> 0.57`).

| arm | PAGE_KERN | iter | chip-ms/p | busy | idle | fine imgdig | fine cpu | load1 | AICLK min |
|---|---|---|---|---|---|---|---|---|---|
| p03_0 / p03_0b | 0 | it004 | 5.35 / 5.35 | 4.68 / 4.82 | 0.66 / 0.53 | 0.96 / 0.98 | 1.56 / 1.57 | 46 / 47 | 1337 / 1337 |
| p03_1 / p03_1b | 1 | it004 | 4.96 / 4.46 | 4.33 / 4.24 | 0.64 / 0.22 | 0.36 / 0.36 | 0.98 / 0.99 | 52 / 55 | 1337 / 1337 |
| p03_0 / p03_0b | 0 | it005 | 4.20 / 4.05 | 3.78 / 3.80 | 0.42 / 0.25 | 0.77 / 0.76 | 1.15 / 1.13 | 46 / 47 | 1337 / 1337 |
| p03_1 / p03_1b | 1 | it005 | 3.74 / 3.89 | 3.48 / 3.42 | 0.26 / 0.47 | 0.33 / 0.30 | 0.78 / 0.76 | 52 / 55 | 1337 / 1337 |
| p13_0 / p13_0b | 0 | it014 | 13.98 / 13.55 | 11.59 / 11.24 | 2.39 / 2.31 | 1.38 / 1.39 | 2.43 / 2.13 | 33 / 6 | 1337 / 1337 |
| p13_1 | 1 | it014 | 13.25 | 10.52 | 2.72 | 0.49 | 1.70 | 17 | 1337 |
| p17_0 / p17_0b | 0 | it018 | 4.98 / 4.71 | 4.10 / 4.24 | 0.88 / 0.48 | 1.13 / 1.17 | 1.42 / 1.44 | 19 / 44 | 1350 / 1343 |
| p17_1 / p17_1b | 1 | it018 | 4.66 / 4.34 | 3.63 / 3.79 | 1.03 / 0.55 | 0.61 / 0.70 | 1.14 / 1.12 | 34 / 50 | 1350 / 1343 |
| p17_0 / p17_0b | 0 | it019 | 4.44 / 4.44 | 4.10 / 4.10 | 0.34 / 0.33 | 0.68 / 0.70 | 1.13 / 1.13 | 19 / 44 | 1350 / 1343 |
| p17_1 / p17_1b | 1 | it019 | 4.14 / 3.97 | 3.78 / 3.77 | 0.36 / 0.20 | 0.38 / 0.38 | 0.89 / 0.88 | 34 / 50 | 1350 / 1343 |

Accuracy (`p03_1`/`p03_1b` vs `p03_0`, `p13_1` vs `p13_0`, `p17_1`/`p17_1b` vs `p17_0`): 0/13,156 rows differ in Rot / Tilt / Psi / OriginX / OriginY / LogLikeli across all three shapes; half maps 1-corr `0.00e+00` (`p03_1`), `1.07e-13` (`p03_1b`), `2.25e-12` (`p13_1`), and `<= 2.07e-12` (`p17_1`/`p17_1b`).

- **Lever 19 (`TT_RELION_OZ_ALL=1`, fused all-diagonals `oz_all` + `oz_combine` epilogue, `wg2k19b.status`, now default on)**: fuses all Ozaki diagonals and the `oz_combine` epilogue into one `ttnn.generic_op` pass over `A`/`B` per K-run (eliminating the `S` tensor in DRAM). 1-chip unit check bit-exact (`diff=0.0`, AICLK min 1331): it014 B2 3.24x (`4.87 -> 1.50 ms`), B 1.35x (`14.61 -> 10.83 ms`), it004 B2 2.23x (`2.04 -> 0.92 ms`), B 1.47x (`5.65 -> 3.85 ms`). Float64 replay gate `oz1` PASS 160/160 argmin and sets (`err 0.001059`, AICLK min 1350).

| arm | OZ_ALL | iter | chip-ms/p | busy | idle | coarse prod | coarse cpu | load1 | AICLK min |
|---|---|---|---|---|---|---|---|---|---|
| o13_0 / o13_0b | 0 | it014 | 13.07 / 13.18 | 10.45 / 10.48 | 2.62 / 2.70 | 4.75 / 4.73 | 3.92 / 3.93 | 23 / 18 | 1337 / 1337 |
| o13_1 / o13_1b | 1 | it014 | 12.13 / 12.69 | 9.63 / 9.58 | 2.49 / 3.11 | 3.65 / 3.66 | 3.56 / 3.48 | 34 / 34 | 1325 / 1325 |
| o13_0 / o13_0b | 0 | it015 | 13.74 / 13.62 | 13.18 / 13.02 | 0.56 / 0.60 | 10.25 / 10.18 | 4.79 / 4.76 | 23 / 18 | 1337 / 1337 |
| o13_1b (warm) | 1 | it015 | 10.78 | 10.38 | 0.40 | 7.54 | 3.88 | 34 | 1325 |
| o03_0 / o03_0b | 0 | it004 | 4.91 / 5.01 | 4.14 / 4.23 | 0.77 / 0.78 | 0.80 / 0.82 | 1.54 / 1.64 | 16 / 21 | 1337 / 1331 |
| o03_1b (warm) | 1 | it004 | 4.71 | 4.01 | 0.70 | 0.59 | 1.44 | 51 | 1325 |
| o03_0 / o03_0b | 0 | it005 | 4.07 / 3.71 | 3.47 / 3.43 | 0.61 / 0.27 | 0.76 / 0.75 | 1.11 / 1.08 | 16 / 21 | 1337 / 1331 |
| o03_1 / o03_1b | 1 | it005 | 4.09 / 3.69 | 3.25 / 3.27 | 0.84 / 0.41 | 0.62 / 0.55 | 0.98 / 0.92 | 162 / 51 | 1337 / 1325 |

`o13_1` at it015 held 8 first-run JIT compile batches (17.7 s); `o03_1` at it004 overlapped a host CPU job (load1 162, 7 slow batches). Warm `o13_1b` and `o03_1b` cut coarse `prod` by 23-27% across it004 (`0.80/0.82 -> 0.59`), it005 (`0.76/0.75 -> 0.55`), it014 (`4.75/4.73 -> 3.65/3.66`), and it015 (`10.25/10.18 -> 7.54`, -2.72 busy chip-ms/p). Accuracy: 0/13,156 rows differ in Rot / Tilt / Psi / OriginX / OriginY / LogLikeli / NrOfSignificantSamples in both `o13` and `o03` (`o03_1`/`o03_1b` 0 in all 8 columns; `o13_1b` 1 Pmax row 1e-5 vs repeat floor 2 rows 1e-5); half maps 1-corr `0.00e+00` to `2.68e-12`.

## In a full job: full15 (32 chips, tree `89a1ea8b`, relion-xy, 1,549 s, 28 iterations)

Includes Levers 15, 16, 18 (`TT_RELION_PAGE_KERN=1`), and 19 (`TT_RELION_OZ_ALL=1`) plus `late2` dual-RISC-V `proj_rot` and `iter2` levers 4b+9, 9 ranks x K=4, --j 288, --pool 12, native hand-out, `TT_RELION_WAVG=248`, `TT_RELION_WAVG_FUSED=248`. Quiet host (foreign CPU 0.0-0.1 cores). Raw split: `full15.split`.

| it (estep) | span s | total chip-ms/p | busy | idle | load1 median | AICLK min |
|---|---|---|---|---|---|---|
| it004 (estep 3) | 22.8 | 6.93 | 4.91 | 2.02 | 101 | 1325 |
| it005-it013 (esteps 4-12) | 21.1-25.9 | 6.44-7.88 | 4.35-5.89 | 1.99-2.34 | 100-159 | 1325 |
| it014 (estep 13, first 3.75 deg) | 48.0 | 14.60 | 11.05 | 3.56 | 135 | 1325 |
| it015-it017 (esteps 14-16, P 1021) | 46.0-48.2 | 14.02-14.66 | 12.64-13.49 | 1.17-1.38 | 62-90 | 1325 |
| it018 (estep 17, 1.875 deg) | 30.8 | 9.37 | 4.52 | 4.86 | 99 | 1343 |
| it019-it023 (esteps 18-22) | 34.1-65.1 | 10.39-19.84 | 5.75-14.69 | 2.65-5.15 | 140-242 | 1325 |

0 AICLK samples under 1200 MHz across it004 (672 samples), it014 (1,440), it018 (896), and the whole job (42,912 samples before `run_class001.mrc`). At it004, busy falls from 6.06 (full14) to 4.91 (fine 2.61: proj 1.59, page build 0.58, read 0.24, host 0.17; coarse 2.30: read 0.82, prod 0.62, host 0.27, imgdig 0.27, proj 0.23) and total wall hits 6.93 chip-ms/p (2.96x faster than the 20.5 baseline; E span 68 -> 22.8 s). Idle at it004 is 2.02 (0.79 in the last two tenths, steady busy share 0.74-0.79). At it014, total is 14.60 (48.0 s vs full5 105 s, 2.19x; coarse prod 3.90, coarse read 2.45, fine proj 2.17, ragged tail idle 3.56 with 12 chips finishing 12-13 s early); it015-it017 ran 21 translations per particle (497 rows/batch, 4,434 batches vs full14's 13 translations / 3,362 batches) at 272-278 ms/batch. At it018, busy drops 7.16 -> 4.52 and total is 9.37 (30.8 s vs full5 110 s, 3.57x; idle 4.86, host-bound). Accuracy: full15 PASS (masked 3.23758 A, full-map FSC worst shell 0.9975 vs seeds' 0.9978, half maps 1.0000); ABBA15 on 32 chips showed 0/105,247 pose rows at it004/it018/it026 and 1/105,247 at it014 (matching base-vs-base tie-break).




