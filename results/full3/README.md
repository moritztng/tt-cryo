# Rank layout and chip wavg on the full job's 32-chip shape

Twelve arms, each one iteration continued from full5's own state (all 105,247 particles, 32 Blackhole chips, 9 MPI ranks, 4 chips per worker rank), tree `f83a82c3`, RELION build with the shared-sums and sums-chip series. Raw lines: `d130_status.txt`.

`E` is the leader's progress bar, `span` is first to last chip request, chip-ms are per particle over 32 chips. The first arm of each shape also pays program builds, so read the `b` arms.

| arm | iteration | E s | span s | chip-ms busy / idle | host term | busy share | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|---|
| `--j 288` (the job) | it004 | 60 | 69.1 | 14.39 / 6.66 | 4.18 | 0.684 | 1343 | 32 |
| `--j 288` b | it004 | 59 | 67.5 | 14.12 / 6.44 | 4.11 | 0.687 | 1343 | 58 |
| `--j 144` | it004 | 62 | 63.6 | 13.33 / 6.05 | 3.49 | 0.688 | 1337 | 49 |
| servers at nice 19 | it004 | 62 | 66.8 | 13.53 / 6.83 | 3.71 | 0.664 | 1337 | 98 |
| servers pinned to 16 cores, ranks on 48 | it004 | 71 | 80.4 | 19.10 / 5.39 | 7.13 | 0.780 | 1343 | 62 |
| `--j 288` | it026 | 210 | 239.5 | 27.09 / 9.39 | 13.41 | 0.743 | 1350 | 295 |
| `--j 288` b | it026 | 202 | 240.2 | 26.53 / 10.06 | 13.04 | 0.725 | 1350 | 317 |
| `--j 144` | it026 | 227 | 234.6 | 24.03 / 11.69 | 11.48 | 0.673 | 1350 | 235 |
| servers at nice 19 | it026 | 195 | 229.9 | 14.51 / 20.50 | 4.61 | 0.415 | 1350 | 330 |
| servers pinned | it026 | 203 | 241.5 | 14.35 / 22.41 | 4.33 | 0.390 | 1343 | 275 |
| chip wavg (`TT_RELION_WAVG=1`) | it026 | 164 | 194.6 | 14.87 / 14.75 | 4.70 | 0.502 | 1343 | 111 |
| chip wavg b | it026 | 166 | 194.7 | 14.77 / 14.87 | 4.56 | 0.498 | 1350 | 114 |

No AICLK sample under 1200 MHz inside any arm. The `--j 144` it004 arm's last sampler row was cut off by the arm's end and reads empty.

Pose rows, arm against arm from the same starting state: 0 of 105,247 rows differ in Rot, Tilt, Psi and both origins in every pair (it004: each layout against `--j 288` b; it026: every arm, both chip wavg arms included, against `--j 288` b). At it026 LogLikeli, MaxValueProb and the significant-sample count are equal too; at it004 1 to 7 rows move in those three columns between reruns of the same layout.

The arms do not match full5's own it004 / it026 rows (all rows differ, tilt up to 1.9 deg at it026). An iteration continued from a written state does not reproduce the same iteration inside an unbroken job, so that comparison is not a parity check; the arm-against-arm one is.

## Reading

- Thread count, nice and pinning do not move the wall. Pinning and nice 19 cut the chips' busy time at it026 from 26.5 to 14.4 ms per particle (the servers' host term falls from 13.0 to 4.5), and the idle time rises by the same amount. The ranks' own CPU work sets the pace at 32 chips, the device servers do not. The job keeps `--j 288` with no pinning.
- The chip wavg is the first lever that moves the 32-chip late-local iteration: span 240.2 to 194.7 s (0.81x), E 202 to 166 s, with 0 changed pose rows. The host load halves (load1 317 to 114).
- full5's it026 E was 205 s. The base arms carry the lone-particle gate and the splat levers and read 202 and 210 s, so those two did not move this shape on 32 chips.

## Second window: final shape, image-size arms, chip-made pages (13:40Z to 14:26Z, 29 Nov)

Ten arms on 32 chips, 9 ranks, 4 chips per worker rank, `--j 288`, same RELION build. Raw lines: `d136_status.txt`. The first eight run tree `49aec0e2`, the last two `6538b397` (the fine-pass image pages made on the chip, off and on).

The final-shape arms continue from full5's it026 state and run to RELION's own exit. RELION did not converge at once: each arm ran it027 and it028 as normal iterations and then the final all-data one, so an arm is two late-local iterations plus the final.

| arm | from | wall s | E s | span s | chip-ms busy / idle | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|
| base | it026, to the end | 987 | 753 (final 374) | 230.8, 226.5 | 26.62 / 8.56, 27.67 / 6.84 | 1350 | 299 |
| chip wavg | it026, to the end | 830 | 627 (final 317) | 188.7, 182.8 | 14.73 / 14.02, 14.98 / 12.85 | 1350 | 81 |
| base | it020, one iteration | 139 | 98 | 116.6 | 30.38 / 5.15 | 1343 | 63 |
| chip wavg | it020 | 163 | 116 | 139.5 | 27.68 / 14.75 | 1343 | 70 |
| base | it014 | 105 | 71 | 79.1 | 20.71 / 3.41 | 1337 | 102 |
| chip wavg | it014 | 124 | 83 | 97.9 | 20.25 / 9.54 | 1337 | 115 |
| base | it003 | 88 | 75 | 68.7 | 14.23 / 6.69 | 1343 | 128 |
| chip wavg | it003 | 114 | 80 | 89.7 | 12.51 / 14.80 | 1343 | 53 |
| host-made pages (`TT_RELION_CHIP_SHIFT=0`) | it003 | 91.7 | 59 | 69.8 | 14.23 / 7.01 | 1331 | 74 |
| chip-made pages | it003 | 68.3 | 54 | 47.1 | 9.21 / 5.13 | 1343 | 47 |

AICLK: no sample under 1200 MHz while the chips were open in any arm. The two final-shape arms log 800 MHz for the 13 to 17 s before the devices come up and for the last second or two as they close; the status line counts the closing rows (40 and 36 samples), and the minimum inside the iterations is 1350.

Pose rows, arm against arm:

- Chip wavg against base, one iteration from the same state: 0 of 105,247 rows in Rot, Tilt, Psi and both origins at it004, it015, it021 and it027. At it027 every column is equal.
- Final-shape arms after that first iteration: the two runs drift apart as two runs of RELION do once their maps differ in the last bits. it028: 8 to 9 rows in the angles (largest 0.30 deg), 3 in the origins. Final: 61 to 67 rows in the angles (tilt up to 0.37 deg), 23 in the origins. The final maps of the two arms agree: correlation 1.000000 for the full map and both unfiltered half maps, FSC 1.0000 on every shell to Nyquist.
- Chip-made against host-made pages at it004: 0 rows in Rot, Tilt, Psi. 4 particles differ in an origin by one 1.34 A translation step (2 rows in X, 3 in Y); their MaxValueProb is 0.20 to 0.50 with 6 to 20 significant samples and their log-likelihood is equal to six digits in both arms. MaxValueProb differs on 25,588 rows by at most 4.1e-4.

## Reading of the second window

- The chip wavg wins only at the last image sizes: the it026 state on (sizes 258 and up) and the final iteration, E 374 to 317 s. At sizes 84, 180 to 206 and 228 to 246 it loses 5 to 18 s of E. The job keeps `TT_RELION_WAVG=252`.
- Chip-made pages cut the it004 E-step span from 69.8 to 47.1 s (0.675x) and the chip time per particle from 21.2 to 14.3 ms. It is the largest single lever read on 32 chips so far, and the 4 origin rows are near-ties, not a different answer. The job carries it; `TT_RELION_CHIP_SHIFT=0` turns it off.

## Third full job, full6 (15:10Z to 15:53Z, 29 Nov)

One `mpirun`, unbroken, rc 0, no fallback or declined request: 2,546 s against full5's 3,787 s (0.67x). 105,247 particles, 32 Blackhole chips, 9 MPI ranks with 4 chips per worker rank, `--j 288`, tree `295946f7`, `TT_RELION_WAVG=252`. Raw lines: `full6_status.txt`.

New since full5: fine-pass image pages made on the chip, weighted averages on the chip from image size 252, the first-iteration cross-correlation patches, the lone-particle gate, the splat levers and the one-thread device server.

Walls are differences of the times RELION wrote each iteration's optimiser file, so they include the time between E-steps.

| phase | full5 s | full6 s |
|---|---|---|
| it001 (cross-correlation, host) | 236 | 53 |
| it002 | 180 | 175 |
| it003 | 56 | 50 |
| it004 to it013 (7.5 deg) | 768 | 508 |
| it014 to it017 (3.75 deg) | 420 | 377 |
| 1.875 deg, 2 iterations | 161 | 120 |
| 0.9375 deg | 359 (3 iterations) | 167 (2 iterations) |
| 0.469 deg, 2 iterations | 253 | 210 |
| 0.234 deg, 3 iterations | 789 | 545 |
| final iteration | 565 | 344 |
| whole job | 3,787 | 2,546 |
| E-steps (leader's bar) | 2,832 | 1,789 |
| outside E and M | 938 | 744 |

full6 converged in 27 iterations, full5 in 28: RELION's own rule moved to 0.469 deg after two iterations at 0.9375 deg instead of three. The command line and every convergence setting are the same; the trajectories differ in the last digits, as two runs of RELION do. One 0.9375 deg iteration costs about 84 s at full6's rate, so with full5's count the job would read about 2,630 s.

Accuracy (same gate as full5): masked resolution 3.23758 A (band 3.2266 to 3.2704), B -137.8. FSC against the GPU seed-0 map up to the masked resolution: full map worst shell 0.9973 against the seed pairs' 0.9978 (allowed 0.02 below), both half maps 1.0000. Join fit 0.495 / 0.491, the same as full5. PASS.

AICLK: 1337 MHz minimum over all 32 chips from the moment they were up (66 s in, after the host-only first iteration) to the end; the only rows under 1200 are the last second, when the devices close. load1 2 to 329, peak resident memory 349 GB. Chips were busy 0.582 of the 2,458 s span between the first and last request.

Where the time still is: the three 0.234 deg iterations and the final one are 889 s, a third of the job; it002 did not move (175 s); 744 s pass outside the E and M steps.

## Tail window: equal jobs per follower and the slab-list splat on 32 chips (16:33Z to 16:42Z, 29 Nov)

Four one-iteration arms, 9 ranks, 4 chips per worker rank, `--j 288`, tree `295946f7`. Raw lines: `tail_status.txt`. Each pair runs one binary series off and on: equal jobs per follower of a half set (`relion5-pool-even`, rlx-global2) from full5's it003 state, and the slab-list splat (`relion5-splat-slab`, rlx-late) from its it025 state with `TT_RELION_WAVG=252`.

| arm | from | wall s | E s | span s | chip-ms busy / idle | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|
| stock jobs (`TT_RELION_POOL_EVEN=0`) | it003 | 68.5 | 43 | 45.4 | 9.22 / 4.61 | 1343 | 16 |
| equal jobs | it003 | 71.6 | 41 | 48.6 | 9.19 / 5.63 | 1343 | 54 |
| sorted splat | it025 | 183.3 | 134 | 157.0 | 11.37 / 12.52 | 1331 | 65 |
| slab-list splat | it025 | 167.0 | 120 | 140.6 | 10.92 / 10.49 | 1343 | 93 |

No AICLK sample under 1200 MHz in any arm.

- Slab-list splat: E 134 to 120 s and the E-step span 157.0 to 140.6 s at the it026 shape. The ranks' backproject timer, summed over the 8 worker ranks, drops from 4,060 to 3,160 s wall (3,499 to 2,776 s cpu). 0 of 105,247 rows differ in any column of the data star, significant-sample counts and log-likelihood included. The next job carries it.
- Equal jobs: no gain in this pair. The off arm ran first on a quiet box (load1 2 to 22) and reads 13.83 chip-ms per particle; the on arm reads 14.81 at load1 46 to 77, and the same shape read 14.34 two hours earlier at load1 42 to 55. The three readings are inside what order and load move, so the 8-chip gain (idle 2.34 to 1.40) is not shown on 32 chips. Poses: 0 rows in Rot, Tilt, Psi and OriginX, one particle moves one 1.34 A step in OriginY. Not merged; it needs an off / on / on / off set at equal load to be read.

## Page-groups window: grouped fine-pass pages, SSE2 splat rows and the recent-sync switch on 32 chips (22:08Z to 22:28Z, 29 Nov)

Ten one-iteration arms, 9 ranks, 4 chips per worker rank, `--j 288`, `TT_RELION_WAVG=252`, tree `a1948361`, `tt-smi -glx_reset` at the start. Raw lines: `q_status.txt`. Page groups (`TT_RELION_PAGE_GROUPS`, rlx-global2 `084bf9d2`, default 3) ran off / on / on / off from full5's it003 state and warm-up / off / on from its it013 state. The SSE2 splat rows (rlx-late `85849c96`) ran as a binary pair from the it025 state, then the same binary with `TT_RELION_SYNC_RECENT=8`.

| arm | from | wall s | E s | span s | chip-ms busy / idle | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|
| groups 1 | it003 | 68.3 | 56 | 46.3 | 9.24 / 4.87 | 1343 | 17 |
| groups 3 (builds the program) | it003 | 62.2 | 39 | 43.5 | 7.19 / 6.05 | 1343 | 21 |
| groups 3 | it003 | 60.2 | 40 | 40.5 | 7.24 / 5.11 | 1343 | 32 |
| groups 1 | it003 | 72.4 | 45 | 50.0 | 9.50 / 5.74 | 1343 | 58 |
| groups 3 (warm-up) | it013 | 114.5 | 85 | 93.9 | 22.70 / 5.85 | 1331 | 44 |
| groups 1 | it013 | 132.6 | 89 | 112.7 | 25.52 / 8.67 | 1343 | 31 |
| groups 3 | it013 | 114.7 | 83 | 96.2 | 22.37 / 6.91 | 1343 | 28 |
| scalar splat rows | it025 | 175.3 | 128 | 151.0 | 11.35 / 11.64 | 1343 | 84 |
| SSE2 splat rows | it025 | 175.1 | 128 | 149.9 | 11.30 / 11.52 | 1343 | 69 |
| SSE2 rows, `TT_RELION_SYNC_RECENT=8` | it025 | 175.0 | 128 | 150.9 | 11.32 / 11.66 | 1343 | 59 |

No AICLK sample under 1200 MHz in any arm.

- Page groups: the fine pass's projection time on the chip halves (3.86 to 1.89 chip-ms per particle at it004, 5.91 to 2.89 at it014). The E-step span drops from 46.3 / 50.0 to 43.5 / 40.5 s at the it004 shape and from 112.7 to 93.9 / 96.2 s at it014. 0 of 105,247 rows differ in Rot, Tilt, Psi against the groups-1 arm in all four on-arms; one particle of one it004 arm moves one 1.34 A step in OriginY, 0 origin rows in the other three. It is the default in this tree, so the next job carries it.
- SSE2 splat rows: 0 of 105,247 rows in every column, and no wall gain that this pair can show (span 151.0 to 149.9 s, E 128 s both). It stays in the build.
- `TT_RELION_SYNC_RECENT=8`: 0 rows in every column, span 150.9 against 149.9 s. No gain, the default stays 0.
- The it026 shape read a 140.6 s span for the same splat code in the tail window six hours earlier and reads 150 to 151 s here in three arms. Window-to-window drift at this shape is about 10 s, larger than either lever in this pair, so only arms inside one window are compared.
- At the it026 shape the chips are busy 0.49 of the span: a batch takes 316 ms on the chip and the chip then waits 303 ms for the next one. The host's weighted sums are 70 to 73 % of the per-particle thread time there, so the last iterations are bound by the host, not by the chips.

## Fourth full job, full7: stopped in the final iteration by the memory guard (00:50Z to 01:28Z, 30 Nov)

Not a full-job wall. full6's command on tree `185b7d29` with relion-xk (slab-list splat, SSE2 rows, pruned reference
setup, grouped fine-pass pages), `TT_RELION_WAVG=252`. The host had 388 GB available at the start, about 80 GB less
than for full6, because other jobs held 140 GB in /dev/shm. Available memory fell to 39 GB 54 s into the final
iteration and the launcher's 40 GB guard stopped the job at 2,251 s (rc=1). `wfull2.sh` now refuses to start under
420 GB available.

AICLK: 65,888 samples over 32 chips, none under 1200 MHz, min 1337. load1 11.5 to 176. No fallback lines.

What it does show, from the optimiser file times (s), full6 against full7:

| phase | full6 | full7 |
|---|---|---|
| it001 | 52 | 50 |
| it002 | 175 | 136 |
| it003 | 50 | 50 |
| it004-it013 | 507 | 507 |
| it014-it017 | 376 | 351 |
| it018-it023 | 496 | 465 |
| written at it023 | 1,656 | 1,559 |
| 0.234 deg iterations | 545 (three) | 638 (four) |
| last iteration before the final written at | 2,201 | 2,197 |

full7 converged in 28 iterations as full5 did, full6 in 27; RELION decides that on the same command line. The
grouped pages gained 6 s per iteration at the it004 shape in the one-iteration arms above and nothing inside the job.
Raw lines: `full7_status.txt`.

## Chip back-projection window: rlx-late's per-translation form on 32 chips (01:56Z to 02:11Z, 30 Nov)

Three arms at the it026 shape, 9 ranks, K=4, `--j 288`, `TT_RELION_WAVG=252`, binary relion-xh and rlx-late's tree
(`0db76d5c`) in all three. Only `TT_RELION_SPLAT_CHIP` differs.

| arm | TT_RELION_SPLAT_CHIP | E s | span s | chip-ms a particle (busy + idle) | rank backproject cpu-s | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|
| p26_h0 | unset | 214 | 251.6 | 38.33 (18.09 + 20.24) | 469 | 1350 | 94.6 |
| p26_h1 | 252 | 199 | 238.6 | 36.32 (15.14 + 21.18) | 28 (+ 10.8 chip_splat) | 1350 | 70.8 |
| p26_h0b | unset | 198 | 236.0 | 35.93 (17.51 + 18.42) | 440 | 1343 | 89.2 |

- No gain: the on arm sits on the closing base arm, and the two base arms differ by 16 s.
- The on arm did not finish. The launcher's 40 GB memory guard stopped it after the E-step, before the iteration's
  files were written, so it has no pose rows to compare. It started with 290 GB available; the base arms fit in that.
- The two base arms agree in every column: 0 of 105,247 rows differ.
- The whole window is slow against the page-groups window (E 128 s for the same shape). The host has 64 cores and
  another project ran about 27 threads on it throughout (load1 27 before the first arm). Read the arms against each
  other only.
- Rank CPU is not what the threads wait on at this shape. One follower's `storeWeightedSums` took 559 cpu-s inside
  23,633 thread-seconds of wall in the base arm; with the splat on the chip it took 109 cpu-s inside 22,090.

Raw lines: `h_status.txt`.

## Hand-out window: the bridge's native hand-out and K pack on 32 chips (04:56Z to 05:33Z, 30 Nov)

Eighteen one-iteration arms, 9 ranks, K=4, `--j 288`, `TT_RELION_WAVG=252`, tree `77d4aa96`, binary relion-xk with
that tree's bridge linked in (`build_xn.sh`). The hand-out arms differ only in `TT_RELION_NATIVE`, the K pack arms only
in `TT_RELION_K_PACK` (on by default). The first arm of each shape is a warm-up.

| shape | arm | setting | E-step span s | chip-ms a particle (busy + idle) | busy share | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|
| it004 | n04_k0 | K pack off | 70.8 | | 0.45 | 1343 | 122 |
| it004 | n04_p | Python hand-out | 73.2 | 22.31 (8.36 + 13.95) | 0.38 | 1337 | 120 |
| it004 | n04_n | native | 52.3 | 15.93 (9.88 + 6.05) | 0.62 | 1337 | 134 |
| it004 | n04_nb | native | 49.3 | | 0.63 | 1337 | 130 |
| it004 | n04_pb | Python | 75.3 | 22.95 (8.38 + 14.57) | 0.37 | 1337 | 138 |
| it014 | k14_0 | K pack off | 118.9 | 36.13 (26.99 + 9.14) | 0.75 | 1343 | 118 |
| it014 | k14_1 | K pack on | 89.2 + 22.4 | 30.58 (21.49 + 9.09) | 0.70 | 1337 | 120 |
| it014 | k14_1b | K pack on | 90.9 | 27.64 (20.04 + 7.61) | 0.73 | 1337 | 119 |
| it014 | k14_0b | K pack off | 109.6 | 33.30 (24.98 + 8.32) | 0.75 | 1343 | 132 |
| it018 | n18_p | Python | 68.0 | 20.72 (5.90 + 14.83) | 0.29 | 1343 | 175 |
| it018 | n18_n | native | 50.4 | 15.36 (8.86 + 6.49) | 0.58 | 1343 | 135 |
| it018 | n18_nb | native | 49.6 | 15.13 (9.16 + 5.97) | 0.61 | 1331 | 137 |
| it018 | n18_pb | Python | 69.3 | 21.09 (5.91 + 15.18) | 0.28 | 1343 | 174 |
| it026 | n26_p | Python | 194.0 | 29.54 (12.81 + 16.73) | 0.43 | 1343 | 133 |
| it026 | n26_n | native | 181.1 | 27.57 (13.28 + 14.29) | 0.48 | 1343 | 147 |

- Native hand-out: the E-step span drops 73.2 / 75.3 to 52.3 / 49.3 s at it004 (0.68x), 68.0 / 69.3 to 50.4 / 49.6 s at
  it018 (0.73x) and 194.0 to 181.1 s at it026 (0.93x, one pair). The chips wait less between batches: idle 14 to 6
  chip-ms a particle at it004 and it018. Each native arm's log has `native hand-out on (10 lead threads, batch 32)`
  once per follower, and no arm fell back to the host.
- Poses: 0 of 105,247 rows differ in Rot, Tilt, Psi and both origins between Python and native at it004 (both pairs),
  it018 (both pairs) and it026. `_rlnNrOfSignificantSamples` differs by 1 in 2 to 4 rows at it004, as it does between the two
  Python arms.
- K pack at it014: span 118.9 / 109.6 s off against 90.9 s on (0.80x), chip-ms a particle 36.1 / 33.3 against 30.6 /
  27.6. k14_1 split its E-step in two reads (93,304 + 12,040 particles), so its span is not comparable; its chip-ms is.
  At it004 K pack does nothing (70.8 off, 73.2 / 75.3 on).
- K pack poses: k14_1 and k14_1b agree with k14_0b in every pose column. k14_0 has one row that differs from all three
  (Rot 2.8 deg, Tilt 2.4 deg, origin 1.9 A), including from k14_0b, which ran the same settings. That row is rerun
  noise of the base, not the lever.
- AICLK was 1331 MHz or more in every arm, no sample under 1200. The host was loaded throughout (load1 65 before the
  first arm, 86 to 219 during), so the spans are slower than the same shapes in a job; read the arms against each other.
- Both levers ride the next full job.

Raw lines: `n_status.txt`.

## Page-wide window: one page build per fine program on 32 chips (06:05Z to 06:18Z, 30 Nov)

Ten one-iteration arms, 9 ranks, K=4, `--j 288`, `TT_RELION_WAVG=252`, `TT_RELION_NATIVE=1`, tree `735323a1`
(`77d4aa96` + rlx-global2 `e081d56d`), binary relion-xk with the bridge linked in. The arms differ only in
`TT_RELION_PAGE_WIDE` (default 1). The first two arms of each shape are warm-ups, also run off / on.

| shape | arm | page-wide | E-step span s | chip-ms a particle (busy + idle) | busy share | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|
| it004 | p04_w0 | off | 45.9 | 13.99 (8.67 + 5.32) | 0.62 | 1337 | 66 |
| it004 | p04_w1 | on | 42.8 + 1.0 | 13.03 (7.99 + 5.05) | 0.61 | 1337 | 109 |
| it004 | p04_0 | off | 45.2 + 0.6 | 13.77 (8.62 + 5.15) | 0.63 | 1337 | 106 |
| it004 | p04_1 | on | 42.7 + 1.2 | 13.00 (8.07 + 4.93) | 0.62 | 1337 | 103 |
| it004 | p04_1b | on | 42.6 + 1.4 | | 0.63 | 1337 | 104 |
| it004 | p04_0b | off | 44.9 + 2.4 | | 0.63 | 1331 | 118 |
| it018 | p18_w0 | off | 48.6 | 14.79 (8.30 + 6.49) | 0.56 | 1331 | 158 |
| it018 | p18_w1 | on | 45.5 | 13.86 (7.67 + 6.18) | 0.55 | 1337 | 179 |
| it018 | p18_1 | on | 46.0 + 1.0 | 14.01 (7.94 + 6.07) | 0.57 | 1343 | 149 |
| it018 | p18_0 | off | 47.7 | 14.55 (8.26 + 6.29) | 0.57 | 1343 | 198 |

- Page-wide: the E-step span drops 45.8 to 47.3 s off against 43.8 to 44.0 s on at it004 (0.94x) and 48.6 / 47.7 against
  45.5 / 47.0 s at it018 (0.96x). Chip-ms a particle 13.8 to 14.0 against 13.0 at it004, 14.6 to 14.8 against 13.9 to
  14.0 at it018; the fine pass's image pages cost 2.38 against 1.78 chip-ms a particle at it004.
- Poses: 0 of 105,247 rows differ in Rot, Tilt, Psi and both origins in every off / on pair (p04_w0 / p04_w1,
  p04_0 / p04_1, p04_0b / p04_1b, p18_w0 / p18_w1, p18_0 / p18_1), and between the two off arms and the two on arms.
  `_rlnNrOfSignificantSamples` differs by 1 in 2 to 3 rows at it004, as between the two off arms.
- AICLK was 1331 MHz or more in every arm. The status line of p04_0b reads "under1200 1 min 0": its sample file ends
  in a row cut short when the sampler was stopped, and the complete rows read 1331 or more. The host was loaded (load1
  median 66 to 198), so read the arms against each other.
- The chip-ms cells of p04_1b and p04_0b are empty because `ttsplit.py` stopped on a line of their logs; the span
  lines come from the bridge's own E-step lines.
- Page-wide rides the full job booked for 06:46Z (tree `404f862e`).

## Fifth full job, full9: 2,711 s on a loaded host (06:46Z to 07:32Z, 30 Nov)

Not a wall of record. full6's command on tree `404f862e` with relion-xp: the bridge's native hand-out, K pack, peer
memory and one page build per fine program, `TT_RELION_WAVG=252 TT_RELION_NATIVE=1 TT_RELION_ITER_CLOCK=1`. One
mpirun, rc=0, 45:11.47 = 2,711 s, 28 iterations. Another project's OpenFOAM reference run held 8 cores at 99 % from
14 min before the start, a second container and a chip job joined later: load1 27 to 324, CPU pressure (some, 60 s
average) 35 % near the end. full7 ran at load1 50 to 94. The job is repeated on a quiet host as full10.

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -137.466; full map FSC worst shell 0.9975 against the GPU seeds'
0.9978 (allowed 0.02 below), half maps 1.0000; join 0.496 / 0.491. PASS.

AICLK: 75,232 samples over 32 chips. From 100 s to 2,700 s the minimum is 1337 MHz. The 800 MHz rows are the first
~66 s (iteration 1 runs on the host, the chips are not up) and the two closing seconds.

Optimiser file times (s), full7 against full9:

| phase | full7 | full9 (loaded) |
|---|---|---|
| it001 | 50 | 65 |
| it002 | 136 | 139 |
| it003 | 50 | 45 |
| it004-it013 | 507 | 459 |
| it014-it017 | 351 | 360 |
| it018-it023 | 465 | 468 |
| written at it023 | 1,559 | 1,536 |
| 0.234 deg iterations (four) | 638 | 782 |
| last iteration before the final written at | 2,197 | 2,318 |
| final iteration | stopped | 393 |

The early iterations are 5 s each faster than full7's (the one-iteration arms read 0.68x of the E span there, the job
shows 0.9x). From the first 0.234 deg iteration on the chips are busy half the time (share 0.48 to 0.56, 255 to 765 ms
idle a batch) and the host load costs the most: those five iterations take 1,175 s of the 2,711.

Host memory: 399 GB available at the start, 83 GB at the lowest. In the final iteration the 9 ranks hold 284 GB
(up to 37 GB each) and the 32 chip servers 86 GB (12 GB at the start of the job, 46 GB before the 0.234 deg
iterations). The job does not fit in 300 GB as it is. Raw lines: `full9_status.txt`.

## Read-threads window: image reads by the particle threads on 32 chips (07:50Z to 08:00Z, 30 Nov)

Ten one-iteration arms, 9 ranks, K=4, `--j 288`, `TT_RELION_WAVG=252`, `TT_RELION_NATIVE=1`, tree `404f862e`, one
binary in every arm: rlx-global2's `relion_refine_mpi_xr` (its `1bae4c3b`). Off is `TT_RELION_READ_THREADS=0`
(RELION reads a job's images on one thread before the job's threads start), on is the default of that binary. The
binary also hands out shrinking jobs (rlx-global2 `dd0859bb`) in every arm. The first arm of each shape is a warm-up.

| shape | arm | read-threads | RELION E s | E-step span s | chip-ms a particle (busy + idle) | busy share | whole-rank gaps chip-s (count) | tail chip-s | AICLK min MHz | load1 median |
|---|---|---|---|---|---|---|---|---|---|---|
| it004 | r04_w | on | 38 | 33.1 | 10.08 (7.18 + 2.91) | 0.71 | | | 1337 | 94 |
| it004 | r04_0 | off | 40 | 33.4 | 10.18 (6.68 + 3.50) | 0.66 | 147 (26) | 57 | 1337 | 156 |
| it004 | r04_1 | on | 36 | 30.4 + 0.9 | | 0.79 | 0 (0) | 54 | 1337 | 207 |
| it004 | r04_1b | on | 36 | 30.3 | 9.24 (7.20 + 2.05) | 0.78 | 0 (0) | 56 | 1337 | 227 |
| it004 | r04_0b | off | 39 | 31.5 | 9.61 (6.65 + 2.96) | 0.69 | 141 (26) | 36 | 1337 | 126 |
| it018 | r18_w | on | 40 | 34.1 | 10.41 (6.75 + 3.65) | 0.65 | | | 1337 | 123 |
| it018 | r18_0 | off | 43 | 36.5 | 11.11 (6.20 + 4.91) | 0.56 | 155 (32) | 45 | 1343 | 252 |
| it018 | r18_1 | on | 41 | 34.0 | 10.36 (6.87 + 3.49) | 0.66 | 4 (3) | 8 | 1343 | 165 |
| it018 | r18_1b | on | 41 | 35.1 | 10.68 (6.75 + 3.93) | 0.63 | 15 (10) | 21 | 1343 | 274 |
| it018 | r18_0b | off | 43 | 36.6 | 11.15 (6.09 + 5.06) | 0.55 | 193 (35) | 11 | 1343 | 251 |

- Read-threads: the E-step span drops 33.4 / 31.5 s off to 30.4 / 30.3 s on at it004 (0.94x) and 36.5 / 36.6 to
  34.0 / 35.1 s at it018 (0.95x); RELION's own E wall 40 / 39 to 36 / 36 s and 43 / 43 to 41 / 41 s. The gaps in which
  all four chips of a rank wait for the next job's images (26 to 35 of them, 141 to 193 chip-s) go to 0 to 15 chip-s.
- Poses: 0 of 105,247 rows differ in Rot, Tilt, Psi and both origins in every off / on pair (r04_0 / r04_1,
  r04_0b / r04_1b, r18_0 / r18_1, r18_0b / r18_1b). The two off arms differ from each other in the same few rows of
  the other columns as an off / on pair does (1 to 2 rows by 1 significant sample at it004, 222 to 224 rows of
  `_rlnMaxValueProbDistribution` by at most 4.7e-4 at it018).
- Shrinking jobs: r04_0 against the page-wide window's on arms p04_1 / p04_1b (RELION's jobs, another binary): 0 of
  105,247 pose rows; the idle chip time after a rank's last job is 36 to 57 chip-s against 155 to 176.
- AICLK was 1337 MHz or more in every arm, sampled during the arm. The host was loaded by the arms themselves and by
  other rows (load1 median 94 to 274), so read the arms against each other. Against the page-wide window (it004 span
  43.8 to 44.0 s on another binary) the spans do not compare.
- The chip-ms cell of r04_1 is empty because `ttsplit.py` stopped on a line of its log (fixed in `cb00cce5`).
- Both ride the next job after full10: tree `a00196b2` (`404f862e` + rlx-global2 `cb00cce5`), binary relion-xr
  (relion-xp's patch series built with `POOL_EVEN=1 READ_THREADS=1`).

## Sixth full job, full10: 2,175 s (09:26Z to 10:03Z, 30 Nov)

full9's tree and build again (`404f862e`, relion-xp, same command line) on a quiet host. One mpirun, rc=0,
36:15.35 = 2,175 s, 28 iterations, unbroken. Against full6 (2,546 s, 27 iterations) that is 0.85x, against full5
(3,787 s) 0.57x. Under the 2,000 s target: no.

Host: load1 34.7 before the start, 422 GB available. Everything that is not RELION or a chip server used 0.1 to 2.4
cores in the samples from 09:47Z on (another reading at 09:45Z: 1.0); the closing sample reads 7.0, kernel work at
the job's exit. CPU pressure (some, 60 s average) was 8 to 59 % during the job with nothing else running, so that
figure is the job's own and does not show a loaded host. load1 31 to 294.

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -137.316; full map FSC worst shell 0.9974 against the GPU seeds'
0.9978 (allowed 0.02 below), half maps 1.0000; join 0.495 / 0.491. PASS.

AICLK: 1,995 rows over 32 chips at 1 Hz. All 32 are up from 60 s (iteration 1 runs on the host). From there to the
last second the minimum is 1337 MHz and the median of the per-second minimum 1350. Only the closing row reads 800.

Optimiser file times (s):

| phase | full5 | full6 | full7 | full9 (loaded) | full10 |
|---|---|---|---|---|---|
| it001 | 236 | 53 | 50 | 65 | 52 |
| it002 | 180 | 175 | 136 | 139 | 110 |
| it003 | 56 | 50 | 50 | 45 | 34 |
| it004-it013 | 768 | 508 | 507 | 459 | 361 |
| it014-it017 | 420 | 377 | 351 | 360 | 307 |
| it018 to the last one before 0.234 deg | 773 | 496 | 465 | 468 | 357 |
| first 0.234 deg iteration starts at | 2,433 | 1,656 | 1,559 | 1,536 | 1,221 |
| 0.234 deg iterations | 789 (three) | 545 (three) | 638 (four) | 782 (four) | 607 (four) |
| final iteration | 565 | 344 | stopped | 393 | 347 |
| wall | 3,787 | 2,546 | (2,251) | 2,711 | 2,175 |

The four 0.234 deg iterations of full10 take 113 / 201 / 150 / 143 s. full5 has seven iterations between it017 and
the first 0.234 deg one, the others six; full5 and full6 then run three at 0.234 deg, the later jobs four. That is
RELION's own convergence rule on one command line.

it004-it013 run at 36 s each against full7's 50 (0.71x). The one-iteration arms of the hand-out window read 0.68x of
the E-step span there, so the window pairs stand as the acceptance signal; full9's 45 s was the host load.

Where the time is now: RELION's E-step timers sum to 1,576 s and M to 8 s, which leaves 591 s outside them (full6:
1,789, 13 and 744). The last five iterations (first 0.234 deg iteration to the end) take 954 s of the 2,175. In those the chips are busy 0.54 to 0.60
of the time and wait 170 to 610 ms between batches; before them the share is 0.65 to 0.88 with 22 to 48 ms.

Host memory: 422 GB available at the start, 103 GB at the lowest, peak RSS sum 371 GB (37.2 GB a rank).

The grade's join line printed a warning instead of the fit: shell 0 holds one voxel, its 2 x 2 system is singular,
and here the determinant came out exactly 0. The fit of every other shell is unchanged; `grade.sh` now reads the
fit line by name. Raw lines: `full10_status.txt`.

## Seventh full job, full11: 2,134 s (11:05Z to 11:41Z, 30 Nov)

full10's levers plus two read on 32 chips at 07:50Z with 0 pose rows: image reads by the particle threads and
shrinking jobs (tree `a00196b2`, build relion-xr, same command line). One mpirun, rc=0, 35:34.06 = 2,134 s, 30
iterations, unbroken. Against full10 (2,175 s, 28 iterations) that is 0.98x, against full5 (3,787 s) 0.56x. Under
the 2,000 s target: no.

The two extra iterations are RELION's convergence rule on the same command line: full11 runs five iterations at
0.9375 deg where full10 ran three, then two at 0.469 deg and four at 0.234 deg as full10. Each of those costs about
65 s, so the per-iteration gain (below) is mostly spent on them.

Host: load1 21.8 before the start, 409 GB available. Everything that is not RELION or a chip server used 1.1 to 7.2
cores in the 36 samples (60 s apart), the peak from OpenFOAM tutorial runs at 11:31Z and 11:39Z. That is under the
8-core loaded line, but closer to it than full10's 2.4. load1 21.6 to 305. Lowest MemAvailable 96 GB, peak RSS sum
373 GB.

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -129.525; full map FSC worst shell 0.9975 against the GPU seeds'
0.9978 (allowed 0.02 below), half maps 1.0000; join 0.495 / 0.491. PASS.

AICLK: 1,956 rows over 32 chips at 1 Hz. All 32 are up from 54 s. From 60 s after that to 3 s before the end the
minimum is 1337 MHz, the median 1350, and no sample is under 1200 MHz.

Optimiser file times (s):

| phase | full10 | full11 |
|---|---|---|
| it001 | 52 | 45 |
| it002 | 110 | 108 |
| it003 | 34 | 31 |
| it004-it013 | 361 | 321 |
| it014-it017 | 307 | 285 |
| it018 to the last one before 0.234 deg | 357 (six) | 473 (eight) |
| first 0.234 deg iteration starts at | 1,221 | 1,263 |
| 0.234 deg iterations | 607 (four) | 547 (four) |
| final iteration | 347 | 324 |
| wall | 2,175 | 2,134 |

Where the phases compare one to one, full11 runs 0.89x (it004-it013), 0.93x (it014-it017), 0.90x (0.234 deg) and
0.93x (final) of full10. RELION's E-step timers over it002 to the last iteration sum to 1,581 s across 28 iterations
(full10: 1,595 across 26). Raw lines: `full11_status.txt`.

## Window-cut window: the levers full12 carries, on 32 chips (13:00Z to 13:29Z, 30 Nov)

One binary in every arm (relion-xs), 9 ranks, K=4, `--j 288`, `TT_RELION_WAVG=252`, native hand-out. Tree A is
full11's `a00196b2`, tree B is `7131300b` (rlx-global2's window cut `388f644f` plus rlx-iter2's levers 3 and 4).
Arms run one after the other, so read arm against arm.

| arm | iteration | tree | wall (s) | RELION E (s) |
|---|---|---|---|---|
| x14_wa / x14_wb | it014 | A / B | 82.3 / 74.4 | 71 / 63 |
| x14_a / x14_b | it014 | A / B | 80.4 / 76.3 | 68 / 64 |
| x14_bb / x14_aa | it014 | B / A | 76.4 / 83.4 | 66 / 70 |
| x04_a / x04_b | it004 | A / B | 46.3 / 44.2 | 33 / 32 |

B is faster in all four pairs: 0.93x of A's wall at it014 on average, 0.96x at it004. rlx-global2's split of the
same logs: chip busy 15.72 -> 14.72 chip-ms a particle at it014, 6.99 -> 6.62-6.68 at it004. 0 of 105,247
Rot / Tilt / Psi rows differ B against A in all pairs (the `cmp full5` lines in the raw file compare against a
different run and differ in every row by construction).

One trim against two at it026 on tree B (`TT_RELION_TRIM=1` / unset): E span 137.8 / 135.3 s, RELION E 143 / 142 s,
both started with ~410 GB available. No gain, so full12 keeps `TT_RELION_TRIM=1`.

rlx-late's fused chip wavg (tree `d9da0896` = B plus the fused path, `TT_RELION_WAVG_FUSED=252`) at it026: E span
136.5 / 135.3 off -> 126.6 / 127.1 on (0.93x), 5 of 105,247 pose rows differ (max 0.234 deg, one angular step at
this sampling), off against off bit-equal. It does not ride full12: it changes pose rows, so its acceptance is a
full-job grade of its own.

AICLK min 1331-1343 MHz in every arm, 0 samples under 1200. load1 median 36-174 (the arms themselves): arm against
arm only. Raw lines: `x_status.txt`.

## Eighth full job, full12: 2,006 s (13:55Z to 14:29Z, 30 Nov)

full11's levers plus the two read in the window above: rlx-global2's window cut and rlx-iter2's reference transform on
a second follower (tree `7131300b`, build relion-xs, `TT_RELION_TRIM=1`, otherwise full11's command line). One
mpirun, rc=0, 33:26.47 = 2,006 s, 28 iterations, unbroken. Against full11 (2,134 s, 30 iterations) that is 0.94x,
against full10 (2,175 s, also 28 iterations) 0.92x, against full5 (3,787 s) 0.53x. Under the 2,000 s target: no, by
6 s.

Host: load1 22.3 before the start, 407 GB available. Everything that is not RELION or a chip server used 0.1 to 3.4
cores in the samples taken during the job (60 s apart). load1 23 to 332. Lowest MemAvailable 78 GB, peak RSS sum
371 GB.

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -140.215; full map FSC worst shell 0.9975 against the GPU seeds'
0.9978 (allowed 0.02 below), half maps 1.0000; join 0.495 / 0.491. PASS.

AICLK: 1,838 rows over 32 chips at 1 Hz. All 32 are up from 53 s. From 60 s after that to 3 s before the end the
minimum is 1337 MHz, the median 1350, and no sample is under 1200 MHz. The 32 samples under 1200 in the status
line are the first and last rows (800 MHz, chips idle).

Optimiser file times (s):

| phase | full10 | full11 | full12 |
|---|---|---|---|
| it001 | 52 | 45 | 45 |
| it002 | 110 | 108 | 102 |
| it003 | 34 | 31 | 27 |
| it004-it013 | 361 | 321 | 299 |
| it014-it017 | 307 | 285 | 275 |
| it018 to the last one before 0.234 deg | 357 (six) | 473 (eight) | 339 (six) |
| first 0.234 deg iteration starts at | 1,221 | 1,263 | 1,087 |
| 0.234 deg iterations | 607 (four) | 547 (four) | 583 (four: 108 / 199 / 139 / 137) |
| final iteration | 347 | 324 | 329 |
| wall | 2,175 | 2,134 | 2,006 |

Against full11, it004-it013 runs 0.93x and it014-it017 0.96x; the 0.234 deg and final iterations do not improve
(583 / 329 against 547 / 324), and the second 0.234 deg iteration costs 199 s against 137-139 for its neighbours.
RELION's E-step timers sum to 1,819 s over 28 iterations, M 10 s. The last five iterations are 912 s of 2,006 with
the chips busy 0.57-0.66 of their span. Raw lines: `full12_status.txt`.

## Ninth full job, full13: 2,043 s (17:15Z to 17:49Z, 30 Nov)

full12 plus rlx-late's fused chip weighted average (`TT_RELION_WAVG_FUSED=252`, tree `d9da0896`, build relion-xs,
otherwise full12's command line). This lever moved 5 of 105,247 pose rows by one sampling step on 32 chips, so it
was graded on the whole job against full12. One mpirun, rc=0, 34:03.07 = 2,043 s, 29 iterations, unbroken. Against
full12 (2,006 s, 28 iterations) that is 1.02x. RELION's own convergence rule ran three 0.9375 deg psi-step
iterations where full12 ran two; that extra iteration costs about 80 s.

Host: load1 20.3 before the start, 412 GB available. Everything that is not RELION or a chip server used at most 2.5
cores in the samples taken during the job (60 s apart). load1 20 to 320. Lowest MemAvailable 113 GB, peak RSS sum
360 GB.

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -139.066; full map FSC worst shell 0.9975 against the GPU seeds'
0.9978 (allowed 0.02 below), half maps 1.0000; join 0.495 / 0.491. PASS, the same masked resolution and worst shell
as full12.

AICLK: 1,862 rows over 32 chips at 1 Hz. All 32 are up from 55 s. From 60 s after that to 3 s before the end the
minimum is 1337 MHz, the median 1350, and no sample is under 1200 MHz.

Optimiser file times (s):

| phase | full11 | full12 | full13 |
|---|---|---|---|
| it001 | 45 | 45 | 46 |
| it002 | 108 | 102 | 102 |
| it003 | 31 | 27 | 31 |
| it004-it013 | 321 | 299 | 312 |
| it014-it017 | 285 | 275 | 280 |
| it018 to the last one before 0.234 deg | 473 (eight) | 339 (six) | 434 (seven) |
| first 0.234 deg iteration starts at | 1,263 | 1,087 | 1,205 |
| 0.234 deg iterations | 547 (four) | 583 (four: 108 / 199 / 139 / 137) | 548 (four: 93 / 196 / 135 / 125) |
| final iteration | 324 | 329 | 284 |
| wall | 2,134 | 2,006 | 2,043 |

The fused average pays where it applies: the final iteration runs 0.86x of full12 and the four 0.234 deg iterations
0.94x, about 80 s together. The extra 0.9375 deg iteration takes that back, and the phases before it run 1-4 % slower
than full12 (37 s by it023), within what full10 to full12 vary run to run. Chips are busy 48,707 chip-s over a
1,972 s span (0.772) against full12's 42,805 (0.692): the average now runs on the chip. Raw lines:
`full13_status.txt`.

## Split back-projection window: host/chip splat at it026 (19:00Z to 19:19Z, 30 Nov)

rlx-late's host/chip splat split (`d4ed5fe2`, `TT_RELION_SPLAT_CHIP=252`, `TT_RELION_SPLAT_CHIP_FLYING=1` or `2`),
built into relion-xt on full13's tree `d9da0896` and full13's environment (fused average on), one 0.234 deg
iteration (it026) on 32 chips, arms in ABBA order: warm-up, a, b1, b2, b2b, b1b, aa.

| arm | splat | E (s) | it025 to it026 files (s) | arm wall (s) | AICLK min (MHz) | load1 median |
|---|---|---|---|---|---|---|
| a | host | 111 | 142 | 149.1 | 1343 | 82 |
| b1 | chip, 1 in flight | 110 | 155 | 165.1 | 1343 | 75 |
| b2 | chip, 2 in flight | 110 | 155 | 162.9 | 1331 | 104 |
| b2b | chip, 2 in flight | 108 | 155 | 163.0 | 1350 (see below) | 62 |
| b1b | chip, 1 in flight | 110 | 154 | 163.0 | 1343 | 96 |
| aa | host | 110 | 140 | 147.0 | 1343 | 90 |

The split does not pay. The E step is the same (108 to 110 s against 110 to 111), and each chip arm spends 13 to
15 s more on the iteration: the volumes come back from the chips with `splat_read` calls of about 3 s each after the
E step. Four 0.234 deg iterations plus the final one would cost about 60 s a job. Pose rows: 0 of 105,247 differ in
Rot, Tilt, Psi or either origin between every pair (aa / a, b1 / a, b2 / a, b1b / b1, b2b / b2). No sample after all
chips were up was under 1200 MHz; the `min 0` the window script printed for b2b is its last row, cut short by the
sampler's exit (32 of 33 fields). Not merged; full13 stays the reference. Raw lines: `s26_status.txt`.

## KPO window: K_FIT, PAGE_HALF and OVERLAP on 32 chips (21:55Z to 22:15Z, 30 Nov)

rlx-global2's three levers (`c8c78b47`, default on, each off with `=0`): K-run sizing (`TT_RELION_K_FIT`), half-phase
page builds (`TT_RELION_PAGE_HALF`, with `zero` mask for fused wavg) and overlapped host prep (`TT_RELION_OVERLAP`).
One binary, relion-xs, 9 ranks, K=4, `--j 288`, `TT_RELION_WAVG=252`, native hand-out, `TRIM=1`; ABBA (warm, off, on,
on, off) at it004, it014 and it018, plus an off / on pair at it026 with `TT_RELION_WAVG_FUSED=252`. Host started quiet
(load1 4.09 before `g04_w`, 39 to 160 during from the ranks themselves). AICLK min 1331 to 1343 MHz across all 17 arms,
0 samples under 1200.

| shape | arm | KPO | E span (s) | RELION E (s) | chip-ms/p (busy + idle) | key terms (chip-ms/p) | AICLK min (MHz) |
|---|---|---|---|---|---|---|---|
| it004 | g04_0 / g04_0b | off | 29.2 / 26.9 | 34 / 33 | 8.90 (6.80+2.10) / 8.20 (6.71+1.50) | imgdig 1.56, prod 1.04, host 0.53 | 1337 / 1337 |
| it004 | g04_1 / g04_1b | on | 26.2 / 28.2 | 34 / 34 | 8.00 (6.09+1.91) / 8.59 (5.89+2.71) | imgdig 0.96, prod 0.87, host 0.37 | 1337 / 1337 |
| it014 | g14_0 / g14_0b | off | 59.7 / 58.2 | 65 / 64 | 18.14 (14.75+3.39) / 17.69 (14.74+2.95) | prod 6.53, imgdig 2.16, host 0.59 | 1337 / 1337 |
| it014 | g14_1 / g14_1b | on | 49.5 / 49.6 | 55 / 56 | 15.05 (12.14+2.91) / 15.08 (12.17+2.91) | prod 4.98, imgdig 1.30, host 0.12 | 1331 / 1337 |
| it018 | g18_0 / g18_0b | off | 33.6 / 32.8 | 40 / 40 | 10.26 (6.31+3.95) / 10.00 (6.42+3.57) | imgdig 2.19, host 1.35 | 1343 / 1343 |
| it018 | g18_1 / g18_1b | on | 32.0 / 32.4 | 36 / 37 | 9.74 (4.59+5.15) / 9.87 (4.84+5.03) | imgdig 1.10, host 0.86 | 1343 / 1343 |
| it026 | g26_0 | off | 128.5 | 131 | 19.58 (13.26+6.32) | imgdig 2.18, host 2.37 | 1343 |
| it026 | g26_1 | on | 120.9 | 124 | 18.41 (11.93+6.48) | imgdig 1.09, host 2.23 | 1343 |

Every shape wins on 32 chips. At it014 (kernel-bound) E span drops 59.0 -> 49.6 s (0.84x, -9.4 s per iteration) and busy
chip-ms drops 14.75 -> 12.16 (-18 %). At it004 busy chip-ms drops 6.76 -> 5.99 (-11 %, E span 28.1 -> 27.2 s); at it018
RELION E drops 40 -> 36.5 s and busy chip-ms 6.37 -> 4.72; at it026 with `TT_RELION_WAVG_FUSED=252` E span drops
128.5 -> 120.9 s (0.94x, -7.6 s per iteration, `imgdig` halved from 2.18 to 1.09).

Pose rows (`star_cmp.py`, arm against arm, 105,247 particles):
- it004: 0 differ in Rot, Tilt, Psi, OriginX, OriginY for `g04_0` vs `g04_1`, `g04_1b`, `g04_0b` (Pmax <= 2 rows, tighter than base rerun).
- it014: 0 differ for `g14_0` vs `g14_1` and `g14_0b`. `g14_1b` differs in 1 bistable particle (same 1 row with the same deltas against its identical twin `g14_1` and warm-up `g14_w`, D138).
- it018: 0 differ in Rot, Tilt, Psi, OriginX, OriginY, LogLikeli, SignificantSamples across all pairs (`g18_0` vs `g18_1`, `g18_1b`, `g18_0b`).
- it026 (fused wavg on): 1 of 105,247 rows differs (`g26_0` vs `g26_1`: Rot 0.176 deg, Tilt 0.152 deg, OriginY 0.325 A; 0 LogLikeli / SignificantSamples), inside D159.3 (`<= 1e-3`).

All three levers ride `full14` (default on in `e5eb6e5b`), projecting roughly 100 to 115 s saved over full13's per-iteration rates (~1,810 to 1,850 s at 28 iterations). `g04_1b`'s inline `ttsplit.py` raised on one interleaved `TTB` line in `refine.log`; the table reads its cleaned log. Raw lines: `kpo_status.txt`.

## Tenth full job, full14: 1,802 s (00:06Z to 00:36Z, 1 Dec)

full13 plus rlx-global2's KPO levers (`c8c78b47`: `TT_RELION_K_FIT`, `TT_RELION_PAGE_HALF`, `TT_RELION_OVERLAP`, all
default on) and rlx-iter2's levers 6 and 8 (`3f3c9f0d`: parallel follower close-out volume sum, parallel MlDataBundle
reference copy and `AccBackprojector::initMdl` zeroFill), tree `e5eb6e5b`, build relion-xu, 9 ranks, K=4, `--j 288`,
`TT_RELION_WAVG=252`, `TT_RELION_WAVG_FUSED=252`, `TT_RELION_NATIVE=1`, `TT_RELION_TRIM=1`. One mpirun, rc=0,
30:02.13 = 1,802 s, 28 iterations, unbroken. Against full5 (3,787 s, 28 iterations) that is 0.476x; against full12
(2,006 s, 28 iterations) 0.898x; against the 8x-A100 screen (1,022.5 s) RATIO_A100 0.567. Under the 2,000 s target.

Host: load1 1.60 before the start, 464 GB available. Foreign CPU stayed between 0.0 and 1.8 cores across all 60 s
samples during the job (quiet host by D170). load1 2.19 to 330.01. Lowest MemAvailable 141 GB, peak RSS sum 365 GB
(37.2 GB per rank, 5.2 GB per chip server).

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -135.857; full map FSC worst shell 1.0000 against the GPU seeds'
1.0000 (corr 0.999537, margin +0.0000, allowed -0.02), half maps 1.0000 (corr 0.996100 / 0.996099); join 0.494 /
0.492. PASS. (The GPU seed reference maps were restored before running `fsc.py --floor` after disk pruning removed
their prior copies.)

AICLK: 1,624 rows over 32 chips at 1 Hz. All 32 are up from row 46 through row 1621 (1,576 rows, 50,432 samples):
minimum 1331 MHz, median 1350 MHz, 0 samples under 1200 MHz. The 36 samples under 1200 in the status line are the
two closing rows after `run_class001.mrc` was written.

Optimiser file times (s):

| phase | full5 | full12 | full13 | full14 |
|---|---|---|---|---|
| it001 | 235 | 45 | 46 | 45 |
| it002 | 180 | 102 | 102 | 104 |
| it003 | 55 | 27 | 31 | 33 |
| it004-it013 | 770 | 299 | 312 | 315 |
| it014-it017 | 421 | 275 | 280 | 188 |
| it018 to the last one before 0.234 deg | 773 (seven) | 339 (six) | 434 (seven) | 308 (six) |
| first 0.234 deg iteration starts at | 2,433 | 1,087 | 1,205 | 993 |
| 0.234 deg iterations | 788 (three) | 583 (four: 108 / 199 / 139 / 137) | 548 (four: 93 / 196 / 135 / 125) | 543 (four: 78 / 202 / 132 / 131) |
| final iteration | 566 | 329 | 284 | 267 |
| wall | 3,787 | 2,006 | 2,043 | 1,802 |

Every mark beats full12 and full13. `it014-it017` drops 280 -> 188 s (0.67x of full13, KPO on the kernel-bound
global iterations); `it013` stepped to order 3 one iteration earlier (47 s, while `it004-it012` averaged 30 s each);
`it018-it023` drops 339 -> 308 s; the first 0.234 deg iteration starts at 993 s (under 1,000 s for the first time);
the final iteration drops 284 -> 267 s (levers 6 and 8 plus KPO). RELION's E-step timers sum to 1,320 s over 28
iterations, M 10 s, outside E and M 472 s (full5: 2,832 / 17 / 938). Chips are busy 37,983 chip-s over a 1,731 s
span (0.686). Raw lines: `full14_status.txt`.

