# Full-job integration, fourth wave (rlx-full4)

Branch `wk/rlx-full4` off `wk/rlx-full3` (`089a3b98`). 105,247-particle EMPIAR-10028 3D auto-refine on 32 Blackhole
chips (9 MPI ranks, K=4 chips per rank, `--j 288`, `--pool 12`).

## Pre-job 32-chip ABBA15 (04:10Z to 04:36Z, 1 Dec)

`full14` base (`e5eb6e5b`, `relion-xu`, `WAVG=252`, `TRIM=1`) vs `full15` candidate (`89a1ea8b`, `relion-xy`,
`WAVG=248`/`WAVG_FUSED=248`, `TRIM` dropped):
- `wk/rlx-iter2 9d2c912e`: levers 4b and 9 (iter1+final-only `malloc_trim`, parallel M-step and `solventFlatten` 3D loops).
- `wk/rlx-global2 1571a486` + `47c07268`: levers 15, 16, 18, 19 default ON (`proj_rot` fused lerps + unrolled scatter + `images(0)` overlap, `_candidates` small-chunk direct read, fused `direct_pages`, fused all-diagonals `oz_all` + `oz_combine`).
- `wk/rlx-late2 000bbc76`, `5ffaf798`, `e0cef657`, `2250022a`: levers 1 to 4, 6, 7 (`fast_ops`, native C++ `_wavg_fused`, AVX-512 back-projection splat, dual-RISC-V `proj_rot` + fused `coords()`).

Results (AICLK min 1318 to 1343 MHz, 0 samples under 1200 MHz; 0/105,247 pose rows changed at `it004`, `it018`, `it026`, 1/105,247 at `it014` matching base-vs-base tie-break):
- `it004`: wall 44.2/44.2 -> 40.2/42.2 s, busy 5.78 -> 4.54 ms/p (0.78x). `--pool 6` flat vs `--pool 12` (RELION E 2 to 3 s slower on `--pool 6`); kept `--pool 12`.
- `it014`: wall 73.4/70.4 -> 60.3/62.3 s (0.85x), `estep1` 53.4 -> 45.0 s (0.84x).
- `it018`: wall 50.4/48.4 -> 44.3/47.4 s, `estep1` 31.6 -> 29.8 s (0.94x), busy 4.67 -> 3.36 ms/p (0.72x).
- `it026`: wall 142.0/140.9 -> 119.5/121.4 s (0.85x), `estep1` 121.9 -> 103.1 s (0.85x), busy 11.82 -> 9.00 ms/p (0.76x).

## Eleventh full job, full15: 1,549 s (04:55Z to 05:21Z, 1 Dec)

Tree `89a1ea8b`, build `relion-xy`, 9 ranks, K=4, `--j 288`, `--pool 12`, `TT_RELION_WAVG=248`,
`TT_RELION_WAVG_FUSED=248`, `TT_RELION_NATIVE=1`, `TT_RELION_ITER_CLOCK=1`, `TT_RELION_RECON_TIMES=1` (`TT_RELION_TRIM`
dropped). One mpirun, rc=0, 25:48.93 = 1,549 s, 28 iterations, unbroken, 0 real fallbacks, 0 `TT_FATAL`. Against
`full14` (1,802 s, 28 iterations) that is 0.860x (-253 s); against `full5` (3,787 s, 28 iterations) 0.409x; against the
8x-A100 screen (1,022.5 s) RATIO_A100 0.660.

Host: load1 0.00 before start, 470 GB available. Foreign CPU stayed between 0.0 and 0.1 cores across all 60 s samples
during the job (quiet host by D170). load1 0.00 to 304.35. Lowest MemAvailable 103 GB, peak RSS sum 420 GB (44.6 GB per
rank, 5.2 GB per chip server).

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -138.728; full map FSC worst shell 0.9975 against the GPU seeds'
0.9978 (corr 0.997751, margin -0.0004, allowed -0.02), half maps 1.0000 (corr 0.989815 / 0.989918); join 0.495 / 0.491.
PASS.

AICLK: 1,393 rows over 32 chips at 1 Hz. All 32 are up from row 47 through row 1387 before `run_class001.mrc` (1,341
rows, 42,912 samples): minimum 1325 MHz, median 1350 MHz, 0 samples under 1200 MHz. The 1 sample at 800 MHz in the
status line is row 1393 at 1,548 s, 6 s after `run_class001.mrc` was written.

Optimiser file times (s):

| phase | full5 | full12 | full14 | full15 |
|---|---|---|---|---|
| it001 | 235 | 45 | 45 | 44 |
| it002 | 180 | 102 | 104 | 95 |
| it003 | 55 | 27 | 33 | 28 |
| it004-it013 | 770 | 299 | 315 | 264 |
| it014-it017 | 421 | 275 | 188 | 205 |
| it018 to the last one before 0.234 deg | 773 (seven) | 339 (six) | 308 (six) | 293 (six) |
| first 0.234 deg iteration starts at | 2,433 | 1,087 | 993 | 929 |
| 0.234 deg iterations | 788 (three) | 583 (four: 108 / 199 / 139 / 137) | 543 (four: 78 / 202 / 132 / 131) | 378 (four: 65 / 107 / 106 / 101) |
| final iteration | 566 | 329 | 267 | 242 |
| wall | 3,787 | 2,006 | 1,802 | 1,549 |

The largest drop is `it024-it027` (`0.234 deg` mark column): 543 -> 378 s (-165 s, 0.70x, mean 95 vs 136 s), driven by
`WAVG_FUSED=248` activating on `it025` plus the AVX-512 back-projection, `fast_ops`, native `_wavg_fused`, and
dual-RISC-V `proj_rot`. `it004-it013` drops 315 -> 264 s (0.84x; `it013` stayed at order 2), `it018-it023` drops
308 -> 293 s (`it023` written at 929 s), and `final` drops 267 -> 242 s (235 s to `run_class001.mrc`). RELION's E-step
timers sum to 1,195 s over 28 iterations (full14 1,320 s), M 9 s (10 s), outside E and M 345 s (472 s, -127 s). Chips
are busy 30,372 chip-s over a 1,482 s span (0.640). Raw lines: `full15_status.txt`.

## Pre-job 32-chip ABBA16 (09:46Z to 10:09Z, 1 Dec)

`full15` base (`89a1ea8b`, `relion-xy`, `WAVG=248`, `SPLAT_AHEAD=32`) vs `full16` candidate (`40446ca7`, `relion-xza`:
`rlx-late2` levers 9 to 16 + `rlx-global3` G4 to G7b + G8 `TT_RELION_POOL_DIV=2`, bit-exact stack `COARSE_HIFI4=0`).
22 arms, AICLK min 1318 to 1343 MHz, 0 samples under 1200 MHz:
- `it004`: wall 42.2/43.3 -> 38.2/40.2 s, 0/105,247 pose diffs.
- `it014`: wall 62.4 -> 56.3/58.3 s, `estep1` 46.7 -> 41.1/42.3 s (-11%). G8 `POOL_DIV=2`: wall 56.3/56.3 s, `estep1` 41.2/40.5 s, 0/105,247 pose diffs (enabled for `full16`).
- `it018`: wall 44.3 -> 44.3/44.3 s, `estep1` 28.6 -> 27.0/27.8 s, 0/105,247 diffs. `WAVG=200` flat on E span while doubling chip busy; kept `WAVG/WAVG_FUSED=248`.
- `it026`: wall 123.4/119.4 -> 105.6/103.5 s, `estep1` 104.2/102.2 -> 87.0/86.7 s (-16%), 0/105,247 diffs (`n1`) and 1/105,247 (0.17 deg, `n0`, passes D159.3).

## Twelfth full job, full16: 1,654 s (10:25Z to 10:53Z, 1 Dec)

Tree `40446ca7`, build `relion-xza`, 9 ranks, K=4, `--j 288`, `--pool 12`, `TT_RELION_WAVG=248`,
`TT_RELION_WAVG_FUSED=248`, `TT_RELION_NATIVE=1`, `TT_RELION_ITER_CLOCK=1`, `TT_RELION_RECON_TIMES=1`,
`TT_RELION_POOL_DIV=2`. One mpirun, rc=0, 27:34.33 = 1,654 s, 27 iterations, unbroken, 0 real fallbacks, 0 `TT_FATAL`.

Host: load1 0.07 before start, 469 GB available, foreign CPU 0.0 to 0.1 cores across all 60 s samples (quiet host by
D170). Peak RSS sum 391 GB (39.5 GB per rank, 5.2 GB per chip server), min MemAvailable 131 GB.

Grade: masked 3.23758 A (band 3.2266 to 3.2704), B -139.129; full map FSC worst shell 0.9973 against the GPU seeds'
0.9978 (corr 0.997480, margin -0.0006, allowed -0.02), half maps 1.0000 (corr 0.988025 / 0.988013); join 0.495 / 0.491.
PASS.

AICLK: 1,499 rows over 32 chips at 1 Hz. Active rows 46 to 1497 (1,452 rows, 46,464 samples): minimum 1325 MHz, median
1350 MHz, 0 samples under 1200 MHz (the 6 samples at 800 MHz are row 1498 during close).

Per phase (optimiser file times, s): `it001` 44, `it002` 101, `it003` 36, `it004-it013` 261, `it014-it017` 198,
`it018-it022` 480 (`33 / 35 / 44 / 177 / 192`), `0.234 deg` x4 (`it023-it026`) 324 (`62 / 86 / 90 / 86`, mean 81 s vs
`full15` 95 s), `final` 203 (vs `full15` 242 s). RELION E 1,532 s, M 7 s, outside 115 s; chips busy 28,158 chip-s over
1,587 s span (0.554).

Root cause of the 1,654 s wall (slower than `full15` 1,549 s despite `0.234 deg` dropping 95 -> 81 s and `final`
dropping 242 -> 203 s): a `SYNC_SLEEP` compile-poison spiral in `tt_relion/resident.py:_mark` burned ~260 to 300 s of
pure `time.sleep()` in `it021` (`177 s`, `slow_excess_s 1,023.7`), `it022` (`192 s`, `slow_excess_s 748.7`), and `final`
(`slow_excess_s 468.6`). Fixed in `e0769465` (`rlx-late2` `d43762ce`); `full17` reruns with this fix. Raw lines:
`full16_status.txt`.

## Thirteenth full job, full17: 1,494 s (11:15Z to 11:40Z, 1 Dec)

Tree `78484290` (`full16` `40446ca7` + `SYNC_SLEEP` compile-poison fix `e0769465`), build `relion-xza`, 9 ranks, K=4,
`--j 288`, `--pool 12`, `TT_RELION_WAVG=248`, `TT_RELION_WAVG_FUSED=248`, `TT_RELION_NATIVE=1`,
`TT_RELION_ITER_CLOCK=1`, `TT_RELION_RECON_TIMES=1`, `TT_RELION_POOL_DIV=2`. One mpirun, rc=0, 24:54.17 = 1,494 s,
30 iterations, unbroken, 0 real fallbacks, 0 `TT_FATAL`. Against `full14` (1,802 s, 28 iterations) that is 0.829x
(-308 s); against `full15` (1,549 s, 28 iterations) 0.964x (-55 s); against `full5` (3,787 s) 0.395x; against the
8x-A100 screen (1,022.5 s) RATIO_A100 0.684.

Host: load1 2.34 before start, 433 GB available, foreign CPU 0.1 to 2.7 cores across all 60 s samples (quiet host by
D170). Peak RSS sum 396 GB (40.1 GB per rank, 5.2 GB per chip server), min MemAvailable 75 GB, load1 2.31 to 332.47.

Grade: self-check `full4_L3` 3.23758 A; masked 3.23758 A (band 3.2266 to 3.2704), B -140.536; full map FSC worst shell
13 (37.11 A) 0.9989 against the GPU seeds' 0.9992 (corr 0.997578, margin -0.0003, allowed -0.02), half maps 1.0000
(corr 0.988071 / 0.988079); join 0.495 / 0.491. PASS.

AICLK: 1,327 rows over 32 chips at 1 Hz. Active rows 46 to 1,326 (1,281 rows, 40,992 samples): minimum 1318 MHz,
median 1350 MHz, 0 samples under 1200 MHz (the 21 samples at 800 MHz in the status line are row 1,327 at 1,493.7 s,
6.1 s after `run_class001.mrc` was written).

Optimiser file times (s):

| phase | full5 | full14 | full15 | full16 | full17 |
|---|---|---|---|---|---|
| it001 | 235 | 45 | 44 | 44 | 44 |
| it002 | 180 | 104 | 95 | 101 | 104 |
| it003 | 55 | 33 | 28 | 36 | 25 |
| it004-it013 | 770 | 315 | 264 | 261 | 239 |
| it014-it017 | 421 | 188 | 205 | 198 | 182 |
| it018 to the last one before 0.234 deg | 773 (seven) | 308 (six) | 293 (six) | 480 (five) | 294 (seven) |
| first 0.234 deg iteration starts at | 2,433 | 993 | 929 | 1,120 | 888 |
| 0.234 deg iterations | 788 (three) | 543 (four: 78 / 202 / 132 / 131) | 378 (four: 65 / 107 / 106 / 101) | 324 (four: 62 / 86 / 90 / 86) | 394 (five: 63 / 65 / 88 / 92 / 87) |
| final iteration | 566 | 267 | 242 | 203 | 206 |
| wall | 3,787 | 1,802 | 1,549 | 1,654 | 1,494 |

Every comparable phase improved over `full15` (`it004-it013` 264 -> 239 s, `it014-it017` 205 -> 182 s, first `0.234 deg`
starts at 888 vs 929 s, `0.234 deg` mean 79 vs 95 s, `final` 206 vs 242 s). `full17` cleared the 1,500 s bar despite
taking 30 iterations (one extra 0.9375 deg iteration at 48 s and one extra order-6 iteration at 65 s, ~113 s of
RELION's own convergence steps). RELION E 1,357 s, M 7 s, outside E and M 130 s (full14 472 s, full15 345 s). Chips
busy 28,101 chip-s over 1,427 s span (0.615). Raw lines: `full17_status.txt`.
