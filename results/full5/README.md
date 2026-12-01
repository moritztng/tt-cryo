# Full-job integration, fifth wave (rlx-full5)

Branch `wk/rlx-full5` off `wk/rlx-full4` (`f5c33fc0`). 105,247-particle EMPIAR-10028 3D auto-refine on 32 Blackhole
chips (9 MPI ranks, K=4 chips per rank, `--j 288`, `--pool 12`).

## Pre-job 32-chip ABBA18 (12:03Z to 12:23Z, 1 Dec)

`full17` base (`78484290`, `relion-xza`) vs `full18` candidate (`7a714928`, `relion-xzb`):
- `wk/rlx-global3 54711bd0`: G11c (`TT_RELION_RMIN_EXACT=auto`), G12 (`TT_RELION_PROJ_OB_G3=2`), G15 (`TT_RELION_COARSE_PIPE=1`), and D182 G9 (`TT_RELION_COARSE_HIFI4=1`, coarse screening only, OFF by default, approved for a full-job FSC gate).
- `wk/rlx-late2 9c0d2c52`: Levers 18, 19, and 20 (zero-churn `AccSplatLog::List`, ring-buffered unmasked AVX-512 `splat_apply`, pre-populated `_fine_grid`, `TT_RELION_TABLE_TURNS=16`, `np.empty` `_model_pages`, `wavgShells` C++ guard).

Results (AICLK min 1318 to 1343 MHz, 0 samples under 1200 MHz):
- `it004`: base 31/30 s vs candidate 40/28 s (0/105,247 Rot/Tilt/Psi diffs).
- `it014`: base 47/50 s (mean 48.5 s) -> bit-exact candidate 43/45 s (mean 44.0 s, -9.3%, 0/105,247 diffs) -> with `G9 COARSE_HIFI4=1` 38/41 s (mean 39.5 s, -18.6% vs base, coarse `prod` 3.88 -> 0.50 chip-ms/p; 302/105,247 Rot/Tilt diffs, graded on full-job FSC below).
- `it018`: base 34/32 s vs candidate 33/33 s (neutral, 0/105,247 diffs).
- `it026`: base 93/92 s (mean 92.5 s) -> candidate 86/86 s (-6.5 s, -7.0%, `storeWeightedSums` -15%, 0/105,247 diffs).

## Fourteenth full job, full18: 1,338 s (12:40Z to 13:02Z, 1 Dec)

Tree `7a714928`, build `relion-xzb`, 9 ranks, K=4, `--j 288`, `--pool 12`, `TT_RELION_CHIP_TABLE=1`, `TT_RELION_WAVG=248`, `TT_RELION_WAVG_FUSED=248`, `TT_RELION_NATIVE=1`, `TT_RELION_ITER_CLOCK=1`, `TT_RELION_RECON_TIMES=1`, `TT_RELION_POOL_DIV=2`, `TT_RELION_TABLE_TURNS=16`, `TT_RELION_RMIN_EXACT=auto`, `TT_RELION_PROJ_OB_G3=2`, `TT_RELION_COARSE_PIPE=1`, `TT_RELION_COARSE_HIFI4=1`. One mpirun, rc=0, 22:17.52 = 1,338 s, 28 iterations, unbroken, 0 real fallbacks, 0 `TT_FATAL`. Against `full17` (1,494 s, 30 iterations) that is 0.896x (-156 s); against `full5` (3,787 s, 28 iterations) 0.353x; against the 8x-A100 screen (1,022.5 s) RATIO_A100 0.764.

Host: load1 1.42 before start, 417 GB available. Foreign CPU stayed between 0.1 and 1.0 cores across all 60 s samples during the job (quiet host by D170). load1 2.10 to 479.14. Lowest MemAvailable 80 GB, peak RSS sum 390 GB (40.4 GB per rank, 5.1 GB per chip server).

Grade (D182 G9 full-job FSC gate): masked 3.23758 A (band 3.2266 to 3.2704), B -135.065; full map FSC worst shell 20 (24.12 A) 0.9975 against the GPU seeds' 0.9978 (corr 0.997784, margin -0.0003, allowed -0.02), half maps 1.0000 (corr 0.989866 / 0.990060); join 0.495 / 0.491. PASS.

AICLK: 1,170 rows over 32 chips at 1 Hz. All 32 are up from row 47 through row 1169 before `run_class001.mrc` (1,123 rows, 35,936 samples): minimum 1318 MHz, median 1350 MHz, 0 samples under 1200 MHz. The 1 sample at 800 MHz in the status line is closing row 1170 at 1,336.8 s, 6.8 s after `run_class001.mrc` was written.

Optimiser file times (s):

| phase | full14 | full15 | full17 | full18 |
|---|---|---|---|---|
| it001 | 45 | 44 | 44 | 44 |
| it002 | 104 | 95 | 104 | 97 |
| it003 | 33 | 28 | 25 | 28 |
| it004-it013 | 315 | 264 | 239 | 233 |
| it014-it017 | 188 | 205 | 182 | 147 |
| it018 to the last one before 0.234 deg | 308 (six) | 293 (six) | 294 (seven) | 199 (five) |
| first 0.234 deg iteration starts at | 993 | 929 | 888 | 748 |
| 0.234 deg iterations | 543 (four: 78 / 202 / 132 / 131) | 378 (four: 65 / 107 / 106 / 101) | 394 (five: 63 / 65 / 88 / 92 / 87) | 365 (five: 61 / 54 / 86 / 85 / 81) |
| final iteration | 267 | 242 | 206 | 225 |
| wall | 1,802 | 1,549 | 1,494 | 1,338 |

`it014-it017` dropped 182 -> 147 s (-35 s, 0.81x) from G9 coarse HiFi4 plus G11c/G12/G15. `it002` dropped 104 -> 97 s (-7 s). The five `0.234 deg` mark iterations (2x order 6 + 3x order 7) dropped 394 -> 365 s (mean 73 vs 79 s). `final` rose 206 -> 225 s (217 s to `run_class001.mrc`, E 184 s vs 175 s) with `estep 27` logging `slow_batches 34 slow_excess_s 835.8` (up from 414.2 in `full17`), queued for investigation alongside `TABLE_TURNS=16`. RELION's E-step timers sum to 1,198 s over 28 iterations (full17 1,357 s), M 8 s (7 s), outside E and M 132 s (130 s). Chips were busy 27,299 chip-s over a 1,270 s span (0.672). Raw lines: `full18_status.txt`.

## Fifteenth full job, full19: 1,390 s (15:55Z to 16:18Z, 1 Dec)

Tree `6a8294e9`, build `relion-xzc`, same 9 ranks x K=4 x `--j 288` x `--pool 12` layout, adding `rlx-late2` Levers 22-24 (`TT_RELION_BATCH_WAIT_SCALE=1`, THP fix + sorted `_lane_xy` + `TT_RELION_TABLE_TURNS=8`, `TT_RELION_SHELL_F32=1`) and `rlx-global3` G17-G20 (`TT_RELION_WAVG_SIMD=1`, runtime `proj_rot`/`cand_compact`/`row_min` args, `TT_RELION_PIPE_FINE=1`, `TT_RELION_HIFI4_LAYOUT=1`) plus the `M0=None` guard. One mpirun, rc=0, 23:09.90 = 1,390 s, 30 iterations, unbroken, 0 real fallbacks, 0 `TT_FATAL`. Against the verified fair 8x A100 SXM4 baseline (`2,782.7 s`), RATIO_A100 is 2.002 (`full18` 1,338 s / 2.080x stays best wall).

Host: load1 0.00 before start, 467 GB available. Foreign CPU stayed between 0.0 and 0.4 cores across all 60 s samples during the job (quiet host by D170). load1 0.08 to 306.59. Lowest MemAvailable 123 GB, peak RSS sum 397 GB (41.6 GB per rank, 5.0 GB per chip server).

Grade (G20 `TT_RELION_HIFI4_LAYOUT=1` full-job FSC gate): masked 3.23758 A (band 3.2266 to 3.2704), B -136.619; full map FSC worst shell 13 (37.11 A) 0.9990 against the GPU seeds' 0.9992 (corr 0.997805, margin -0.0002, allowed -0.02), half maps 1.0000 (corr 0.988858 / 0.988782); join 0.495 / 0.491. PASS.

AICLK: 1,213 rows over 32 chips at 1 Hz. Active rows 45 through 1211 before `run_class001.mrc` (1,167 rows, 37,344 samples): minimum 1318 MHz, median 1350 MHz, 0 samples under 1200 MHz. The 13 samples at 800 MHz in the status line are closing row 1212 after `run_class001.mrc` was written.

Optimiser file times (s):

| phase | full17 (30) | full18 (28) | full19 (30) |
|---|---|---|---|
| it001 | 44 | 44 | 36 |
| it002 | 104 | 97 | 95 |
| it003 | 25 | 28 | 22 |
| it004-it013 | 239 | 233 | 214 |
| it014-it017 | 182 | 147 | 151 (includes 22.5 s idle gap in it016) |
| it018 to before 0.234 deg | 294 (seven) | 199 (five) | 298 (seven, includes 24.7 s idle gap in it024) |
| first 0.234 deg iteration starts at | 888 | 748 | 816 |
| 0.234 deg iterations | 394 (five: 63 / 65 / 88 / 92 / 87) | 365 (five: 61 / 54 / 86 / 85 / 81) | 365 (five: 58 / 59 / 85 / 83 / 80) |
| final iteration | 206 | 225 | 209 (195 to run_class001.mrc) |
| wall | 1,494 | 1,338 | 1,390 |

Per-iteration speed improved across every phase (`it001-it003` 169 -> 153 s, `it004-it013` 233 -> 214 s, `final` 225 -> 209 s with E 184 -> 166 s and `estep` 177.2 -> 156.8 s), and G20 `HIFI4_LAYOUT=1` passed the full-job FSC gate. Total wall rose 52 s over `full18` due to two extra local iterations (30 vs 28, ~84 s) plus two all-chips-idle gaps inside `it016` (22.5 s) and `it024` (24.7 s, 47.3 s combined). RELION's E-step timers sum to 1,254 s, M 6 s, outside E and M 130 s. Chips were busy 24,557 chip-s over a 1,321.5 s span (0.581). Raw lines: `full19_status.txt`.
