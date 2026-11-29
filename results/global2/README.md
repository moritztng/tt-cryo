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
