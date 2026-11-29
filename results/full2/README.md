# Second full job (full5): EMPIAR-10028 auto-refine, 32 Blackhole chips, one unbroken run

Tree `3be05dab`, RELION build with the shared-sums series, 9 MPI ranks x `--j 288`, 4 chips per worker rank, chip-built model table on.
Raw lines: `full5_status.txt`.

| | first job (three legs) | full5 |
|---|---|---|
| wall | 10,831 s | 3,787 s |
| iterations | 34 | 28 (as the A100 reference run) |
| masked resolution | 3.23758 A | 3.23758 A (band 3.2266-3.2704) |

Wall by phase, iteration end to iteration end (E-step seconds in brackets; the first job's figures are E-step seconds):

| phase | first job E | full5 wall (E) |
|---|---|---|
| it001 (CPU) | 195 | 235 (176) |
| it002 | 815 | 180 (117) |
| it003 | 71 | 55 (39) |
| 7.5 deg, it004-it013 | 1,107 | 770 (568) |
| 3.75 deg, it014-it017 | 556 | 421 (293) |
| local, it018-it024 | 1,651 | 773 (591) |
| 0.234 deg local | 4,057 (9 iterations, 451 each) | 788 (615; 3 iterations, 205 each) |
| final | 1,180 | 566 (433 + 11 M) |

2,832 s of the 3,787 are E-steps and 17 s M-steps. The other 938 s sit between iterations.

The first job ran nine 0.234 deg iterations because its resolution estimate alternated between two shells and kept resetting RELION's no-gain counter. full5 ran three, the same path as the A100 reference. About 2,700 s of the gain is those six iterations, which RELION's own convergence rule decided; the rest is rate.

Accuracy: joined map and both half maps pass the FSC floor against the GPU seed pairs (joined: worst shell 0.9989 against the seeds' 0.9992, floor is the seeds minus 0.02; half maps 1.0000). Joined map = 0.495 h1 + 0.491 h2 at low resolution.

Clock: AICLK min 1337 MHz over 102,880 one-second samples on all 32 chips while they were open, none under 1200. Host load1 up to 1,811 (9 x 288 threads on 64 cores). Peak RSS sum 348 GB, min MemAvailable 100 GB.
