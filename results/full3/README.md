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
