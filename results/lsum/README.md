# Weighted sums in the late-local iterations (it026, 0.234 deg)

Record: 96 particles per follower of it026 on the full job's it025 state, RELION's CPU kernels (`TT_RELION_RECORD_SUMS`).
Shape over the first 48: 17.5 significant orientations per particle (median 15, max 54), 3.4 significant translations per
orientation, image 130 x 258 = 33,540 pixels (25,999 kept by the splat), volume 260 x 519 x 519. No rotation matrix is
shared between particles, and a particle's orientations lie within about one degree of each other.

`check_t48.txt`: RELION's float32 sums against the float64 reference (`perf/rlx/wsum/check_sums.py`), worst relative L2
over 48 particles.

`row_bench_t48.txt`: `perf/rlx/lsum/row_bench.cpp` on the same 48, one thread, cold cache, ms per particle. RELION's loop
order 27.4 (wavg) + 19.3 (backprojection); loops interchanged (by row, same arithmetic, wavg equal to the bit) 18.4 + 16.8;
one fused pass by row with a shared phase sum and vector projection and splat 19.9 for both.

Shared-orientation levers (`SUMS_SHARED`, `REF_CACHE`, `SUMS_Z`) on this shape, one CPU-only it026 arm per build, 512
particles per follower, 2 followers x 4 threads, cpu-ms per particle in the sums (wavg + backprojection):

| build | sums | wavg | backprojection |
|---|---|---|---|
| base | 47.7 / 48.4 | 20.1 / 20.6 | 26.5 / 26.8 |
| + SUMS_SHARED | 43.0 / 44.4 | 17.8 / 17.9 | 24.2 / 25.5 |
| + REF_CACHE | 41.1 / 42.8 | 16.2 / 17.0 | 23.9 / 24.7 |
| + SUMS_Z | 40.8 / 42.0 | 15.7 / 16.6 | 24.0 / 24.4 |
| + separable rows | 41.2 / 42.4 | 15.9 / 16.5 | 24.2 / 24.9 |
| job build (parallel flusher) | 46.2 / 45.4 | 19.3 / 18.7 | 25.7 / 25.7 |

The arms ran one after the other on a host at load 30-37 and the rest of the particle's CPU moved by 15 % between them, so
differences under ~5 ms are not resolved. The reference cache was read 0 times: nothing is shared to reuse.

## The wavg sums on the chip (`TT_RELION_WAVG=<smallest image size>`, off by default)

The chip already projects a particle's significant orientations. A second request per ~28 particles returns RELION's
three weighted sums as shell sums, so the rank no longer runs the wavg loops. Measured at it026 (image size 258) on eight chips and
three ranks (`arm_lb1.txt`, `arms_lb2_lb5_lc.txt`, `arms_lb6_lb7_lc2.txt`), all with 0 differing pose rows against
the host wavg:

| | host wavg | chip wavg |
|---|---|---|
| rank CPU per particle | 94 ms | 42 ms |
| device server CPU per particle | not counted | 9 ms for the requests |
| chip time per particle | 26.6 ms | 25.5 + 8.4 ms |
| E-step wall | 46.9 s | 62.5 s |

Eight chips under three ranks are chip-bound, so the wall is longer there. On the full job's layout (32 chips,
9 ranks) the host is the bound and the same switch takes the it026 E-step from 202 to 166 s and the rank CPU from
126.7 to 56.5 ms per particle, 0 of 105,247 pose or score rows differing (`arm_a26_32chip.txt`).

It does not pay in the global search. A request costs a chip about 0.4 to 0.5 ms per significant orientation at any
image size, and RELION's loops cost the host by the pixel. At it002 (image size 106, 192 orientations per particle)
that is 80 ms of a chip for sums the host does in 9.4 cpu-ms, and the E-step went from 512 s to over 1,190 s for
three quarters of the particles (`arm_w2.txt`). So the switch takes a number: `TT_RELION_WAVG=248` sends the wavg
of iterations whose current image size is at least 248 to the chips and leaves the smaller ones on the host; `1`
means every iteration. Through RELION at it026, which runs at size 258: 252 and 254 put every particle's wavg on
the chip, 260 none, 0 differing pose rows in all three (`arm_lg.txt`). Measured to win: size 258. Measured to
lose: 106. 248 is the size of the job's it025, the first iteration at the final angular sampling; the sizes
between 106 and 258 have not been run.

The device server runs numpy's OpenBLAS at one thread. Before that a request spun 15 cpu-s per wall-s on a 64-thread
host and the same arm took 110.6 s.
