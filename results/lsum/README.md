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
