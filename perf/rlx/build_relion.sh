#!/bin/bash
# Build relion_refine_mpi from a clean RELION checkout plus this branch's patches and bridge only,
# so a run never picks up a binary built from another branch's bridge (a signature mismatch makes
# the bridge fall back to CPU while the job still exits 0).
# usage: build_relion.sh <relion git repo> <commit> <out dir> [cmake]
set -euo pipefail
SRC=$1 REV=$2 OUT=$3 CMAKE=${4:-cmake}
HERE=$(cd "$(dirname "$0")/../.." && pwd)/integrations/relion
rm -rf "$OUT"
git clone -q --shared --no-checkout "$SRC" "$OUT"
cd "$OUT"
git checkout -q "$REV"
# relion5-host-threads (rlx-mstep3): the host side between E-steps on --j threads (slab FFTs, threaded map loops);
# HOST_THREADS=0 leaves it out, for a binary to compare against. JOBS = make -j (default a quarter of the cores).
# relion5-sums-sparse (rlx-wsum): the sums kernels skip samples below significance; SUMS_SPARSE=0 leaves it out.
# relion5-sums-memory (rlx-wsum): the backprojected volume as one interleaved block on 2 MB pages, the reference
# volume on 2 MB pages; SUMS_MEMORY=0 leaves it out.
# relion5-sums-defer (rlx-wsum): the back-projection logs its pixels and applies them in batches sorted by volume
# tile (needs relion5-sums-memory); SUMS_DEFER=0 leaves it out, TT_RELION_SPLAT_DEFER=0 turns it off at run time.
# relion5-sums-prefetch (rlx-wsum): the sums ask for the reference lines of an image row before projecting it;
# SUMS_PREFETCH=0 leaves it out.
# relion5-plan-cache (rlx-wsum): the coarse orientation plan of a search without priors is built once per iteration
# and copied, not built again for every particle; PLAN_CACHE=0 leaves it out, TT_RELION_PLAN_CACHE=0 turns it off.
# relion5-prep (rlx-prep): particle prep on tables and its own FFT plans; TT_RELION_PREP=0 at run time takes RELION's code.
# relion5-tt-candidates (rlx-bridge): the coarse pass may hand back candidates instead of the dense matrix (used only
# with TT_RELION_CAND_WINDOW). relion5-particle-arena: --j may exceed the core count. CANDIDATES=0 / ARENA=0 leave them out.
# relion5-sums-chip (rlx-lsum): storeWeightedSums asks the bridge for wavg's sums as shell sums from a chip
# (TT_RELION_WAVG=<smallest current image size> at run time, 1 = every iteration, off by default); SUMS_CHIP=0 leaves it out.
# relion5-sums-row (rlx-lsum): the back-projection image row by image row with its terms in double, added straight
# to the volume (TT_RELION_SPLAT_ROW=1 at run time, off by default; the deferred log is then not used); SUMS_ROW=0
# leaves it out.
# relion5-splat-prof (rlx-lsum): TTPROF regions splat_sort and splat_apply inside the deferred splat (two timer calls
# per batch of the log); SPLAT_PROF=0 leaves it out.
# relion5-splat-ahead (rlx-lsum, needs relion5-splat-prof): the deferred splat asks for the voxels of the pixel n places
# ahead in its sorted log (TT_RELION_SPLAT_AHEAD=<n> at run time, 0 = off is the default); SPLAT_AHEAD=0 leaves it out.
# relion5-splat-floor (rlx-lsum, needs relion5-splat-ahead): the deferred splat takes floor() by truncation instead of
# seven libm calls per pixel (the build has no SSE4.1); the same integers (perf/rlx/lsum/floor_check.cpp, every float
# below 1e9). SPLAT_FLOOR=0 leaves it out.
# CXXFLAGS_EXTRA="...": extra compiler flags for all of RELION (rlx-lsum: stock builds with plain -O3, i.e. SSE2).
# relion5-sums-avx2 (rlx-lsum): the wavg and back-projection kernels compiled for AVX2 (the rest of RELION stays as
# built); SUMS_AVX2=1 puts it in (off by default until graded; needs an AVX2 host).
# relion5-proj-avx2 (rlx-lsum, needs relion5-sums-avx2): the projector kernel class compiled for AVX2 as well, so the
# sums kernels take it inline (the SSE2 diff2 kernels then call it out of line); PROJ_AVX2=1 puts it in.
# relion5-splat-avx2 (rlx-lsum, needs relion5-splat-floor): the deferred splat's flush compiled for AVX2; SPLAT_AVX2=1
# puts it in.
# relion5-sums-shared (rlx-wide): in a search without orientation priors the back-projection adds each (particle,
# orientation) to a row per rotation matrix and splats every row once at the end of the E-step. Left out unless
# SUMS_SHARED=1 (needs the full default series before it); TT_RELION_SUMS_SHARED=0 turns it off at run time.
# relion5-ref-cache (rlx-wide): the weighted sums keep the reference projection of each rotation matrix of that grid
# and every later particle reads it. Left out unless REF_CACHE=1 (needs SUMS_SHARED=1); TT_RELION_REF_CACHE=0 at run time.
# relion5-sums-z (rlx-wide): both sums kernels make Z = sum over a particle's significant translations of weight x
# phase once per orientation and apply image, reference and CTF to it once. Left out unless SUMS_Z=1 (needs
# REF_CACHE=1); TT_RELION_SUMS_Z=0 at run time.
# relion5-sums-row, relion5-sums-avx2 and relion5-proj-avx2 are written against the sums code without rlx-wide's
# three patches and do not apply after them: SUMS_SHARED=1 leaves all three out. relion5-sums-chip and the splat
# patches (prof, ahead, floor) apply either way.
# relion5-splat-slab (rlx-late, needs relion5-splat-floor): the deferred splat logs each pixel into the list of its
# slab of 8 z planes and applies the lists slab by slab; the sort by volume tile is gone (it cost as much as the
# adds). SPLAT_SLAB=1 puts it in (off by default until graded); it leaves relion5-splat-avx2 out.
# relion5-cc-coarse (rlx-iter): the coarse cross-correlation kernel of --firstiter_cc shifts the image once per call and
# takes the norm of a projection once per orientation (the stock loop does both per orientation and translation);
# CC_COARSE=0 leaves it out, TT_RELION_CC_COARSE=0 at run time takes the stock loop.
# relion5-cc-ref (rlx-iter, needs relion5-cc-coarse and REF_CACHE=1): that kernel reads the projection of a rotation matrix
# from relion5-ref-cache's rows, so a rank projects each matrix of the first iteration once, not once per particle;
# TT_RELION_REF_CACHE=0 at run time turns the rows off.
# relion5-ref-pruned (rlx-iter, needs relion5-host-threads): the reference transform before each E-step computes only the
# coefficients RELION keeps, by 1D transforms over the lines that carry data, instead of transforming the zero-padded
# volume (6 GB of buffers per rank and iteration at box 360); REF_PRUNED=0 leaves it out, TT_RELION_REF_PRUNED=0 at run
# time takes the padded transform. perf/rlx/iter/ref_transform.cpp compares the two.
# relion5-iter-clock (rlx-iter): TT_RELION_ITER_CLOCK=1 at run time prints the time each phase of an iteration ends on
# each rank (perf/rlx/iter/phases.py); always applied, last, silent without the variable.
# relion5-peer-memory (rlx-iter2, written against the tree with relion5-iter-clock): with one reference per half set, the
# first follower of a half adds the other followers' weighted-sum volumes to its own straight from their memory (the
# stock code packs, MPI_Allreduces and unpacks 4.5 GB on every follower at box 360, and only that rank reads the sum),
# and makes the reference transform once; the others read it from its memory, all at the same time. At the last iteration rank 1 adds rank 2's
# volumes the same way (the stock code broadcasts the joined pack to every follower). PEER_MEMORY=1 puts it in (off by default until
# graded); TT_RELION_PEER_MEMORY=0 at run time takes RELION's code, TT_RELION_PEER_CHECK=1 has every follower make the
# transform itself and print whether it received the same bits.
# relion5-splat-sse (rlx-late, needs relion5-splat-slab): the eight voxel updates of a splatted pixel as four SSE2
# rows, the same products added in the same order (bit-equal volume). SPLAT_SSE=1 puts it in (off until graded).
# relion5-bp-simd (rlx-late2, needs relion5-sums-z + relion5-splat-sse): AVX2/AVX-512 (no-FMA, bit-exact) BP.h and ZRows.
# BP_SIMD=1 puts it in (pass CXXFLAGS_EXTRA="-DTT_BP_AVX512" on AVX-512 hosts).
# relion5-wavg-avx512 (rlx-global3, needs relion5-sums-z): bit-exact AVX-512 (no-FMA) fused wavg_ref3D (when TT_BP_AVX512
# is defined). WAVG_SIMD=1 (default when BP_SIMD=1) puts it in; TT_RELION_WAVG_SIMD=0 falls back to scalar at run time.
# relion5-splat-chip goes on top of relion5-splat-sse with SPLAT_CHIP=1: the chips do the back-projection when TT_RELION_SPLAT_CHIP is set.
# relion5-pool-even (rlx-global2): the leader hands out at most what is left of a half set divided by its followers
# (never under one particle a thread, never over pool x threads), so the last jobs shrink and the followers end
# together instead of a whole job apart. Left out unless POOL_EVEN=1;
# TT_RELION_POOL_EVEN=0 at run time gives RELION's jobs. Applies after any of the series.
# relion5-read-threads (rlx-global2): RELION reads all images of a job on one thread before the job's --j threads
# start, and the rank's chips wait (2.0-3.0 s a job of 3,456 images on 32 chips). With the patch each thread reads the
# image of the particle it takes, the way RELION reads sub-tomograms: same pixels, and a job's images are never all in
# memory. Covers the plain and the --cpu path, not the GPU ones. One iteration of 12 particles on RELION's CPU kernel
# writes a byte-identical star with it; on 32 chips the E-step span of a global iteration falls 0.94x and no pose changes
# (results/global2/README.md). In unless READ_THREADS=0; TT_RELION_READ_THREADS=0 at run time gives RELION's read. Applies after any of the series.
# relion5-mpi-block: RELION's own bug, always applied. Without it the final map of a job whose packed sums pass
# 4 GiB (box 360 at --pad 2) is built from half 1 alone.
for p in relion5-mpi-block relion5-tt $([ "${CANDIDATES:-1}" = 1 ] && echo relion5-tt-candidates) relion5-coarse-blocking relion5-nonzeroprob relion5-estep-profile relion5-prep relion5-sums-record $([ "${SUMS_SPARSE:-1}" = 1 ] && echo relion5-sums-sparse) $([ "${SUMS_MEMORY:-1}" = 1 ] && echo relion5-sums-memory) $([ "${SUMS_DEFER:-1}" = 1 ] && [ "${SUMS_MEMORY:-1}" = 1 ] && echo relion5-sums-defer) $([ "${SUMS_PREFETCH:-1}" = 1 ] && echo relion5-sums-prefetch) $([ "${PLAN_CACHE:-1}" = 1 ] && echo relion5-plan-cache) $([ "${HOST_THREADS:-1}" = 1 ] && echo relion5-host-threads) $([ "${ARENA:-1}" = 1 ] && echo relion5-particle-arena) $([ "${SUMS_SHARED:-0}" = 1 ] && echo relion5-sums-shared) $([ "${SUMS_SHARED:-0}" = 1 ] && [ "${REF_CACHE:-0}" = 1 ] && echo relion5-ref-cache) $([ "${SUMS_SHARED:-0}" = 1 ] && [ "${REF_CACHE:-0}" = 1 ] && [ "${SUMS_Z:-0}" = 1 ] && echo relion5-sums-z) $([ "${SUMS_CHIP:-1}" = 1 ] && echo relion5-sums-chip) $([ "${SUMS_ROW:-1}" = 1 ] && [ "${SUMS_SHARED:-0}" != 1 ] && echo relion5-sums-row) $([ "${SUMS_DEFER:-1}" = 1 ] && [ "${SUMS_MEMORY:-1}" = 1 ] && [ "${SPLAT_PROF:-1}" = 1 ] && echo relion5-splat-prof) $([ "${SUMS_DEFER:-1}" = 1 ] && [ "${SUMS_MEMORY:-1}" = 1 ] && [ "${SPLAT_PROF:-1}" = 1 ] && [ "${SPLAT_AHEAD:-1}" = 1 ] && echo relion5-splat-ahead) $([ "${SUMS_DEFER:-1}" = 1 ] && [ "${SUMS_MEMORY:-1}" = 1 ] && [ "${SPLAT_PROF:-1}" = 1 ] && [ "${SPLAT_AHEAD:-1}" = 1 ] && [ "${SPLAT_FLOOR:-1}" = 1 ] && echo relion5-splat-floor) $([ "${SUMS_AVX2:-0}" = 1 ] && [ "${SUMS_SHARED:-0}" != 1 ] && echo relion5-sums-avx2) $([ "${SUMS_AVX2:-0}" = 1 ] && [ "${SUMS_SHARED:-0}" != 1 ] && [ "${PROJ_AVX2:-0}" = 1 ] && echo relion5-proj-avx2) $([ "${SPLAT_AVX2:-0}" = 1 ] && [ "${SPLAT_SLAB:-0}" != 1 ] && echo relion5-splat-avx2) $([ "${SPLAT_SLAB:-0}" = 1 ] && echo relion5-splat-slab) $([ "${SPLAT_SLAB:-0}" = 1 ] && [ "${SPLAT_SSE:-0}" = 1 ] && echo relion5-splat-sse) $([ "${BP_SIMD:-0}" = 1 ] && [ "${SUMS_SHARED:-0}" = 1 ] && [ "${REF_CACHE:-0}" = 1 ] && [ "${SUMS_Z:-0}" = 1 ] && [ "${SPLAT_SLAB:-0}" = 1 ] && [ "${SPLAT_SSE:-0}" = 1 ] && echo relion5-bp-simd) $([ "${WAVG_SIMD:-${BP_SIMD:-0}}" = 1 ] && [ "${SUMS_SHARED:-0}" = 1 ] && [ "${REF_CACHE:-0}" = 1 ] && [ "${SUMS_Z:-0}" = 1 ] && echo relion5-wavg-avx512) $([ "${SPLAT_SLAB:-0}" = 1 ] && [ "${SPLAT_SSE:-0}" = 1 ] && [ "${SPLAT_CHIP:-0}" = 1 ] && echo relion5-splat-chip) $([ "${CC_COARSE:-1}" = 1 ] && echo relion5-cc-coarse) $([ "${CC_COARSE:-1}" = 1 ] && [ "${SUMS_SHARED:-0}" = 1 ] && [ "${REF_CACHE:-0}" = 1 ] && echo relion5-cc-ref) $([ "${REF_PRUNED:-1}" = 1 ] && [ "${HOST_THREADS:-1}" = 1 ] && echo relion5-ref-pruned) relion5-iter-clock $([ "${PEER_MEMORY:-0}" = 1 ] && echo relion5-peer-memory) $([ "${POOL_EVEN:-0}" = 1 ] && echo relion5-pool-even) $([ "${READ_THREADS:-1}" = 1 ] && echo relion5-read-threads); do
  git apply "$HERE/$p.patch"
done
mkdir -p src/acc/tt build
cp "$HERE"/src_acc_tt/* src/acc/tt/
cd build
"$CMAKE" .. -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release -DALTCPU=ON -DCUDA=OFF \
  -DTT=ON -DGUI=OFF -DFETCH_WEIGHTS=OFF ${CXXFLAGS_EXTRA:+"-DCMAKE_CXX_FLAGS=$CXXFLAGS_EXTRA"}
make -j"${JOBS:-$(( $(nproc) / 4 ))}" refine refine_mpi
