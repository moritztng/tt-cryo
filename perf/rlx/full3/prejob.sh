#!/bin/bash
# rlx-full3, before a full job: build RELION with the job's patch series (relion-$B: relion-xc's series, rlx-iter's
# first-iteration and reference-transform patches, rlx-late's slab-list splat and its SSE2 rows, rlx-iter2's peer
# memory), run the host tests, then it001 on all particles on the CPU with that build against full5's it001 (rlx-iter's
# arm.sh, no chip opened). An existing build is kept; BUILD_ONLY=1 stops after the build (6 niced jobs), the it001
# check takes every core for a minute and belongs outside other rows' windows.
# usage: T=src.<sha> [B=xk] [POOL_EVEN=1] [READ_THREADS=0] [BUILD_ONLY=1] ./prejob.sh        lines: runs/full3.status
F=$HOME/rlx-full2; S=${S:-$F/runs/full3.status}; PY=$HOME/fleet/env/bin/python; T=${T:?}; B=${B:-xk}; R=$F/runs
say() { echo "$(date -u +%FT%TZ) prejob $*" >> $S; }
[ -x $F/relion-$B/build/bin/relion_refine_mpi ] || {
say "build $B start tree $T SUMS_SHARED REF_CACHE SUMS_Z SPLAT_SLAB SPLAT_SSE BP_SIMD=${BP_SIMD:-1} PEER_MEMORY POOL_EVEN=${POOL_EVEN:-0} READ_THREADS=${READ_THREADS:-1} + sums-chip + cc-coarse + cc-ref + ref-pruned + iter-clock"
if [ -z "${CXXFLAGS_EXTRA+x}" ] && [ "${BP_SIMD:-1}" = 1 ] && grep -qm1 avx512f /proc/cpuinfo 2>/dev/null; then CXXFLAGS_EXTRA="-DTT_BP_AVX512"; fi
SUMS_SHARED=1 REF_CACHE=1 SUMS_Z=1 SPLAT_SLAB=1 SPLAT_SSE=1 BP_SIMD=${BP_SIMD:-1} PEER_MEMORY=1 POOL_EVEN=${POOL_EVEN:-0} READ_THREADS=${READ_THREADS:-1} CXXFLAGS_EXTRA="${CXXFLAGS_EXTRA:-}" JOBS=6 nice -n 19 $F/$T/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $F/relion-$B /usr/bin/cmake > $R/build_$B.log 2>&1
say "build $B rc=$? $(ls -la $F/relion-$B/build/bin/relion_refine_mpi 2>&1 | cut -c1-90)"
}
[ -x $F/relion-$B/build/bin/relion_refine_mpi ] || exit 2
[ -n "$BUILD_ONLY" ] && exit 0
say "host tests $T: $(cd $F/$T && PYTHONPATH=$F/$T nice -n 19 $PY -m pytest -q -rf tests 2>&1 | tee $R/tests_$B.out | tail -1)"
I=$F/$B T=$F/$T TAG=${B}1 EVERY=1 IT=000 RBIN=$F/relion-$B/build/bin/relion_refine_mpi MAX_S=900 $F/$T/perf/rlx/iter/arm.sh
tail -25 $F/$B/runs/status >> $S
say "cmp full5 ${B}1 it001: $($PY $F/$T/perf/rlx/star_cmp.py $R/full5/run_it001_data.star $F/$B/runs/${B}1/run_it001_data.star 2>&1 | tr '\n' ' ')"
rm -f $F/$B/runs/${B}1/*.mrc
say "done $(df -h $HOME | awk 'END{print $4}') free"
