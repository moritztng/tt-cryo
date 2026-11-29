#!/bin/bash
# rlx-lsum: build relion-t = relion-r + relion5-splat-avx2 (the deferred splat's flush at AVX2) and time it against
# relion-r, interleaved. CPU kernels only, nice 19, 2 followers x 4 threads, 512 particles per follower.
L=$HOME/rlx-lsum; S=$L/runs/avxab3.status; cd $L
until grep -q "avxab2 done" runs/avxab2.status; do sleep 10; done
SUMS_AVX2=1 SPLAT_AVX2=1 JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-t /usr/bin/cmake > $L/runs/build_t.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) build t rc=$rc" >> $S; [ $rc = 0 ] || exit 1
export R=$L GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TT_RELION_SPLAT_AHEAD=32
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in a:t b:r c:r d:t; do
  RELION_BIN=$L/relion-${t#*:}/build/bin/relion_refine_mpi N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sz_${t%:*} $ST 26 > runs/sz_${t%:*}.out 2>&1
  echo "sz_${t%:*} build ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h ' wavg \| backproject \|splat_' runs/sz_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $4, $5}')" >> $S
done
echo "$(date -u +%FT%TZ) avxab3 done" >> $S
