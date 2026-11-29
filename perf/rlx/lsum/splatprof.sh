#!/bin/bash
# rlx-lsum: build relion-n (adds relion5-splat-prof) and time the parts of the deferred splat. CPU kernels only, nice 19.
# One arm on it026 (job it025 state), 512 particles per follower, 2 followers x 4 threads (8 threads in all).
L=$HOME/rlx-lsum; S=$L/runs/splatprof.status; cd $L
echo "$(date -u +%FT%TZ) build n start" >> $S
JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-n /usr/bin/cmake > $L/runs/build_n.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) build n rc=$rc" >> $S; [ $rc = 0 ] || exit 1
export R=$L RELION_BIN=$L/relion-n/build/bin/relion_refine_mpi GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in p4:4; do
  J=${t#*:} N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sp_${t%:*} $ST 26 > runs/sp_${t%:*}.out 2>&1
  echo "sp_${t%:*} j ${t#*:} $(tail -1 runs/sp_${t%:*}/status)" >> $S
  grep -h "oneParticle \|storeWeightedSums \| wavg \| backproject \|splat_" runs/sp_${t%:*}/prof.* >> $S
done
echo "$(date -u +%FT%TZ) splatprof done" >> $S
