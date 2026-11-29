#!/bin/bash
# rlx-lsum: build relion-o (adds relion5-splat-ahead) and A/B the prefetch distance of the deferred splat's apply.
# CPU kernels only, nice 19, 2 followers x 4 threads, 512 particles per follower, interleaved.
L=$HOME/rlx-lsum; S=$L/runs/aheadab.status; cd $L
echo "$(date -u +%FT%TZ) build o start" >> $S
JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-o /usr/bin/cmake > $L/runs/build_o.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) build o rc=$rc" >> $S; [ $rc = 0 ] || exit 1
export R=$L RELION_BIN=$L/relion-o/build/bin/relion_refine_mpi GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in a:8 b:0 c:32 d:0 e:8 f:32 g:16 h:64; do
  TT_RELION_SPLAT_AHEAD=${t#*:} N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sa_${t%:*} $ST 26 > runs/sa_${t%:*}.out 2>&1
  echo "sa_${t%:*} ahead ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h ' wavg \| backproject \|splat_' runs/sa_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $3, $5}')" >> $S
done
echo "$(date -u +%FT%TZ) aheadab done" >> $S
