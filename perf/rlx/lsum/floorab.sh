#!/bin/bash
# rlx-lsum: build relion-q (adds relion5-splat-floor) and A/B it against relion-o, both at TT_RELION_SPLAT_AHEAD=32.
# Waits for aheadab.sh. CPU kernels only, nice 19, 2 followers x 4 threads, 512 particles per follower, interleaved.
L=$HOME/rlx-lsum; S=$L/runs/floorab.status; cd $L
until grep -q "aheadab done\|build o rc=[1-9]" runs/aheadab.status; do sleep 10; done
echo "$(date -u +%FT%TZ) build q start" >> $S
JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-q /usr/bin/cmake > $L/runs/build_q.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) build q rc=$rc" >> $S; [ $rc = 0 ] || exit 1
export R=$L GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TT_RELION_SPLAT_AHEAD=32
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in a:q b:o c:o d:q e:q f:o; do
  RELION_BIN=$L/relion-${t#*:}/build/bin/relion_refine_mpi N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sf_${t%:*} $ST 26 > runs/sf_${t%:*}.out 2>&1
  echo "sf_${t%:*} build ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h ' wavg \| backproject \|splat_' runs/sf_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $3, $5}')" >> $S
done
echo "$(date -u +%FT%TZ) floorab done" >> $S
