#!/bin/bash
# relion-we = relion-wd + relion5-ref-pruned. fe1: it001 on every 8th particle, CPU (poses against f288). g2: the clocked chip
# arm of g1 on relion-we (it026 + it027 from full5 it025, every 8th particle, chips 16-23, K=1, 9 ranks x --j 288), poses
# against g1. F2: it001 on all particles, CPU, poses against full5.
cd ~/rlx-iter; S=runs/status; PY=~/fleet/env/bin/python
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
cmp() { $PY src/perf/rlx/star_cmp.py $1 $2 > runs/$3.cmp 2>&1; say "$3: $(grep -c "differ 0 " runs/$3.cmp) columns with 0 rows differing, $(grep "differ" runs/$3.cmp | grep -vc "differ 0 ") with some (runs/$3.cmp)"; }
B=$HOME/rlx-iter/relion-we/build/bin/relion_refine_mpi
if [ ! -x $B ]; then
  say "build we start"
  SUMS_SHARED=1 REF_CACHE=1 SUMS_Z=1 JOBS=6 nice -n 19 src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $HOME/rlx-iter/relion-we /usr/bin/cmake > runs/build_we.log 2>&1
  say "build we rc=$?"
fi
[ -x $B ] || exit 1
TAG=fe1 EVERY=8 IT=000 J=288 MAX_S=420 RBIN=$B EXTRA="TT_RELION_ITER_CLOCK=1" src/perf/rlx/iter/arm.sh
cmp runs/f288/run_it001_data.star runs/fe1/run_it001_data.star fe1-vs-f288
for try in $(seq 1 90); do
  TAG=g2 EVERY=8 LIST=16,17,18,19,20,21,22,23 K=1 MAX_S=900 RBIN=$B EXTRA="TT_RELION_ITER_CLOCK=1" src/perf/rlx/iter/arm.sh; rc=$?
  [ $rc = 3 ] || break; sleep 120
done
for it in 026 027; do cmp runs/g1/run_it${it}_data.star runs/g2/run_it${it}_data.star g2-vs-g1-it$it; done
TAG=F2 EVERY=1 IT=000 J=288 MAX_S=600 RBIN=$B EXTRA="TT_RELION_ITER_CLOCK=1" src/perf/rlx/iter/arm.sh
cmp ~/rlx-full2/runs/full5/run_it001_data.star runs/F2/run_it001_data.star F2-vs-full5
say "chain8 done"
