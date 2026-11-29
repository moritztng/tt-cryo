#!/bin/bash
# g3: g2's chip arm on every 2nd particle (relion-we, it026 + it027 from full5 it025, chips 16-23, 9 ranks x --j 288).
# With g2 (every 8th) it separates the host seconds that grow with the particle count from the fixed ones.
cd ~/rlx-iter; S=runs/status; PY=~/fleet/env/bin/python
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
B=$HOME/rlx-iter/relion-we/build/bin/relion_refine_mpi
for try in $(seq 1 90); do
  TAG=g3 EVERY=2 LIST=16,17,18,19,20,21,22,23 K=1 MAX_S=900 RBIN=$B EXTRA="TT_RELION_ITER_CLOCK=1" src/perf/rlx/iter/arm.sh; rc=$?
  [ $rc = 3 ] || break; sleep 120
done
say "chain9 done"
