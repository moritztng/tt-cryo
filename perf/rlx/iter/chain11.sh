#!/bin/bash
# g4: the clocked chip arm on every particle (relion-we, it026 + it027 from full5 it025, chips 16-23, 9 ranks x --j 288).
# The host seconds between E-steps at the full particle count and the job's rank layout; waits for the open window.
cd ~/rlx-iter; S=runs/status; PY=~/fleet/env/bin/python
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
B=$HOME/rlx-iter/relion-we/build/bin/relion_refine_mpi
for try in $(seq 1 90); do
  TAG=g4 EVERY=1 LIST=16,17,18,19,20,21,22,23 K=1 MAX_S=1200 RBIN=$B EXTRA="TT_RELION_ITER_CLOCK=1" src/perf/rlx/iter/arm.sh; rc=$?
  [ $rc = 3 ] || break; sleep 120
done
say "chain11 done"
