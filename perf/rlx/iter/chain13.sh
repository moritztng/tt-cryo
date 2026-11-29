#!/bin/bash
# g4 again: the clocked chip arm on every particle (relion-we, it026 + it027 from full5 it025, chips 16-23,
# 9 ranks x --j 288). chain11's try ended in 1 s on a held lease and arm.sh returned 0, so this one retries on
# the log line as well as on an open node.
cd ~/rlx-iter; S=runs/status
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
B=$HOME/rlx-iter/relion-we/build/bin/relion_refine_mpi
for try in $(seq 1 90); do
  TAG=g4 EVERY=1 LIST=16,17,18,19,20,21,22,23 K=1 MAX_S=1500 RBIN=$B EXTRA="TT_RELION_ITER_CLOCK=1" src/perf/rlx/iter/arm.sh; rc=$?
  [ $rc = 3 ] || grep -q "leased by someone else" runs/g4/refine.log 2>/dev/null || break
  sleep 120
done
say "chain13 done"
