#!/bin/bash
# rlx-iter2, after chain1: the last two iterations of the job (it027 and the final all-data iteration, from full5's
# it026 state, every 8th particle, chips 16-23, K=1, 9 ranks x --j 288) with relion5-peer-memory off (f0) and on (f1),
# on relion-yb (relion-ya + the join of the halves at the last iteration through peer memory).
# f0's TTIT lines are the first per-phase read of the final iteration's setup and tail.
B=$HOME/rlx-iter2/relion-yb/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
for i in $(seq 720); do grep -q "chain1 done" $S 2>/dev/null && break; sleep 10; done
[ -x $B ] || { say "chain2: no relion-yb"; exit 1; }
arm f0 8 1500 "$J TT_RELION_PEER_MEMORY=0" chips 026
arm f1 8 1500 "$J" chips 026
cmp f0 f1 027
say "cmp f0 f1 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f0/run_data.star $I/runs/f1/run_data.star 2>&1 | tr '\n' ' ')"
for t in f0 f1; do grep "TTIT" $I/runs/$t/refine.log > $I/runs/$t.ttit; ls -la --time-style=+%s.%N $I/runs/$t > $I/runs/$t.ls; done
say "chain2 done"
