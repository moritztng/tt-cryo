#!/bin/bash
# rlx-iter2: where the no-chip seconds sit in the early and middle iterations, lever off / on. The volumes grow with the
# current image size (152 at it004, 202 at it014, 230 at it020, 256 at it026 in full6), so it026 does not stand for the job.
# cNNN / dNNN: two iterations from full5's itNNN on every 8th particle, chips 16-23, 9 ranks, K=1, off / on.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-yc/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
[ -x $B ] || { say "chain8: no relion-yc"; exit 1; }
for it in 003 013 019 008; do
  for t in c$it d$it; do e="$J"; case $t in c*) e="$J TT_RELION_PEER_MEMORY=0";; esac
    arm $t 8 900 "$e" chips $it
    grep "TTIT" $I/runs/$t/refine.log > $I/runs/$t.ttit; rm -f $I/runs/$t/*.mrc
  done
done
say "chain8 done"
