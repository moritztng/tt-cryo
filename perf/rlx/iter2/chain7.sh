#!/bin/bash
# rlx-iter2 seconds on relion-yc at the job's 9 ranks, chips 16-23, K=1, lever off / on in ABBA order (the box is shared,
# load1 moves between arms). chain6's Q arms ran nothing: arm.sh kept no particle at EVERY=1.
# a* / b*: it026 + it027 from full5's it025 on every 8th particle (the volumes are full size at any particle count).
# Q0 / Q1: the same on every particle, once each way.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-yc/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
[ -x $B ] || { say "chain7: no relion-yc"; exit 1; }
run() { local t=$1 every=$2 max=$3 e="$J"; case $t in a*|Q0*) e="$J TT_RELION_PEER_MEMORY=0";; esac
  arm $t $every $max "$e" chips ""
  grep "TTIT" $I/runs/$t/refine.log > $I/runs/$t.ttit; rm -f $I/runs/$t/*.mrc; }
for t in a1 b1 b2 a2 a3 b3 b4 a4; do run $t 8 900; done
rm -rf $I/st/e1
# a full-size arm holds ~250 GB (the full job peaks at 349): it waits up to 30 min for the memory, then is skipped
mem() { [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 260 ]; }
for t in Q0 Q1 Q1b Q0b; do
  for i in $(seq 180); do mem && break; sleep 10; done
  mem && run $t 1 2400 || say "$t skipped: MemAvailable under 260 GB"
done
say "chain7 done"
