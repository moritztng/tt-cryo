#!/bin/bash
# oversub.sh <cpu list> <threads per rank> ...: does storeWeightedSums cost more CPU per particle when a rank runs
# more threads than it has CPUs? One CPU-only it002 arm per thread count (2 follower ranks, stage profiler on,
# RELION's own kernels), every process pinned to the same few CPUs, so the box sees at most that many busy CPUs.
# Reads the sums rows of each rank's table into $R/runs/oversub.status.
# Env: R (default ~/rlx-wide), RELION_BIN, FROM (optimiser.star of it001), DATA, N (particles per rank, 256).
cpus=${1:?cpu list}; shift
R=${R:-$HOME/rlx-wide}; here=$(cd "$(dirname "$0")" && pwd); S=$R/runs/oversub.status
for j in "$@"; do
  tag=os_j$j
  R=$R READ= N=${N:-256} J=$j RANKS=3 taskset -c $cpus $here/../wsum/prof_arm.sh $tag $FROM 2 > $R/runs/$tag.out 2>&1
  for f in $R/runs/$tag/prof.*; do
    awk -v t="$tag cpus $cpus j $j" '$2=="oneParticle"{n=$5} $2=="wavg"||$2=="backproject"||$2=="storeWeightedSums"{s=s sprintf(" %s cpu_ms/p %.1f wall_ms/p %.1f", $2, 1e3*$4/n, 1e3*$3/n)} END{print t " particles " n s}' $f >> $S
  done
  echo "$tag $(tail -1 $R/runs/$tag/status)" >> $S
done
echo "done $(date -u +%FT%TZ)" >> $S
