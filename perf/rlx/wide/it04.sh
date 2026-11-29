#!/bin/bash
# it04.sh [pid to wait for]: does the sums path cost anything where particles are narrow? The full job's it004 on
# RELION's CPU kernels (no chip), first 4,000 particles per follower, stock tree against the lever tree.
# Read storeWeightedSums cpu-s per particle in runs/it04_{x,s}/prof.*; lines in runs/it04.status.
# CPU only, nice 19, 8 threads (2 followers x 4).
cd $HOME/rlx-wide
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
O=${O:-$HOME/rlx-e2e/runs/full4/run_it003_optimiser.star}
arm() { R=$HOME/rlx-wide DATA=$HOME/rlx-e2e/full READ= N=4000 J=4 RANKS=3 TO=2400 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 src/perf/rlx/wsum/prof_arm.sh "$@" $O 4; }
RELION_BIN=$HOME/rlx-e2e/relion-x/build/bin/relion_refine_mpi arm it04_x
RELION_BIN=$HOME/rlx-wide/relion-s/build/bin/relion_refine_mpi arm it04_s
for t in it04_x it04_s; do
  echo "$t: $(tail -1 runs/$t/status)"
  grep -h "rank_pid\|oneParticle\|storeWeightedSums\|TTPROF wavg\|backproject\|shared_splat\|TTPROF n_" runs/$t/prof.*
done > runs/it04.status 2>&1
echo "it04 done $(date -u +%FT%TZ)" >> build.status
