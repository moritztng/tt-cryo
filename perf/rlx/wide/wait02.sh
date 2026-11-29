#!/bin/bash
# wait02.sh <tag> <relion_refine_mpi> <give-up time, e.g. 05:30Z> [max seconds, 1200]: run arm02.sh in the first gap
# on chips 16-23. Stock RELION with double sums needs about 2,400 s for it002, the lever trees 800.
# Waits for nodes 24-31 to be closed outside any whole-box window, writes the HOLDER line, then starts the arm.
# If the arm did not reach it002 because another row's arm holds the leases, it waits for the next gap and
# tries again until the give-up time. Kills nothing; touch $W/STOP ends it.
set -u
tag=${1:?tag}; BIN=${2:?bin}; end=$(date -d "${3:?give-up time}" +%s); max_s=${4:-1200}
W=${W:-$HOME/rlx-wide}; D=$(dirname $(readlink -f $0)); S=$W/runs/wait_$tag.status
closed() { for n in 24 25 26 27 28 29 30 31; do [ "$(fuser /dev/tenstorrent/$n 2>/dev/null | wc -w)" = 0 ] || return 1; done; }
try=0; held=
while :; do try=$((try + 1))
  until closed; do { [ -e $W/STOP ] || [ $(date +%s) -gt $end ]; } && { echo "$(date -u +%FT%TZ) gave up before try $try" >> $S; exit 1; }; sleep 3; done
  [ -z "$held" ] && held=1 && echo "# RLX-WIDE CHIPS 16-23 (nodes 24-31) (rlx-wide $(date -u +%FT%TZ)): detached anx ~/rlx-wide wait02.sh, ONE it002 arm of the full job ($tag, K=4, 3 ranks x --j 160, <= $((max_s / 60)) min, stops itself at it002) under the lease flock; refuses when a window starts before it could end; touch ~/rlx-wide/STOP ends it." >> $HOME/fleet/HOLDER
  t0=$(date +%s); $D/arm02.sh $tag-$try $BIN $max_s
  echo "$(date -u +%FT%TZ) try $try: $(grep -m1 "rc=" $W/runs/$tag-$try.status)" >> $S
  grep -q "it002=yes" $W/runs/$tag-$try.status && break
  # it ran and failed: keep the evidence, a person reads it. A stop for a window that was booked or moved under it is retried.
  [ $(($(date +%s) - t0)) -gt 120 ] && ! grep -q "stopped early" $W/runs/$tag-$try.status && break
  rm -rf $W/runs/$tag-$try $W/runs/$tag-$try.status; sleep 20
done
echo "# RLX-WIDE (rlx-wide $(date -u +%FT%TZ)): arm $tag ended, nodes 24-31 closed by it, nothing of rlx-wide armed on chips." >> $HOME/fleet/HOLDER
