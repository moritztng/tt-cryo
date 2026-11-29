#!/bin/bash
# rlx-full2 chain6: one repeat of chain5's it026 arm (fa5 = fa4: relion-w, chips 16-23, K=4, --j 288). fa4 matched fa3 in
# every pose row but read E 67.3 s against 47.8 s with 196 s of slow first batches, on a host that other rows' CPU
# arms were loading. This repeat tells a loaded host from a cost of the relion-w build. Starts when chain5 (pid $1) ends.
# touch ~/rlx-full2/STOP ends it.
F=$HOME/rlx-full2; cd $F; S=$F/runs/full2.status; T=${T:?tree dir under ~/rlx-full2}
PY=$HOME/fleet/env/bin/python; R=$F/$T/perf/rlx; BIN=$F/relion-w/build/bin/relion_refine_mpi
say() { echo "$(date -u +%FT%TZ) chain6 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T12:00:00Z} +%s)
OWN="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1"
. $R/global/win.sh
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
wait_free() { until { ! inwin && nodes_closed "$@"; }; do
    [ -e $F/STOP ] && { say "STOP"; exit 3; }
    [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }
    sleep 10; done; }
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
say "armed tree $T $(cat $F/$T/SHA) relion-w"
ran=0
for try in $(seq 600); do
  [ -e runs/fa5/run_it026_data.star ] && break
  wait_free 24 25 26 27 28 29 30 31; t0=$(date +%s)
  say "fa5 try $try load $(cut -d' ' -f1-3 /proc/loadavg)"
  END=$END LIST=16,17,18,19,20,21,22,23 K=4 J=288 T=../rlx-full2/$T B=relion-w RBIN=$BIN ARMS=fa5 ENV_fa5="$OWN" MAX_S=420 ./lf.sh
  [ -e runs/fa5/run_it026_data.star ] && break
  [ $(( $(date +%s) - t0 )) -gt 60 ] && ran=$((ran + 1))
  [ $ran -ge 2 ] && { say "fa5 failed twice, no more tries"; break; }; sleep 30
done
if [ -e runs/fa5/run_it026_data.star ]; then
  echo "cmp fa3 fa5" >> $S; $PY $R/star_cmp.py runs/fa3/run_it026_data.star runs/fa5/run_it026_data.star >> $S 2>&1
  $PY $R/d32_cmp.py 26 runs/fa3 runs/fa5 2>&1 | tail -1 >> $S
fi
say "done"
