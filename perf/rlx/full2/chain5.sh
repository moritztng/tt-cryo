#!/bin/bash
# rlx-full2 chain5: check of the integration tree with rlx-wide's sums patches built in (relion-w: SUMS_SHARED=1
# REF_CACHE=1 SUMS_Z=1), switched as the full job will run it. Starts when chain4 (pid $1) has ended and relion-w exists.
# (1) RELION arm fa4 on chips 16-23 (K=4, it026, --j 288), compared with fa3 (same tree, relion-h): a local
#     iteration must not see the patches (they switch themselves off with orientation priors);
# (2) RELION arm w02 (rlx-wide's arm02.sh: the it002 cell of the full job, 3 ranks, K=4), poses against dc37_T
#     (stock) and half maps against rlx-wide's lever run s02-1 and its double-sum judge d02-5.
# touch ~/rlx-full2/STOP ends it.
F=$HOME/rlx-full2; cd $F; S=$F/runs/full2.status; T=${T:?tree dir under ~/rlx-full2}; W=$HOME/rlx-wide
PY=$HOME/fleet/env/bin/python; R=$F/$T/perf/rlx; BIN=$F/relion-w/build/bin/relion_refine_mpi
say() { echo "$(date -u +%FT%TZ) chain5 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T12:00:00Z} +%s)
OWN="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1"
. $R/global/win.sh
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
wait_free() { until { ! inwin && nodes_closed "$@"; }; do
    [ -e $F/STOP ] && { say "STOP"; exit 3; }
    [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }
    sleep 10; done; }
hold() { echo "# RLX-FULL2 $1 (rlx-full2 $(date -u +%FT%H:%MZ)): anx ~/rlx-full2/chain5.sh, $2 under the lease flock; touch ~/rlx-full2/STOP ends the chain after it." >> $HOME/fleet/HOLDER; }
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
until [ -x $BIN ] && grep -q "build w rc=0" $S; do grep -q "build w rc=[1-9]" $S && { say "relion-w did not build"; exit 2; }; sleep 20; done
say "armed tree $T $(cat $F/$T/SHA) relion-w"
# 1. it026 through RELION with relion-w
ran=0; hold "CHIPS 16-23" "RELION arm fa4 (K=4, it026, <= 7 min)"
for try in $(seq 600); do
  [ -e runs/fa4/run_it026_data.star ] && break
  wait_free 24 25 26 27 28 29 30 31; t0=$(date +%s)
  END=$END LIST=16,17,18,19,20,21,22,23 K=4 J=288 T=../rlx-full2/$T B=relion-w RBIN=$BIN ARMS=fa4 ENV_fa4="$OWN" MAX_S=420 ./lf.sh
  [ -e runs/fa4/run_it026_data.star ] && break
  [ $(( $(date +%s) - t0 )) -gt 60 ] && ran=$((ran + 1))
  [ $ran -ge 2 ] && { say "fa4 failed twice, no more tries"; break; }; sleep 30
done
if [ -e runs/fa4/run_it026_data.star ]; then
  for ref in runs/fa3 $HOME/rlx-fill/runs/lf10; do [ -e $ref/run_it026_data.star ] || continue
    echo "cmp $(basename $ref) fa4" >> $S; $PY $R/star_cmp.py $ref/run_it026_data.star runs/fa4/run_it026_data.star >> $S 2>&1
    $PY $R/d32_cmp.py 26 $ref runs/fa4 2>&1 | tail -1 >> $S; done
fi
# 2. it002 through RELION with relion-w
ran=0; hold "CHIPS 16-23" "ONE it002 arm of the full job (w02, K=4, 3 ranks x --j 160, <= 20 min)"
for try in $(seq 600); do
  [ -e runs/w02/run_it002_data.star ] && break
  wait_free 24 25 26 27 28 29 30 31; t0=$(date +%s)
  ( export $OWN; W=$F SRC=../rlx-full2/$T bash $R/wide/arm02.sh w02 $BIN 1200 )
  cat runs/w02.status >> $S
  [ -e runs/w02/run_it002_data.star ] && break
  [ $(( $(date +%s) - t0 )) -gt 700 ] && ran=$((ran + 1))     # arm02 itself waits up to 10 min for closed nodes
  [ $ran -ge 2 ] && { say "w02 failed twice, no more tries"; break; }; sleep 30
done
[ -e runs/w02/run_it002_data.star ] && for ref in $W/runs/s02-1 $W/runs/d02-5 $HOME/rlx-e2e/runs/dc37_T; do
  [ -e $ref/run_it002_half1_class001.mrc ] && $PY $R/wide/mapcmp.py 2 $ref runs/w02 >> $S 2>&1; done
echo "# RLX-FULL2 (rlx-full2 $(date -u +%FT%H:%MZ)): chain5 ended, nothing of rlx-full2 armed on chips." >> $HOME/fleet/HOLDER
say "done"
