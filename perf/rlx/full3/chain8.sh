#!/bin/bash
# rlx-full3 chain8: the it026 arm of the joined series. fx1 = relion-x (wide's sums levers + lsum's splat prof / ahead /
# floor, tree 1ae9bd2a, TT_RELION_SPLAT_AHEAD=32), fa6 = relion-w on the full job's tree, back to back on chips 16-23
# (K=4, --j 288) so both read under the same host load. Graded against fa5: 0 pose rows, half maps at the same-code
# floor, rank CPU per particle, AICLK min. touch ~/rlx-full2/STOP ends it.
F=$HOME/rlx-full2; cd $F; S=$F/runs/full2.status
PY=$HOME/fleet/env/bin/python; R=$F/src.1ae9bd2a/perf/rlx
say() { echo "$(date -u +%FT%TZ) chain8 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T16:00:00Z} +%s)
OWN="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1"
. $F/win.sh
# chip c is node c + 8; a rank of another row holds the chip's lease before its server opens the node
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1
    flock -n /tmp/tt-bio-device-leases/$(hostname)-card$((n - 8)).json true 2>/dev/null || return 1; done; }
wait_free() { until { ! inwin && nodes_closed "$@"; }; do
    [ -e $F/STOP ] && { say "STOP"; exit 3; }
    [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }
    sleep 10; done; }
arm() {     # arm <tag> <tree> <build> <extra env>
  local tag=$1 ran=0 t0
  for try in $(seq 600); do
    [ -e runs/$tag/run_it026_data.star ] && return 0
    wait_free 24 25 26 27 28 29 30 31; t0=$(date +%s)
    say "$tag try $try load $(cut -d' ' -f1-3 /proc/loadavg)"
    END=$END LIST=16,17,18,19,20,21,22,23 K=4 J=288 T=../rlx-full2/$2 B=$3 RBIN=$F/$3/build/bin/relion_refine_mpi \
      ARMS=$tag MAX_S=420 env "ENV_$tag=$4" ./lf.sh
    [ -e runs/$tag/run_it026_data.star ] && return 0
    [ $(( $(date +%s) - t0 )) -gt 60 ] && ran=$((ran + 1))
    [ $ran -ge 2 ] && { say "$tag failed twice, no more tries"; return 1; }; sleep 30
  done; }
say "armed"
arm fx1 src.1ae9bd2a relion-x "$OWN TT_RELION_SPLAT_AHEAD=32"
arm fa6 src.3be05dab relion-w "$OWN"
for t in fx1 fa6; do
  [ -e runs/$t/run_it026_data.star ] || continue
  echo "cmp fa5 $t" >> $S; $PY $R/star_cmp.py runs/fa5/run_it026_data.star runs/$t/run_it026_data.star >> $S 2>&1
  $PY $R/d32_cmp.py 26 runs/fa5 runs/$t 2>&1 | tail -1 >> $S
done
say "done"
