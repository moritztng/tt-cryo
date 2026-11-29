#!/bin/bash
# wg21.sh: replaces wg17b, wg18, wg19, wg20 (which lost every lease race for an hour on a 30 s retry). One chain, arms in
# the order the row needs them, through wg4.sh (waits on closed nodes AND free lease flocks, retries in 2 s).
# (1) it016 before/after on the job's it015 state, (2) table places old/new, (3) the it002 cell, (4) 512-row fine batches,
# (5) rlx-fill's flat direct form at it004.
G=$HOME/rlx-global; W=$HOME/rlx-wide; SRC=src-d; cd $G
export END_AT=2026-11-29T10:00:00Z DATA=$HOME/rlx-e2e/full
hold() { echo "# RLX-GLOBAL CHIPS 16-23 (rlx-global $(date -u +%FT%H:%MZ)): ~/rlx-global/wg21.sh, $1 under the lease flock, waits for closed nodes and free leases, opens nothing 15 min ahead of a window; touch ~/rlx-global/STOP ends it." >> $HOME/fleet/HOLDER; }
hold "K=4 RELION arms of ~2-3 min (it016: four before/after, four table-places)"
NAME=wg17b P=e FROM=15 STATE=$G/st/f15 REF=e16_f ARMS="e16_d 1 $SRC;e16_f 0;e16_fb 0;e16_db 1 $SRC" bash $G/wg4.sh
[ -e $G/STOP ] && exit 0
O=TT_RELION_TABLE_TURNS=1
NAME=wg20 P=t FROM=15 STATE=$G/st/f15 REF=e16_f ARMS="t16_o 1 src-d $O;t16_n 1 src-e $O;t16_nb 1 src-e $O;t16_ob 1 src-d $O" bash $G/wg4.sh
for a in t16_o t16_n t16_nb t16_ob; do echo "model $a"; $HOME/fleet/env/bin/python $G/src-e/perf/rlx/ttmodel.py $G/runs/$a/refine.log; done >> $G/wg20.status 2>&1
[ -e $G/STOP ] && exit 0
hold "ONE it002 arm of the full job (i02d, <= 20 min, stops itself at it002)"
. $G/win.sh
free() { local c n; for n in 24 25 26 27 28 29 30 31; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done
  for c in 16 17 18 19 20 21 22 23; do flock -n /tmp/tt-bio-device-leases/$(hostname)-card$c.json true || return 1; done; }
for try in $(seq 30); do
  until { ! inwin && free; } || [ -e $G/STOP ]; do sleep 1; done; [ -e $G/STOP ] && break
  W=$G E=$HOME/rlx-e2e SRC=../rlx-global/$SRC bash $W/src/perf/rlx/wide/arm02.sh i02d ${BIN:-$W/relion-s/build/bin/relion_refine_mpi} 1200
  cat $G/runs/i02d.status >> $G/i02d.tries
  grep -q "it002=yes" $G/runs/i02d.status && break; grep -q "^TTB" $G/runs/i02d/refine.log 2>/dev/null && break; sleep 2
done
[ -e $G/STOP ] && exit 0
hold "K=4 RELION arms of ~2 min (it004: five 512-row arms, two flat-direct arms)"
OR=TT_RELION_OWN_ROWS=512
NAME=wg19 P=p FROM=03 STATE=$G/st/f03 REF=f04_0 ARMS="p04_5 1 $SRC $OR;p04_5b 1 $SRC $OR;p04_d 1 $SRC;p04_db 1 $SRC;p04_5c 1 $SRC $OR" bash $G/wg4.sh
[ -e $G/STOP ] && exit 0
X="TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_PROJ_AHEAD=1,TT_RELION_OWN_FORM=1,RELION_BIN=$HOME/rlx-fill/relion-f/build/bin/relion_refine_mpi"
NAME=wg18 P=x FROM=03 STATE=$G/st/f03 REF=f04_0 ARMS="x04_j 0 ../rlx-fill/src-j $X;x04_jb 0 ../rlx-fill/src-j $X" bash $G/wg4.sh
echo "# RLX-GLOBAL (rlx-global $(date -u +%FT%H:%MZ)): wg21 ended, nothing of rlx-global armed on chips." >> $HOME/fleet/HOLDER
