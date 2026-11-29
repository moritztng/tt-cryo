#!/bin/bash
# wg22.sh: the it016 arms wg21 lost to a relative path in st/f15 (fixed in the stars). (1) it016 before/after, (2) table places old/new.
G=$HOME/rlx-global; SRC=src-d; cd $G
export END_AT=2026-11-29T12:00:00Z DATA=$HOME/rlx-e2e/full
echo "# RLX-GLOBAL CHIPS 16-23 (rlx-global $(date -u +%FT%H:%MZ)): ~/rlx-global/wg22.sh, eight K=4 RELION arms of ~2-3 min (it016) under the lease flock, waits for closed nodes and free leases, opens nothing 15 min ahead of a window; touch ~/rlx-global/STOP ends it." >> $HOME/fleet/HOLDER
NAME=wg17b P=e FROM=15 STATE=$G/st/f15 REF=e16_f ARMS="e16_d 1 $SRC;e16_f 0;e16_fb 0;e16_db 1 $SRC" bash $G/wg4b.sh
grep -q "^it016" $G/wg17b.status || { echo "wg22: no it016 line in wg17b, stop" ; exit 1; }
[ -e $G/STOP ] && exit 0
O=TT_RELION_TABLE_TURNS=1
NAME=wg20 P=t FROM=15 STATE=$G/st/f15 REF=e16_f ARMS="t16_o 1 src-d $O;t16_n 1 src-e $O;t16_nb 1 src-e $O;t16_ob 1 src-d $O" bash $G/wg4b.sh
for a in t16_o t16_n t16_nb t16_ob; do echo "model $a"; $HOME/fleet/env/bin/python $G/src-e/perf/rlx/ttmodel.py $G/runs/$a/refine.log; done >> $G/wg20.status 2>&1
echo "# RLX-GLOBAL (rlx-global $(date -u +%FT%H:%MZ)): wg22 ended, nothing of rlx-global armed on chips." >> $HOME/fleet/HOLDER
