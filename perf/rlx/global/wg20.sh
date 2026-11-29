#!/bin/bash
# wg20.sh: places for the model table by its size (src-e) against 4 places for every table over 1 GB (src-d), on the
# job's it015 state, behind AFTER_PID. The 32-chip job has 8 chips per place; 8 chips with TT_RELION_TABLE_TURNS=1 have
# the same, so both trees run at 1. ttmodel.py then reads how long each chip took to take the model.
G=$HOME/rlx-global; cd $G
while kill -0 ${AFTER_PID:-0} 2>/dev/null && [ -n "${AFTER_PID:-}" ]; do sleep 10; done
echo "# RLX-GLOBAL CHIPS 16-23 (rlx-global $(date -u +%FT%H:%MZ)): ~/rlx-global/wg20.sh, four K=4 RELION arms of ~3 min (it016) under the lease flock, waits for closed nodes, opens nothing 15 min ahead of a window; touch ~/rlx-global/STOP ends it." >> $HOME/fleet/HOLDER
O=TT_RELION_TABLE_TURNS=1
END_AT=${END_AT:-2026-11-29T09:30:00Z} DATA=$HOME/rlx-e2e/full NAME=wg20 P=t FROM=15 STATE=$G/st/f15 REF=${REF:-e16_f} \
  ARMS="t16_o 1 src-d $O;t16_n 1 src-e $O;t16_nb 1 src-e $O;t16_ob 1 src-d $O" bash $G/wg4.sh
for a in t16_o t16_n t16_nb t16_ob; do echo "model $a"; $HOME/fleet/env/bin/python $G/src-e/perf/rlx/ttmodel.py $G/runs/$a/refine.log; done >> $G/wg20.status 2>&1
echo "# RLX-GLOBAL (rlx-global $(date -u +%FT%H:%MZ)): wg20 ended, nothing of rlx-global armed on chips." >> $HOME/fleet/HOLDER
