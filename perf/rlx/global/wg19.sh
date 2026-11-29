#!/bin/bash
# wg19.sh: fine batches cut at 512 rows instead of 1024 (TT_RELION_OWN_ROWS=512) on the job's it004 state, behind AFTER_PID.
# A fine batch scores every row against the union of its particles' orientation sets, so its product grows with the
# square of the batch: half the rows is half the union. First arm holds the compiles of the new shapes; ABBA after it.
G=$HOME/rlx-global; SRC=${SRC:-src-d}; cd $G
while kill -0 ${AFTER_PID:-0} 2>/dev/null && [ -n "${AFTER_PID:-}" ]; do sleep 10; done
echo "# RLX-GLOBAL CHIPS 16-23 (rlx-global $(date -u +%FT%H:%MZ)): ~/rlx-global/wg19.sh, five K=4 RELION arms of ~2 min (it004) under the lease flock, waits for closed nodes, opens nothing 15 min ahead of a window; touch ~/rlx-global/STOP ends it." >> $HOME/fleet/HOLDER
O=TT_RELION_OWN_ROWS=512
END_AT=${END_AT:-2026-11-29T08:30:00Z} DATA=$HOME/rlx-e2e/full NAME=wg19 P=p FROM=03 STATE=$G/st/f03 REF=f04_0 \
  ARMS="p04_5 1 $SRC $O;p04_5b 1 $SRC $O;p04_d 1 $SRC;p04_db 1 $SRC;p04_5c 1 $SRC $O" bash $G/wg4.sh
echo "# RLX-GLOBAL (rlx-global $(date -u +%FT%H:%MZ)): wg19 ended, nothing of rlx-global armed on chips." >> $HOME/fleet/HOLDER
