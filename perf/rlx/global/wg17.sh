#!/bin/bash
# wg17.sh: the default tree (SRC, chip shift on) at the 3.75 deg iterations and at it002, behind AFTER_PID.
# (1) dev cell it016 against the CPU arm dc2_N; (2) the job's own it015 state, before and after in ABBA;
# (3) the it002 cell of the full job (rlx-wide's arm02.sh, its RELION build with the cheaper weighted sums).
G=$HOME/rlx-global; W=$HOME/rlx-wide; SRC=${SRC:-src-d}; cd $G
while kill -0 ${AFTER_PID:-0} 2>/dev/null && [ -n "${AFTER_PID:-}" ]; do sleep 10; done
export END_AT=${END_AT:-2026-11-29T07:00:00Z} DATA=$HOME/rlx-e2e/full
hold() { echo "# RLX-GLOBAL CHIPS 16-23 (rlx-global $(date -u +%FT%H:%MZ)): ~/rlx-global/wg17.sh, $1 under the lease flock, waits for closed nodes, opens nothing 15 min ahead of a window; touch ~/rlx-global/STOP ends it." >> $HOME/fleet/HOLDER; }
hold "K=4 RELION arms of ~2 min (it016, six arms)"
DATA=$HOME/rlx/data NAME=wg17a P=d FROM=15 REF=$HOME/rlx-e2e/runs/dc2_N ARMS="d16_1 1 $SRC" bash $G/wg4.sh
NAME=wg17b P=e FROM=15 STATE=$G/st/f15 REF=e16_f ARMS="e16_d 1 $SRC;e16_f 0;e16_fb 0;e16_db 1 $SRC" bash $G/wg4.sh
[ -e $G/STOP ] && exit 0
hold "ONE it002 arm of the full job (i02d, <= 20 min, stops itself at it002)"
for try in 1 2 3; do
  W=$G E=$HOME/rlx-e2e SRC=../rlx-global/$SRC bash $W/src/perf/rlx/wide/arm02.sh i02d ${BIN:-$W/relion-s/build/bin/relion_refine_mpi} 1200
  grep -q "it002=yes" $G/runs/i02d.status && break; [ -e $G/STOP ] && break; sleep 60
done
echo "# RLX-GLOBAL (rlx-global $(date -u +%FT%H:%MZ)): wg17 ended, nothing of rlx-global armed on chips." >> $HOME/fleet/HOLDER
