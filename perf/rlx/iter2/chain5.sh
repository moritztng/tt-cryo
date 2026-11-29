#!/bin/bash
# rlx-iter2 behind chain4: the full-size pair again in the other order (Q0 Q1 | Q1b Q0b), so the seconds of the lever
# do not ride the drift between arms (full3 reads ~10 s at it026 from one window to the next). Waits for chain4's pid.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-yc/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
while kill -0 "${1:?chain4 pid}" 2>/dev/null; do sleep 60; done
grep -q "chain4 done" $S || { say "chain5: chain4 did not end, not armed"; exit 1; }
arm Q1b 1 1800 "$J" chips ""
grep "TTIT" $I/runs/Q1b/refine.log > $I/runs/Q1b.ttit; rm -f $I/runs/Q1b/*.mrc
arm Q0b 1 1800 "$J TT_RELION_PEER_MEMORY=0" chips ""
grep "TTIT" $I/runs/Q0b/refine.log > $I/runs/Q0b.ttit; rm -f $I/runs/Q0b/*.mrc
say "chain5 done"
