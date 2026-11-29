#!/bin/bash
# rlx-iter2, relion-ya = the job series + relion5-peer-memory. Twins are one binary with TT_RELION_PEER_MEMORY=0 / 1.
# e0 / e1: it001 on every 8th particle, CPU (deterministic: poses and half maps off against on, and the TTPEER lines).
# p0 / p1 / p2: rlx-iter's chip arm (it026 + it027 from full5's it025, every 8th particle, chips 16-23, K=1, 9 ranks x
# --j 288, the job's settings) off, on, and on with TT_RELION_PEER_CHECK=1; p2 against p1 is the rerun noise.
# P1: the same arm on every particle with the lever on, for the seconds (rlx-iter's g4 is the same arm without it).
. "$(dirname "$0")/lib.sh"
arm e0 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_PEER_MEMORY=0" "" 000
arm e1 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_PEER_CHECK=1" "" 000
cmp e0 e1 001
arm p0 8 900 "$J TT_RELION_PEER_MEMORY=0" chips ""
arm p1 8 900 "$J" chips ""
arm p2 8 900 "$J TT_RELION_PEER_CHECK=1" chips ""
for it in 026 027; do cmp p0 p1 $it; cmp p1 p2 $it; done
arm P1 1 1200 "$J" chips ""
rm -f $I/runs/P1/*.mrc
say "chain1 done"
