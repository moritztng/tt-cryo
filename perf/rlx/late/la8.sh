#!/bin/bash
# rlx-late la8.sh: after la1.sh (pid $1) ends, rerun whatever it left of the lq ABBA, then the hand-out PNNP at it026
# (ln0 ln1 ln3 ln2) on chips 16-23, K=4, 3 ranks, tree and binary of rlx-full3 77d4aa96. touch ~/rlx-late/STOP ends it.
cd $HOME/rlx-late; while kill -0 $1 2>/dev/null; do sleep 20; done
left=""; for a in lq0 lq1 lq3 lq2; do [ -e runs/$a/run_it026_data.star ] || left="$left $a"; done
[ -n "$left" ] && T=../rlx-late/src.fe58d354 ARMS="$left" GIVE_UP=$GIVE_UP ./la1b.sh
T=../rlx-full2/src.77d4aa96 ARMS="ln0 ln1 ln3 ln2" GIVE_UP=$GIVE_UP ./la1b.sh
