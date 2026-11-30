#!/bin/bash
# rlx-late la9.sh: after la8.sh (pid $1) ends, the fused wavg ABBA with the hand-out in the bridge (lr0 lr1 lr3 lr2,
# it026, chips 16-23, K=4, 3 ranks): tree ~/rlx-late/src.$2 (wk/rlx-late with wk/rlx-global2 merged), full9's binary.
# touch ~/rlx-late/STOP ends it.
cd $HOME/rlx-late; while kill -0 $1 2>/dev/null; do sleep 20; done
T=../rlx-late/src.$2 ARMS="lr0 lr1 lr3 lr2" GIVE_UP=$GIVE_UP ./la1c.sh
