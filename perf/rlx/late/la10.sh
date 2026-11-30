#!/bin/bash
# rlx-late la10.sh: after la9.sh (pid $1) ends, the fused wavg at the job's other extreme: lu0 / lu1 at it004 (size 152 < 252,
# so TT_RELION_WAVG_FUSED=252 must leave it off): tree ~/rlx-late/src.$2, full9's binary. touch ~/rlx-late/STOP ends it.
cd $HOME/rlx-late; while kill -0 $1 2>/dev/null; do sleep 20; done
T=../rlx-late/src.$2 ARMS="lu0 lu1" GIVE_UP=$GIVE_UP ./la1d.sh
