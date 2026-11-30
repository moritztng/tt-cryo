#!/bin/bash
# rlx-late la11.sh: after the one-chip gate lc11.sh (pid $1) ends with a "worst" line, the fused wavg with chip-built
# pages: lt0 lt1 lt3 lt2 at it026 (TT_RELION_WAVG_FUSED unset / 252 / 252 / unset), then lu0 / lu1 at it004 (size
# 152 < 252: the gate must leave it off), chips 16-23, K=4, 3 ranks, tree ~/rlx-late/src.$2, full9's binary.
# touch ~/rlx-late/STOP ends it.
cd $HOME/rlx-late; while kill -0 $1 2>/dev/null; do sleep 20; done
grep -q "^worst" runs/fused_wavg_chip.log || { echo "$(date -u +%FT%TZ) la11 no worst line from the one-chip gate, lt not run" >> runs/late.status; ARMS=""; }
[ -n "${ARMS-x}" ] && T=../rlx-late/src.$2 ARMS="lt0 lt1 lt3 lt2" GIVE_UP=$GIVE_UP ./la1e.sh
T=../rlx-late/src.$2 ARMS="lu0 lu1" GIVE_UP=$GIVE_UP ./la1e.sh
