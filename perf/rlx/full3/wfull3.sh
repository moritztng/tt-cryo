#!/bin/bash
# The third full job: full2's wfull2.sh on the tree and build of wk/rlx-full3, with this row's status file and window
# lines. Switches against full5: the chip table as before, no PROJ_AHEAD (fill ln1c: no gain), lsum's splat levers on.
# The rank layout of the D130 arms goes in J and EXTRA.
# usage: START=<epoch> END=<epoch> T=src.<sha> [TAG=full6] [B=relion-xc] [J=288] [EXTRA="K=V K=V"] [FROM=...] ./wfull3.sh
: ${T:?tree dir under ~/rlx-full2}
export T S=${S:-$HOME/rlx-full2/runs/full3.status} SLUG=${SLUG:-rlx-full3} TAG=${TAG:-full6} B=${B:-relion-xc}
export EXTRA="TT_RELION_CHIP_TABLE=1 TT_RELION_PROJ_AHEAD=0 TT_RELION_SPLAT_AHEAD=32 ${EXTRA:-}"
exec $(dirname $0)/../full2/wfull2.sh
