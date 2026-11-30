#!/bin/bash
# wg2g.sh: one program for up to three page groups (TT_RELION_PAGE_GROUPS, default 3) against one program per 16
# translations (=1), same tree T, through RELION at the job's it004 state: wg2c's arms (chips 16-23, K=4, 3 ranks on
# 16 cores, chip-made pages on) in ABBA order. Arms g3 g1 g1b g3b; the reference is g1. Runs only after wg2a's s1
# leg of the same tree passed against float64.
G=$HOME/rlx-global2; T=${T:?tree}; P=${P:-n}; N=${NAME:-wg2g}; X=$HOME/rlx-full2/relion-xc/build/bin/relion_refine_mpi
sed -n "/armed tree $T /,\$p" $G/wg2a.status | grep -q "gate f04 s1 \[\] PASS" || { echo "$(date -u +%FT%TZ) wg2g: no s1 PASS on $T, no arms" >> $G/$N.status; exit 1; }
cp $G/$T/perf/rlx/global/win.sh $G/win.sh
kv=TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_CHIP_TABLE=1,TT_RELION_SPLAT_AHEAD=32,RELION_BIN=$X
echo "# RLX-GLOBAL2 CHIPS 16-23 (rlx-global2 $(date -u +%FT%H:%MZ)): anx ~/rlx-global2/$T/perf/rlx/global/wg2g.sh, four K=4 RELION arms of ~3 min (it004, it005) under the lease flock, outside every window; touch ~/rlx-global2/STOP ends it." >> $HOME/fleet/HOLDER
G=$G END_AT=${END_AT:-2026-11-29T20:00:00Z} DATA=$HOME/rlx-e2e/full NAME=$N P=$P FROM=03 STATE=$HOME/rlx-global/st/f03 REF=${P}04_g1 TREE=$G/$T \
  ARMS="$(for a in ${A:-g3 g1 g1b g3b}; do printf '%s04_%s 1 %s %s,TT_RELION_PAGE_GROUPS=%s;' $P $a $T $kv ${a:1:1}; done)" bash $G/$T/perf/rlx/global/wg4.sh
