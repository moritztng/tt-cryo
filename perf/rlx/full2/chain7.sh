#!/bin/bash
# rlx-full2 chain7: it004 and it005 through RELION at --j 288 (m04_j: chips 16-23, K=4, relion-w, pinned to 16 cores,
# the cell of chain4's m04 arms, which ran --j 160). The full job runs one --j for all iterations and the late-local
# lever needs 288; this reads what 288 costs or buys in a global iteration. Compared with m04_a (--j 160, relion-h):
# the wide patches are on in global iterations, so poses are graded at the same-code floor and maps scale-removed.
# Starts when chain6 (pid $1) ends. touch ~/rlx-full2/STOP ends it.
F=$HOME/rlx-full2; cd $F; S=$F/runs/full2.status; T=${T:?tree dir under ~/rlx-full2}; GG=$HOME/rlx-global
PY=$HOME/fleet/env/bin/python; R=$F/$T/perf/rlx
say() { echo "$(date -u +%FT%TZ) chain7 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T12:00:00Z} +%s)
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
[ -e $F/STOP ] && { say "STOP"; exit 3; }
say "armed tree $T $(cat $F/$T/SHA) relion-w --j 288"
X="TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_PROJ_AHEAD=1,RELION_BIN=$F/relion-w/build/bin/relion_refine_mpi"
echo "# RLX-FULL2 CHIPS 16-23 (rlx-full2 $(date -u +%FT%H:%MZ)): anx ~/rlx-full2/chain7.sh, one K=4 RELION arm of <= 4 min (it004, it005 at --j 288) under the lease flock; touch ~/rlx-full2/STOP ends it." >> $HOME/fleet/HOLDER
G=$F J=288 MAX_S=240 END_AT=$(date -u -d @$END +%FT%TZ) DATA=$HOME/rlx-e2e/full NAME=runs/m04j P=m FROM=03 STATE=$GG/st/f03 REF=$F/runs/m04_a ARMS="m04_j 1 $T $X" bash $F/wg4.sh     # the copy of this commit: the stop star and J fix
cat $F/runs/m04j.status >> $S
[ -e runs/m04_j/run_it004_half1_class001.mrc ] && $PY $R/wide/mapcmp.py 4 runs/m04_a runs/m04_j >> $S 2>&1
echo "# RLX-FULL2 (rlx-full2 $(date -u +%FT%H:%MZ)): chain7 ended, nothing of rlx-full2 armed on chips." >> $HOME/fleet/HOLDER
say "done"
