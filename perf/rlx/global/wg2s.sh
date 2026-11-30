#!/bin/bash
# wg2s.sh: repeats of one tree T through RELION at a later state of the job (STATE: a subset.sh directory, FROM: its
# iteration), chips 16-23, K=4, 3 ranks on 16 cores as wg2c: where the chip-ms and the ranks' CPU (TTPROF) go at that
# shape. A: the arms' suffixes, KV: extra K=V,K=V for every arm. The first arm is the reference of the others.
G=$HOME/rlx-global2; T=${T:?tree}; P=${P:?tag letter}; FROM=${FROM:?iteration}; N=${NAME:-wg2s}; X=$HOME/rlx-full2/relion-xc/build/bin/relion_refine_mpi
sed -n "/armed tree $T /,\$p" $G/wg2a.status | grep -q "gate f04 s1 \[\] PASS" || { echo "$(date -u +%FT%TZ) wg2s: no s1 PASS on $T, no arms" >> $G/$N.status; exit 1; }
cp $G/$T/perf/rlx/global/win.sh $G/win.sh
kv=TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_CHIP_TABLE=1,TT_RELION_SPLAT_AHEAD=32,RELION_BIN=$X${KV:+,$KV}
set -- ${A:-a b}
echo "# RLX-GLOBAL2 CHIPS 16-23 (rlx-global2 $(date -u +%FT%H:%MZ)): anx ~/rlx-global2/$T/perf/rlx/global/wg2s.sh, $# K=4 RELION arms of ~4 min (it0$((10#$FROM + 1)), it0$((10#$FROM + 2))) under the lease flock, outside every window; touch ~/rlx-global2/STOP ends it." >> $HOME/fleet/HOLDER
G=$G END_AT=${END_AT:-2026-11-29T20:00:00Z} DATA=$HOME/rlx-e2e/full NAME=$N P=$P FROM=$FROM STATE=${STATE:?state dir} REF=${P}${FROM}_$1 TREE=$G/$T \
  ARMS="$(for a in "$@"; do printf '%s%s_%s 1 %s %s;' $P $FROM $a $T $kv; done)" bash $G/$T/perf/rlx/global/wg4.sh
