#!/bin/bash
# wg2c.sh: the direct form's image pages made on the chip against uploaded from the host, through RELION at the job's
# it004 state (rlx-global st/f03, every 8th particle), chips 16-23, K=4, 3 ranks on 16 cores: wg4.sh's arms in ABBA
# order on one tree T with the job's switches (P: the arms' tag letter, NAME: the status file). Runs only after wg2a's s1 leg of the same tree passed against float64.
G=$HOME/rlx-global2; T=${T:?tree}; P=${P:-g}; N=${NAME:-wg2c}; X=$HOME/rlx-full2/relion-xc/build/bin/relion_refine_mpi
grep -q "armed tree $T " $G/wg2a.status || exit 1
until sed -n "/armed tree $T /,\$p" $G/wg2a.status | grep -q "wg2a done"; do [ -e $G/STOP ] && exit 3; sleep 10; done
sed -n "/armed tree $T /,\$p" $G/wg2a.status | grep -q "gate f04 s1 \[\] PASS" || { echo "$(date -u +%FT%TZ) wg2c: no s1 PASS on $T, no arms" >> $G/$N.status; exit 1; }
cp $G/$T/perf/rlx/global/win.sh $G/win.sh
kv=TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_CHIP_TABLE=1,TT_RELION_SPLAT_AHEAD=32,RELION_BIN=$X
echo "# RLX-GLOBAL2 CHIPS 16-23 (rlx-global2 $(date -u +%FT%H:%MZ)): anx ~/rlx-global2/$T/perf/rlx/global/wg2c.sh, four K=4 RELION arms of ~3 min (it004, it005) under the lease flock, outside every window; touch ~/rlx-global2/STOP ends it." >> $HOME/fleet/HOLDER
G=$G END_AT=${END_AT:-2026-11-29T20:00:00Z} DATA=$HOME/rlx-e2e/full NAME=$N P=$P FROM=03 STATE=$HOME/rlx-global/st/f03 REF=${P}04_0 TREE=$G/$T \
  ARMS="$(for a in ${A:-1 0 0b 1b}; do printf '%s04_%s %s %s %s;' $P $a ${a:0:1} $T $kv; done)" bash $G/$T/perf/rlx/global/wg4.sh
