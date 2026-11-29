#!/bin/bash
# wg2p.sh: relion5-pool-even through RELION at the job's it004 state, chips 16-23 as 5 ranks x K=2 (two followers per
# half set, which end up to a whole job apart), one binary (BIN), the lever off (TT_RELION_POOL_EVEN=0)
# and on in ABBA order, job switches, tree T. wg4.sh waits for closed nodes and for no window; cmp against p04_0.
G=$HOME/rlx-global2; T=${T:?tree}; P=${P:-p}; BIN=${BIN:-$G/relion-xp/relion_refine_mpi_xp}
kv=TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_CHIP_TABLE=1,TT_RELION_SPLAT_AHEAD=32,RELION_BIN=$BIN
cp $G/$T/perf/rlx/global/win.sh $G/win.sh
echo "# RLX-GLOBAL2 CHIPS 16-23 (rlx-global2 $(date -u +%FT%H:%MZ)): ~/rlx-global2/$T/perf/rlx/global/wg2p.sh, four RELION arms of ~1 min (it004, it005; 5 ranks, K=2) under the lease flock, outside every window; touch ~/rlx-global2/STOP ends it." >> $HOME/fleet/HOLDER
G=$G END_AT=${END_AT:-2026-11-29T20:00:00Z} DATA=$HOME/rlx-e2e/full NAME=${NAME:-wg2p} P=$P FROM=03 STATE=$HOME/rlx-global/st/f03 REF=${P}04_0 TREE=$G/$T K=${K:-2} RANKS=${RANKS:-5} \
  ARMS="${P}04_1 1 $T $kv;${P}04_0 1 $T $kv,TT_RELION_POOL_EVEN=0;${P}04_0b 1 $T $kv,TT_RELION_POOL_EVEN=0;${P}04_1b 1 $T $kv" bash $G/$T/perf/rlx/global/wg4.sh
echo "# RLX-GLOBAL2 CHIPS 16-23 released (rlx-global2 $(date -u +%FT%H:%MZ)): wg2p ended." >> $HOME/fleet/HOLDER
