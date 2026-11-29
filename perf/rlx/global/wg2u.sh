#!/bin/bash
# wg2u.sh: guest chips (TT_RELION_GUEST) through RELION at the job's it004 state, off and on in ABBA order, same tree T,
# RELION's own jobs. Defaults give 7 ranks x K=1 on chips 18-23 with jobs of 480 particles: three followers a half set
# and ~14 jobs each half, the 32-chip job's ratio of job to half set. wg4.sh waits for closed nodes and for no window.
G=$HOME/rlx-global2; T=${T:?tree}; P=${P:-u}; X=$HOME/rlx-full2/relion-xc/build/bin/relion_refine_mpi
kv=TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_CHIP_TABLE=1,TT_RELION_SPLAT_AHEAD=32,RELION_BIN=$X
cp $G/$T/perf/rlx/global/win.sh $G/win.sh
G=$G END_AT=${END_AT:?} DATA=$HOME/rlx-e2e/full NAME=${NAME:-wg2u} P=$P FROM=03 STATE=$HOME/rlx-global/st/f03 REF=${P}04_0 TREE=$G/$T \
  LIST=${LIST:-18,19,20,21,22,23} K=${K:-1} RANKS=${RANKS:-7} J=${J:-80} POOL=${POOL:-6} \
  ARMS="${P}04_1 1 $T $kv,TT_RELION_GUEST=1;${P}04_0 1 $T $kv;${P}04_0b 1 $T $kv;${P}04_1b 1 $T $kv,TT_RELION_GUEST=1" bash $G/$T/perf/rlx/global/wg4.sh
