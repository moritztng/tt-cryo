#!/bin/bash
# rlx-iter2: where the M-step goes. full11 spends 48.9 s of its 210 s no-chip wall from the followers' close to the
# leader's M done; rank 1 / 2's reconstruct() is most of it. relion-yg = relion-yf + RELION's own ReconTimer
# (backprojector.cpp, RcS* / OrD* regions) printed on rank 1 when TT_RELION_RECON_TIMES is set. No arithmetic change:
# r1 against n1 must read 0 rows. it026 + it027 from the job's it025, every 8th particle, chips 16-23, 9 ranks x --j 288.
export LIST=16,17,18,19,20,21,22,23 NR=9
YG=$HOME/rlx-iter2/relion-yg/build/bin/relion_refine_mpi
. "$(dirname "$0")/lib.sh"
until grep -q "chain14 done" $S; do [ -e $HOME/fleet/HANDBACK ] && exit 0; sleep 60; done
grep -q "^rc=0" $I/runs/build_yg.log || { say "chain15: no relion-yg"; exit 1; }
B=$YG; arm r1 8 900 "$J TT_RELION_RECON_TIMES=1" chips ""
for it in 026 027; do cmp n1 r1 $it; done
grep -E "RcS|OrD|pad_size|FFTrealDims" $I/runs/r1/refine.log > $I/runs/r1.recon; keep r1
say "chain15 done"
