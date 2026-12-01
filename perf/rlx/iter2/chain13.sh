#!/bin/bash
# rlx-iter2 lever 4, the chip half maps of stock trim against trim once: chain11's t0 was cut by a window and its
# maps were deleted before t0b could stand in (poses were compared: 0 rows). w0 = TT_RELION_TRIM=1, w1 = one trim per run,
# it026 + it027 from the job's it025, every 8th particle, chips 16-23, 9 ranks x --j 288, K=1, relion-ye.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-ye/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
until grep -q "chain12 done" $S; do [ -e $HOME/fleet/HANDBACK ] && exit 0; sleep 60; done
marm w0 8 900 "$J TT_RELION_TRIM=1" chips ""
marm w1 8 900 "$J" chips ""
for it in 026 027; do cmp w0 w1 $it; done
for t in w0 w1; do keep $t; done
say "chain13 done"
