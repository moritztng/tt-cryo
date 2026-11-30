#!/bin/bash
# rlx-iter2 lever 6 on relion-yf (relion-ye + the followers' close-out sum on the big-array threads). The loop that adds a
# rank's backprojected volume into its weighted sums ran on one thread per rank. Each element is added alone, so the bits
# are RELION's. Small: the last follower's close-out is 0.15 s an iteration from it018 on in full10 and 0.4 s in the final
# one; the 0.8-2.5 s of it002-it017 is elsewhere (chain11's u003 splits it).
# m0 / m1: it001 on every 8th particle, CPU, ye / yf. Held while a window line is open or near: CPU arms load the host.
# n0 n1: it026 + it027 from the job's it025, every 8th particle, chips 16-23, 9 ranks x --j 288, K=1, for the c_sums mark.
export LIST=16,17,18,19,20,21,22,23 NR=9
YE=$HOME/rlx-iter2/relion-ye/build/bin/relion_refine_mpi; YF=$HOME/rlx-iter2/relion-yf/build/bin/relion_refine_mpi
. "$(dirname "$0")/lib.sh"
until grep -q "chain13 done" $S; do [ -e $HOME/fleet/HANDBACK ] && exit 0; sleep 60; done
grep -q "^rc=0" $I/runs/build_yf.log || { say "chain14: no relion-yf"; exit 1; }
while soon 600; do sleep 30; done
B=$YE; arm m0 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
B=$YF; arm m1 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
cmp m0 m1 001; keep m0; keep m1
B=$YE; arm n0 8 900 "$J" chips ""
B=$YF; arm n1 8 900 "$J" chips ""
for it in 026 027; do cmp n0 n1 $it; done
for t in n0 n1; do keep $t; done
say "chain14 done"
