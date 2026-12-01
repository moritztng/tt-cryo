#!/bin/bash
# rlx-iter2 lever 8: the bundle step (copy of the reference into the float array + backprojector zero) on the big-array
# threads. full12 it028: x_setup -> x_bundle 5.9-7.6 s on every follower, 0.3-0.8 s at size 256. q0 / q1: CPU twins it001
# (yh / yi, bits). e1: yi, it027 + the final iteration on chips 16-23, against f2 (yd, chain10) for rows and x_bundle.
export LIST=16,17,18,19,20,21,22,23 NR=9
YH=$HOME/rlx-iter2/relion-yh/build/bin/relion_refine_mpi; YI=$HOME/rlx-iter2/relion-yi/build/bin/relion_refine_mpi
. "$(dirname "$0")/lib.sh"
until grep -q "chain16 done\|chain16: no relion-yh" $S; do [ -e $HOME/fleet/HANDBACK ] && exit 0; sleep 60; done
while soon 1200; do sleep 30; done
bash $I/runs/build_yi.sh > $I/runs/build_yi.log 2>&1
grep -q "^rc=0" $I/runs/build_yi.log || { say "chain17: no relion-yi"; exit 1; }
while soon 600; do sleep 30; done
B=$YH; arm q0 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
B=$YI; arm q1 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
cmp q0 q1 001; keep q0; keep q1
B=$YI; arm e1 8 1500 "$J" chips 026
say "cmp f2 e1 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f2/run_data.star $I/runs/e1/run_data.star 2>&1 | tr "\n" " ")"
say "map f2 e1 final: $($PY $T/perf/rlx/iter2/finalmap.py $I/runs/f2 $I/runs/e1 2>&1 | tr "\n" " ")"
keep e1
say "chain17 done"
