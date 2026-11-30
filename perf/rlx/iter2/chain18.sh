#!/bin/bash
# rlx-iter2: replaces chains 12-17. Lever 5 dropped (v1 / v1b peak 136 GB vs v0 109, over the 20 GB bar); lever 4 needs no
# maps (no gain on 32 chips, the job keeps TRIM=1). Levers 6 + 8 are graded as one stack in relion-yi (yf = ye + lever 6,
# yg + reconstruct timer, yh + TTJ lines, yi + lever 8): CPU twins it001 ye / yi, chip twins it026 + it027 ye / yi (yi also
# prints the reconstruct timer), final iteration yi against f2. Then the rank-idle arm j1 with all particles.
export LIST=16,17,18,19,20,21,22,23 NR=9
YE=$HOME/rlx-iter2/relion-ye/build/bin/relion_refine_mpi; YI=$HOME/rlx-iter2/relion-yi/build/bin/relion_refine_mpi
. "$(dirname "$0")/lib.sh"
say "chain18 starts (chains 12-17 stopped, see its header)"
for t in v0 v1 v1b f0 f1 f1b f2 h0 h1 h2; do keep $t; done
while soon 1200; do sleep 30; done
[ -x $I/relion-yh/build/bin/relion_refine_mpi ] || bash $I/runs/build_yh.sh > $I/runs/build_yh.log 2>&1
grep -q "^rc=0" $I/runs/build_yh.log || { say "chain18: no relion-yh"; exit 1; }
while soon 1200; do sleep 30; done
bash $I/runs/build_yi.sh > $I/runs/build_yi.log 2>&1
grep -q "^rc=0" $I/runs/build_yi.log || { say "chain18: no relion-yi"; exit 1; }
while soon 600; do sleep 30; done
B=$YE; arm m0 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
B=$YI; arm q1 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
cmp m0 q1 001; keep m0; keep q1
B=$YE; arm n0 8 900 "$J" chips ""
B=$YI; arm n1 8 900 "$J TT_RELION_RECON_TIMES=1" chips ""
for it in 026 027; do cmp n0 n1 $it; done
grep -E "RcS|OrD|pad_size|FFTrealDims" $I/runs/n1/refine.log > $I/runs/n1.recon; keep n0; keep n1
B=$YI; arm e1 8 1500 "$J" chips 026
say "cmp f2 e1 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f2/run_data.star $I/runs/e1/run_data.star 2>&1 | tr "\n" " ")"
say "map f2 e1 final: $($PY $T/perf/rlx/iter2/finalmap.py $I/runs/f2 $I/runs/e1 2>&1 | tr "\n" " ")"
keep e1
say "chain18 levers 6+8 graded"
while soon 1200; do sleep 30; done
until [ $(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo) -ge 330 ]; do say "j1 waits: under 330 GB available"; sleep 300; done
B=$YI; marm j1 1 2400 "$J" chips ""
for it in 26 27; do say "jobgaps j1 it$it: $($PY $T/perf/rlx/iter2/jobgaps.py $I/runs/j1/refine.log 1 $it 0.3 16 2>&1 | tail -1)"; done
grep "^TTJ \|^TTC " $I/runs/j1/refine.log > $I/runs/j1.ttjc; keep j1
say "chain18 done"
