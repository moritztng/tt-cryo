#!/bin/bash
# rlx-iter2: grades lever 4b (malloc_trim on iter 1 + final only) and lever 9 (parallel M-step & solventFlatten
# 3D loops: windowFourierTransform, MultidimArray::window, coreArrayByArray/Scalar, softMaskOutsideMap bg mean,
# solventFlatten mask build, BackProjector::updateSSNRarrays) in relion-yj against relion-yi (q1, n1, e1).
# Then runs the full-particle arm j1 (EVERY=1, 105,247 particles) for full-size phase timings and jobgaps.py.
export LIST=16,17,18,19,20,21,22,23 NR=9
YI=$HOME/rlx-iter2/relion-yi/build/bin/relion_refine_mpi
YJ=$HOME/rlx-iter2/relion-yj/build/bin/relion_refine_mpi
. "$(dirname "$0")/lib.sh"
say "chain19 starts (levers 4b + 9 in relion-yj)"
[ -x "$YJ" ] || { say "chain19: no relion-yj"; exit 1; }
rm -rf "$I/st/e1"   # stale empty e1 dir from before arm.sh awk fix
while soon 600; do sleep 30; done
B=$YJ; arm r0 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
cmp q1 r0 001; keep r0
B=$YJ; marm r1 8 900 "$J TT_RELION_RECON_TIMES=1" chips ""
B=$YJ; marm r2 8 900 "$J TT_RELION_TRIM=1" chips ""
for it in 026 027; do cmp n1 r1 $it; cmp r1 r2 $it; done
grep -E "RcS|OrD|pad_size|FFTrealDims" $I/runs/r1/refine.log > $I/runs/r1.recon
keep r1; keep r2
B=$YJ; marm e2 8 1500 "$J TT_RELION_RECON_TIMES=1" chips 026
say "cmp e1 e2 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/e1/run_data.star $I/runs/e2/run_data.star 2>&1 | tr "\n" " ")"
say "map e1 e2 final: $($PY $T/perf/rlx/iter2/finalmap.py $I/runs/e1 $I/runs/e2 2>&1 | tr "\n" " ")"
grep -E "RcS|OrD|pad_size|FFTrealDims" $I/runs/e2/refine.log > $I/runs/e2.recon
keep e2
say "chain19 levers 4b+9 graded"
while soon 1200; do sleep 30; done
until [ $(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo) -ge 330 ]; do say "j1 waits: under 330 GB available"; sleep 300; done
B=$YJ; marm j1 1 2400 "$J TT_RELION_RECON_TIMES=1" chips ""
for it in 26 27; do say "jobgaps j1 it$it: $($PY $T/perf/rlx/iter2/jobgaps.py $I/runs/j1/refine.log 1 $it 0.3 16 2>&1 | tail -1)"; done
grep -E "RcS|OrD|pad_size|FFTrealDims" $I/runs/j1/refine.log > $I/runs/j1.recon
grep "^TTJ \|^TTC " $I/runs/j1/refine.log > $I/runs/j1.ttjc; keep j1
say "chain19 done"
