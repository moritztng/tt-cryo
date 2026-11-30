#!/bin/bash
# rlx-iter2 lever 3 on relion-yd (relion-yc + the second follower of a half makes the transform, no wait at the top of an
# iteration). Twins are one binary, TT_RELION_PEER_MEMORY=0 / 1; the seconds are yd on against yc on.
# h0 / h1 / h2: it001 on every 8th particle, CPU, off / on / on + check (deterministic), only before the 06:36Z host window.
# g0 / g1 / g2: it026 + it027 from full5's it025, every 8th particle, chips 16-23, 9 ranks x --j 288, K=1: off, on, on + check.
# o1 / o2 (yc on) between g1 and g3 (yd on): the seconds in ABBA order. f2: it027 + the final iteration, yd on, against chain6's f0.
export LIST=16,17,18,19,20,21,22,23 NR=9
. "$(dirname "$0")/lib.sh"
YC=$I/relion-yc/build/bin/relion_refine_mpi; YD=$I/relion-yd/build/bin/relion_refine_mpi
for i in $(seq 360); do [ -x $YD ] && break; sleep 10; done; sleep 20
[ -x $YD ] || { say "chain10: no relion-yd"; exit 1; }
keep() { grep "TTIT" $I/runs/$1/refine.log > $I/runs/$1.ttit; }
if [ $(date -u +%s) -lt $(date -u -d "${CPU_UNTIL:-2026-11-30T06:15:00Z}" +%s) ]; then
  B=$YD
  arm h0 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_PEER_MEMORY=0" "" 000
  arm h1 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
  arm h2 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_PEER_CHECK=1" "" 000
  cmp h0 h1 001; cmp h1 h2 001; for t in h0 h1 h2; do keep $t; done
else say "chain10: CPU twins skipped, host window"; fi
B=$YD; arm g0 8 900 "$J TT_RELION_PEER_MEMORY=0" chips ""
B=$YD; arm g1 8 900 "$J" chips ""
B=$YC; arm o1 8 900 "$J" chips ""
B=$YC; arm o2 8 900 "$J" chips ""
B=$YD; arm g3 8 900 "$J" chips ""
B=$YD; arm g2 8 900 "$J TT_RELION_PEER_CHECK=1" chips ""
for it in 026 027; do cmp g0 g1 $it; cmp g1 g3 $it; cmp g1 g2 $it; done
for t in g0 g1 o1 o2 g3 g2; do keep $t; rm -f $I/runs/$t/*.mrc; done
B=$YD; arm f2 8 1500 "$J" chips 026
say "cmp f0 f2 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f0/run_data.star $I/runs/f2/run_data.star 2>&1 | tr '\n' ' ')"
say "cmp f1 f2 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f1/run_data.star $I/runs/f2/run_data.star 2>&1 | tr '\n' ' ')"
keep f2; rm -f $I/runs/f2/run_it*_half?_class001.mrc
say "chain10 done"
