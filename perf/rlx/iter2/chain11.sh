#!/bin/bash
# rlx-iter2 lever 4 on relion-ye (relion-yd + one malloc_trim per run instead of one per iteration on every follower, and
# the c_sums / c_bundle marks inside the followers' close-out). Twins are one binary: TT_RELION_TRIM=1 trims as RELION does.
# k0 / k1: it001 on every 8th particle, CPU, trim every iteration / once.
# t0 t1 t1b t0b: it026 + it027 from full5's it025, every 8th particle, chips 16-23, 9 ranks x --j 288, K=1, ABBA (0 = RELION's trim).
# u003: two global-search iterations from full5's it003, trim once, for the close-out marks.
# Every arm logs the peak resident memory of its ranks: the trim is there to save memory.
export LIST=16,17,18,19,20,21,22,23 NR=9
. "$(dirname "$0")/lib.sh"
B=$I/relion-ye/build/bin/relion_refine_mpi
for i in $(seq 360); do grep -q "Built target refine_mpi" $I/runs/build_ye.log && break; sleep 10; done
grep -q "Built target refine_mpi" $I/runs/build_ye.log || { say "chain11: no relion-ye"; exit 1; }
keep() { grep "TTIT" $I/runs/$1/refine.log > $I/runs/$1.ttit; rm -f $I/runs/$1/run_it???_half?_class001*.mrc; }
marm() { local m=0 r; arm "$@" & local a=$!
  while kill -0 $a 2>/dev/null; do
    r=$(pgrep -f "^$B" | xargs -r ps -o rss= -p | awk '{s += $1} END {print int(s / 1048576)}'); [ "${r:-0}" -gt $m ] && m=$r; sleep 2
  done; wait $a; say "$1 peak resident memory of the ranks $m GB"; }
marm k0 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_TRIM=1" "" 000
marm k1 8 420 "TT_RELION_ITER_CLOCK=1" "" 000
cmp k0 k1 001; keep k0; keep k1
marm t0 8 900 "$J TT_RELION_TRIM=1" chips ""
marm t1 8 900 "$J" chips ""
marm t1b 8 900 "$J" chips ""
marm t0b 8 900 "$J TT_RELION_TRIM=1" chips ""
for it in 026 027; do cmp t0 t1 $it; cmp t1 t1b $it; done
for t in t0 t1 t1b t0b; do keep $t; done
marm u003 8 900 "$J" chips 003; keep u003
say "chain11 done"
