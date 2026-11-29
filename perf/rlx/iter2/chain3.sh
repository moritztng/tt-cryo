#!/bin/bash
# rlx-iter2 on relion-yc (the job series + relion5-peer-memory), chips 18-23 (chip 16 is hung), 7 ranks x --j 288, K=1. Twins are one binary, lever off / on.
# p0 / p1 / p2: it026 + it027 from full5's it025, every 8th particle: off, on, on + check (p2 against p1 = rerun noise).
# f0 / f1: it027 + the final all-data iteration from full5's it026, every 8th particle, off / on.
# Q0 / Q1: the p arm on every particle, off / on, for the seconds at full size.
B=$HOME/rlx-iter2/relion-yc/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
for i in $(seq 360); do grep -q "^rc=" $I/runs/build_yc.log 2>/dev/null && break; sleep 10; done
[ -x $B ] || { say "chain3: no relion-yc"; exit 1; }
arm p0 8 900 "$J TT_RELION_PEER_MEMORY=0" chips ""
arm p1 8 900 "$J" chips ""
arm p2 8 900 "$J TT_RELION_PEER_CHECK=1" chips ""
for it in 026 027; do cmp p0 p1 $it; cmp p1 p2 $it; done
arm f0 8 1500 "$J TT_RELION_PEER_MEMORY=0" chips 026
arm f1 8 1500 "$J" chips 026
cmp f0 f1 027
say "cmp f0 f1 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f0/run_data.star $I/runs/f1/run_data.star 2>&1 | tr '\n' ' ')"
for t in f0 f1; do grep "TTIT" $I/runs/$t/refine.log > $I/runs/$t.ttit; ls -la --time-style=+%s.%N $I/runs/$t > $I/runs/$t.ls; rm -f $I/runs/$t/run_it*_half?_class001.mrc; done
arm Q0 1 1800 "$J TT_RELION_PEER_MEMORY=0" chips ""
rm -f $I/runs/Q0/*.mrc
arm Q1 1 1800 "$J" chips ""
rm -f $I/runs/Q1/*.mrc
say "chain3 done"
