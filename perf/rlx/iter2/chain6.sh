#!/bin/bash
# rlx-iter2 on relion-yc at the job's rank layout: chips 16-23, 9 ranks x --j 288, K=1. Twins are one binary, lever off / on.
# chain4 + chain5 in one script on the lib.sh that polls for the chips every 2 s (those two ran no arm).
# p0 / p1 / p2: it026 + it027 from full5's it025, every 8th particle: off, on, on + check (p2 against p1 = rerun noise).
# f0 / f1: it027 + the final all-data iteration from full5's it026, every 8th particle, off / on.
# Q0 Q1 Q1b Q0b: the p arm on every particle, off / on / on / off, for the seconds at full size without the drift between arms.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-yc/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
[ -x $B ] || { say "chain6: no relion-yc"; exit 1; }
arm p0 8 900 "$J TT_RELION_PEER_MEMORY=0" chips ""
arm p1 8 900 "$J" chips ""
arm p2 8 900 "$J TT_RELION_PEER_CHECK=1" chips ""
for it in 026 027; do cmp p0 p1 $it; cmp p1 p2 $it; done
arm f0 8 1500 "$J TT_RELION_PEER_MEMORY=0" chips 026
arm f1 8 1500 "$J" chips 026
cmp f0 f1 027
say "cmp f0 f1 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f0/run_data.star $I/runs/f1/run_data.star 2>&1 | tr '\n' ' ')"
for t in f0 f1; do grep "TTIT" $I/runs/$t/refine.log > $I/runs/$t.ttit; ls -la --time-style=+%s.%N $I/runs/$t > $I/runs/$t.ls; rm -f $I/runs/$t/run_it*_half?_class001.mrc; done
for q in Q0 Q1 Q1b Q0b; do
  case $q in Q0*) e="$J TT_RELION_PEER_MEMORY=0";; *) e="$J";; esac
  arm $q 1 1800 "$e" chips ""
  grep "TTIT" $I/runs/$q/refine.log > $I/runs/$q.ttit; rm -f $I/runs/$q/*.mrc
done
say "chain6 done"
