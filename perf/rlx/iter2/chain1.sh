#!/bin/bash
# rlx-iter2, relion-ya = the job series + relion5-peer-memory. Twins are one binary with TT_RELION_PEER_MEMORY=0 / 1.
# e0 / e1: it001 on every 8th particle, CPU (deterministic: poses and half maps off against on, and the TTPEER lines).
# p0 / p1 / p2: rlx-iter's chip arm (it026 + it027 from full5's it025, every 8th particle, chips 16-23, K=1, 9 ranks x
# --j 288, the job's settings) off, on, and on with TT_RELION_PEER_CHECK=1; p2 against p1 is the rerun noise.
# P1: the same arm on every particle with the lever on, for the seconds (rlx-iter's g4 is the same arm without it).
I=$HOME/rlx-iter2; F=$HOME/rlx-full2; T=$I/src; S=$I/runs/status; PY=$HOME/fleet/env/bin/python
B=$I/relion-ya/build/bin/relion_refine_mpi; J="TT_RELION_WAVG=252 TT_RELION_SPLAT_AHEAD=32 TT_RELION_ITER_CLOCK=1"
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
cmp() { say "cmp $1 $2 it$3: $($PY $T/perf/rlx/star_cmp.py $I/runs/$1/run_it$3_data.star $I/runs/$2/run_it$3_data.star 2>&1 | tr '\n' ' ')"
  say "map $1 $2 it$3: $($PY $T/perf/rlx/wide/mapcmp.py $((10#$3)) $I/runs/$1 $I/runs/$2 2>&1 | tr '\n' ' ')"; }
arm() { local tag=$1 every=$2 max=$3 extra=$4 chips=$5 it=$6
  for try in $(seq 150); do
    env I=$I T=$T TAG=$tag EVERY=$every ${it:+IT=$it} ${chips:+LIST=16,17,18,19,20,21,22,23 K=1} MAX_S=$max RBIN=$B EXTRA="$extra" $T/perf/rlx/iter/arm.sh; rc=$?
    [ $rc = 3 ] || break; sleep 120
  done
  say "$tag arm rc=$rc tries $try peer lines: same $(grep -c 'TTPEER.*same' $I/runs/$tag/refine.log) DIFFERS $(grep -c 'TTPEER.*DIFFERS' $I/runs/$tag/refine.log) fallback $(grep -c 'TT_FATAL\|declined: \|TTBridge: .* raised' $I/runs/$tag/refine.log)"
  $PY $T/perf/rlx/iter/gaps.py $I/runs/$tag 2>&1 | tail -4 >> $S; }
arm e0 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_PEER_MEMORY=0" "" 000
arm e1 8 420 "TT_RELION_ITER_CLOCK=1 TT_RELION_PEER_CHECK=1" "" 000
cmp e0 e1 001
arm p0 8 900 "$J TT_RELION_PEER_MEMORY=0" chips ""
arm p1 8 900 "$J" chips ""
arm p2 8 900 "$J TT_RELION_PEER_CHECK=1" chips ""
for it in 026 027; do cmp p0 p1 $it; cmp p1 p2 $it; done
arm P1 1 1200 "$J" chips ""
rm -f $I/runs/P1/*.mrc
say "chain1 done"
