#!/bin/bash
# rlx-full3, before a full job: build B against build A (relion-$A, relion-$B under ~/rlx-full2), same tree, on rlx-iter's
# chip arm: it026 + it027 from full5's it025 state, every 8th particle, K=1, one rank per chip of LIST + the leader,
# --j 288, chip wavg from 252. RELION wants an odd rank count with split halves, so LIST is six or eight chips (default
# 18-23; chip 16 hung 2026-11-29 20:18Z until the next glx_reset). Waits for prejob.sh, retries while the chips are
# taken. Pose rows B against A per iteration go to runs/full3.status.
# usage: T=src.<sha> [A=xi B=xj] [LIST=18,...,23] ./joined.sh
F=$HOME/rlx-full2; S=$F/runs/full3.status; PY=$HOME/fleet/env/bin/python; T=${T:?}; A=${A:-xi}; B=${B:-xj}; I=$F/xj
LIST=${LIST:-18,19,20,21,22,23}; NR=$(( $(echo $LIST | tr , '\n' | wc -l) + 1 ))
say() { echo "$(date -u +%FT%TZ) joined $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
[ $((NR % 2)) = 1 ] || { say "REFUSED: $NR ranks, needs an odd count"; exit 2; }
for i in $(seq 120); do tail -n 40 $S | grep -q "prejob done" && break; sleep 30; done
for b in $A $B; do
  for try in $(seq 150); do
    I=$I T=$F/$T TAG=j_$b EVERY=8 LIST=$LIST NR=$NR K=1 MAX_S=900 RBIN=$F/relion-$b/build/bin/relion_refine_mpi \
      EXTRA="TT_RELION_WAVG=252 TT_RELION_SPLAT_AHEAD=32 TT_RELION_ITER_CLOCK=1" $F/$T/perf/rlx/iter/arm.sh; rc=$?
    # taken chips: arm.sh exits 3 on an open node, the ranks exit on a held lease (arm.sh itself then returns 0)
    [ $rc = 3 ] || grep -q "is leased by someone else" $I/runs/j_$b/refine.log || break; sleep 120
  done
  say "j_$b arm rc=$rc tries $try: $(grep " j_$b " $I/runs/status | grep "rc=" | tail -1 | cut -d' ' -f3-)"
  grep -A1 " j_$b rc=" $I/runs/status | grep aiclk | tail -1 >> $S
  grep -c "TT_FATAL\|declined: \|TTBridge: .* raised" $I/runs/j_$b/refine.log | sed "s/^/j_$b fallback lines /" >> $S
  $PY $F/$T/perf/rlx/iter/gaps.py $I/runs/j_$b 2>&1 | tail -4 >> $S
done
for it in 026 027; do
  say "cmp j_$A j_$B it$it: $($PY $F/$T/perf/rlx/star_cmp.py $I/runs/j_$A/run_it${it}_data.star $I/runs/j_$B/run_it${it}_data.star 2>&1 | tr '\n' ' ')"
done
rm -f $I/runs/j_$A/*.mrc $I/runs/j_$B/*.mrc
say "done"
