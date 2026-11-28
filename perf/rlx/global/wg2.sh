#!/bin/bash
# wg2.sh (wg1.sh run again after the window, lever on first): grade TT_RELION_CHIP_SHIFT (wk/rlx-global). Replay gates on chip 20, then K=4 RELION arms on chips 16-23 at
# it016/it017 (reference dc2_N, control = dc35b's configuration) and it004/it005, lever off and on.
# Opens nothing inside a whole-box window: waits for flx-galaxy's 23:50Z window to close. Hard stop END.
set -u
G=$HOME/rlx-global; E=$HOME/rlx-e2e; S=$G/wg2.status; PY=$HOME/fleet/env/bin/python; T=$G/src
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
clk() { awk -F"\t" -v L="$2" 'BEGIN{n0=split(L,q,","); for(i=1;i<=n0;i++) want[q[i]+8]=1} NR==1{for(i=2;i<=NF;i++) if($i in want) c[i]=1; next} NF<33{next}
    {a=1; for(i in c) if($i+0<1200) a=0; if(a) up=1; if(!up) next
     for(i in c){n++; if($i+0<1200) lo++; if(m==""||$i+0<m) m=$i+0}} END{print "aiclk samples " n+0 " under1200 " lo+0 " min " m}' $1 2>/dev/null; }
avail() { awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo; }
closed() { for n in "$@"; do [ "$(fuser /dev/tenstorrent/$n 2>/dev/null | wc -w)" = 0 ] || return 1; done; }
W0=$(date -d 2026-11-28T23:50:00Z +%s); W1=$(date -d 2026-11-29T00:20:30Z +%s); END=$(date -d 2026-11-29T01:20:00Z +%s)
# the window and the 20 minutes before it (an arm is at most 8 min and the nodes close 10 min ahead)
inwin() { local t=$(date +%s); [ $t -ge $((W0 - 1200)) ] && [ $t -lt $W1 ] && ! grep "^flx-galaxy 2026-11-28T23:50Z" $HOME/fleet/HOLDER.windows | grep -q "CLOSED EARLY"; }
stop() { [ -e $HOME/fleet/HANDBACK ] || [ -e $G/STOP ] || [ $(date +%s) -gt $END ] || inwin; }

# second launch: after wg1 (it started its arms before the window and is stopped at 23:30Z by a STOP file)
while kill -0 ${WG1_PID:-0} 2>/dev/null || [ $(date +%s) -lt $((W0 - 1170)) ]; do sleep 5; done; rm -f $G/STOP
# before the window: the float64 replay gate of the lever on chip 20, if rlx-fill's arms end in time
while ! closed 28 && [ $(date +%s) -lt $((W0 - 840)) ]; do sleep 5; done
if closed 28 && [ $(date +%s) -lt $((W0 - 840)) ]; then
  NOT_AFTER=$((W0 - 840)) RECS=g16h.rec.3268128 TO=150 bash $G/gate.sh s1pre 20 TT_RELION_CHIP_SHIFT=1; say "pre-window gate: $(tail -2 $G/gate.status | tr '\n' ' ')"
fi
while inwin; do sleep 10; done
say "outside the window"
w=0; while ! closed 24 25 26 27 28 29 30 31 && [ $w -lt 120 ]; do sleep 10; w=$((w + 1)); done
stop && { say "wg2: stop"; exit 0; }
for a in "s1 1" "s0 0"; do set -- $a
  closed 28 && TO=200 bash $G/gate.sh $1 20 TT_RELION_CHIP_SHIFT=$2; done
say "gates: $(grep "^s[01] " $G/gate.status | tail -6 | tr '\n' ';')"

export RLX_LEASE_DIR=/tmp/tt-bio-device-leases RLX_LEASE_HOST=$(hostname)
export RELION_BIN=$E/relion-x/build/bin/relion_refine_mpi GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TT_RELION_PROFILE=1 TT_RELION_DIGITS=13
export PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export TT_RELION_BACKEND=ttnn TT_METAL_INSPECTOR=0 TT_RELION_RESIDENT=1 TT_RELION_BATCHLOG=1
export TT_RELION_BATCH=32 TT_RELION_BATCH_ROWS=1024 TT_RELION_BATCH_WAIT_MS=50
export TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1 TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40
export TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_TABLE_TURNS=4
unset TT_RELION_MIN_ORI TT_RELION_SPLAT_DEFER
LIST=16,17,18,19,20,21,22,23; K=4; J=160; NC=8
export RLX_CHIPS_PER_RANK=$K RLX_CHIP_LIST=$LIST

run_cell() {    # tag, optimiser to continue from, star that ends the arm, max seconds, lever
  local tag=$1 from=$2 stop_star=$3 max_s=$4 o=$G/runs/$1
  stop && { say "$tag skipped: stop"; return 1; }
  w=0; while ! closed 24 25 26 27 28 29 30 31 && [ $w -lt 60 ]; do sleep 10; w=$((w + 1)); done
  closed 24 25 26 27 28 29 30 31 || { say "$tag skipped: chips 16-23 not closed after 10 min"; return 1; }
  rm -rf $o; mkdir -p $o; cd $HOME/rlx/data || return 2
  export TT_RELION_PROFILE_FILE=$o/prof TT_RELION_CHIP_SHIFT=$5
  say "$tag start chips $LIST x$K ranks 3 --j $J --pool 12 shift $5 MemAvailable $(avail) GB"
  setsid timeout -k 30 -s INT $max_s $T/perf/rlx/run.sh $o 3 $J --continue $from --dont_combine_weights_via_disc --pool 12 --o $o/run &
  local p=$!
  while kill -0 $p 2>/dev/null; do
    if [ -e $o/$stop_star ]; then sleep 4; kill -INT -- -$p 2>/dev/null; break; fi
    if stop || [ $(avail) -lt 50 ]; then say "$tag stopped early"; kill -INT -- -$p 2>/dev/null; break; fi
    sleep 2
  done
  wait $p; local rc=$?
  grep -q "TTBridge: .* raised\|declined: \|TT_FATAL" $o/refine.log && rc="$rc+FALLBACK"
  say "$tag rc=$rc wall $(grep Elapsed $o/time.txt | awk "{print \$NF}") stop_star=$([ -e $o/$stop_star ] && echo yes || echo no) $(clk $o/aiclk.tsv $LIST)"
  $PY $T/perf/rlx/iters.py $o/refine.log >> $S 2>&1
  $PY $T/perf/rlx/ttb.py $o/refine.log $NC >> $S 2>&1
  $PY $T/perf/rlx/ttsplit.py $o/refine.log $NC > $o/split.txt 2>&1; tail -12 $o/split.txt >> $S
  grep -h "TT_FATAL\|declined: \|TTBridge: .* raised" $o/refine.log | sort | uniq -c | head -3 >> $S
}
cmp() {   # iteration, reference dir, arm dir
  echo "cmp it$1 $(basename $2) $(basename $3)" >> $S
  $PY $T/perf/rlx/star_cmp.py $2/run_it0$1_data.star $3/run_it0$1_data.star >> $S 2>&1
  $PY $T/perf/rlx/d32_cmp.py $1 $2 $3 2>&1 | tail -1 >> $S
}
D=$HOME/rlx/runs/dev_ref_bh
run_cell b16_1 $D/run_it015_optimiser.star run_it017_data.star 360 1
run_cell b16_0 $D/run_it015_optimiser.star run_it017_data.star 360 0
cmp 16 $E/runs/dc2_N $G/runs/b16_0; cmp 16 $E/runs/dc2_N $G/runs/b16_1
run_cell b04_1 $D/run_it003_optimiser.star run_it005_data.star 480 1
run_cell b04_0 $D/run_it003_optimiser.star run_it005_data.star 480 0
cmp 04 $G/runs/b04_0 $G/runs/b04_1; cmp 04 $D $G/runs/b04_0; cmp 04 $D $G/runs/b04_1
say "wg2 done"
