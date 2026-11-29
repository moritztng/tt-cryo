#!/bin/bash
# wg4.sh: the 7.5 deg iteration at the full job's host budget. An 8-chip arm on a free 64-core host reads 15.5 chip-ms per
# particle with TT_RELION_CHIP_SHIFT off or on (wg2), the 32-chip job 35.7: the job has 2 cores per chip, the arm 8. These
# A second launch (NAME, TREE, P, AFTER_PID, REF) runs the same arms on another tree behind the first. These
# arms pin RELION and its chip servers to 16 cores (CORES), lever on and off in ABBA order, then one unpinned arm records
# it004 for replay (TT_RELION_RECORD). Opens nothing inside or 15 min ahead of any open line of HOLDER.windows. Hard stop END.
set -u
G=$HOME/rlx-global; E=$HOME/rlx-e2e; N=${NAME:-wg4}; S=$G/$N.status; PY=$HOME/fleet/env/bin/python; T=${TREE:-$G/src}; P=${P:-c}
CORES=${CORES:-48-63}
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
clk() { awk -F"\t" -v L="$2" 'BEGIN{n0=split(L,q,","); for(i=1;i<=n0;i++) want[q[i]+8]=1} NR==1{for(i=2;i<=NF;i++) if($i in want) c[i]=1; next} NF<33{next}
    {a=1; for(i in c) if($i+0<1200) a=0; if(a) up=1; if(!up) next
     for(i in c){n++; if($i+0<1200) lo++; if(m==""||$i+0<m) m=$i+0}} END{print "aiclk samples " n+0 " under1200 " lo+0 " min " m}' $1 2>/dev/null; }
avail() { awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo; }
closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
END=$(date -d ${END_AT:-2026-11-29T03:30:00Z} +%s)
. $G/win.sh
stop() { [ -e $HOME/fleet/HANDBACK ] || [ -e $G/STOP ] || [ $(date +%s) -gt $END ]; }
# busy share of CORES since the last call (everything that ran there, not only this arm)
cores() { awk -v r=$CORES 'BEGIN{split(r,q,"-")} /^cpu[0-9]/{c=substr($1,4)+0; if(c>=q[1]&&c<=q[2]){t+=$2+$3+$4+$5+$6+$7+$8+$9; i+=$5+$6}} END{print t, i}' /proc/stat; }
share() { local a=($CS) b=($(cores)); CS="${b[*]}"; awk -v t=$((b[0]-a[0])) -v i=$((b[1]-a[1])) 'BEGIN{printf "cores_busy %.2f", t ? 1-i/t : 0}'; }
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
leasefree() { local c; for c in ${LIST//,/ }; do flock -n $RLX_LEASE_DIR/$RLX_LEASE_HOST-card$c.json true || return 1; done; }   # no other row holds a lease while it loads with the nodes still closed

run_cell() {    # tag, optimiser to continue from, star that ends the arm, max seconds, lever, cores ("" = all), tree, K=V,K=V for this arm
  local tag=$1 from=$2 stop_star=$3 max_s=$4 o=$G/runs/$1 T=${7:-$T}
  export PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages
  while inwin || ! closed 24 25 26 27 28 29 30 31 || ! leasefree; do stop && break; sleep 1; done
  stop && { say "$tag skipped: stop"; return 1; }
  rm -rf $o; mkdir -p $o; cd ${DATA:-$HOME/rlx/data} || return 2     # DATA: where the STATE's particle paths resolve
  export TT_RELION_PROFILE_FILE=$o/prof TT_RELION_CHIP_SHIFT=$5
  CS=$(cores); say "$tag start chips $LIST x$K ranks 3 --j $J --pool 12 shift $5 cores ${6:-all} ${8:-} MemAvailable $(avail) GB"
  setsid env ${8:+${8//,/ }} ${6:+taskset -c $6} timeout -k 30 -s INT $max_s $T/perf/rlx/run.sh $o 3 $J --continue $from --dont_combine_weights_via_disc --pool 12 --o $o/run &
  local p=$!
  while kill -0 $p 2>/dev/null; do
    if [ -e $o/$stop_star ]; then sleep 4; kill -INT -- -$p 2>/dev/null; break; fi
    if stop || inwin || [ $(avail) -lt 50 ]; then say "$tag stopped early"; kill -INT -- -$p 2>/dev/null; break; fi
    sleep 2
  done
  wait $p; local rc=$?
  grep -q "TTBridge: .* raised\|declined: \|TT_FATAL" $o/refine.log && rc="$rc+FALLBACK"
  say "$tag rc=$rc wall $(grep Elapsed $o/time.txt | awk "{print \$NF}") stop_star=$([ -e $o/$stop_star ] && echo yes || echo no) $(clk $o/aiclk.tsv $LIST) $(share)"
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
D=${STATE:-$HOME/rlx/runs/dev_ref_bh}        # STATE: a directory of subset.sh (the full job's own iteration 3)
FROM=${FROM:-03}                             # the iteration the arms continue from: they run FROM+1 and FROM+2, cmp grades FROM+1
: >> $S; say "$N armed cores $CORES tree $(basename $T)"
[ -z "${AFTER_PID:-}" ] || while kill -0 $AFTER_PID 2>/dev/null; do sleep 10; done   # never kill -0 0: that is this process group
# ARMS: "tag lever [tree [K=V,K=V]]" per arm, in run order; the first lever-off arm of the first tree is the reference unless REF names one
ARMS=${ARMS:-"${P}04_1 1;${P}04_0 0;${P}04_0b 0;${P}04_1b 1"}
IFS=";" read -ra AR <<< "$ARMS"
for a in "${AR[@]}"; do set -- $a
  for try in $(seq 60); do      # a refused lease (another row is loading with the nodes still closed) ends in under a second: again
    run_cell $1 $D/run_it0${FROM}_optimiser.star run_it$(printf %03d $((10#$FROM + 2)))_data.star ${MAX_S:-900} $2 "$CORES" ${3:+$G/$3} ${4:-}
    grep -q "^TTB" $G/runs/$1/refine.log 2>/dev/null && break; stop && break; sleep 2; done; done
R=${REF:-${P}04_0}; case $R in /*) ;; *) R=$G/runs/$R;; esac      # REF: an arm's tag or a run directory
for a in "${AR[@]}"; do set -- $a; [ $G/runs/$1 = $R ] || cmp $(printf %02d $((10#$FROM + 1))) $R $G/runs/$1; done
if [ -z "${REF:-}" ]; then      # it004 recorded for replay: the first calls of every follower, lever off, unpinned
  mkdir -p $G/rec/${P}04; rm -f $G/rec/${P}04/*; export TT_RELION_RECORD=$G/rec/${P}04 TT_RELION_RECORD_N=${RECORD_N:-1500}
  run_cell r04 $D/run_it003_optimiser.star run_it004_data.star 480 0
  say "rec $(du -sh $G/rec/${P}04 | cut -f1) $(ls $G/rec/${P}04 | wc -l) files"
fi
say "$N done"
