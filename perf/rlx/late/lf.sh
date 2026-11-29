#!/bin/bash
# rlx-late lf.sh (from rlx-fill's): one iteration of the full job's state on every 8th particle through RELION on a
# chip block, the full job's settings. IT=<state iteration> (default 25: the 0.234 deg local search at size 258;
# 3: the global search at image size 152). usage: END=<epoch> ARMS="ld0 ld1" ./lf.sh   extra env: ENV_<arm>="A=1 B=2"
set -u
F=$HOME/rlx-late; R=$HOME/rlx-e2e; S=$F/runs/late.status; PY=$HOME/fleet/env/bin/python; T=${T:-../rlx-late/src}; B=${B:-relion-xc}
IT0=$(printf %03d ${IT:-25}); IT1=$(printf %03d $(( ${IT:-25} + 1 )))
LIST=${LIST:-16,17,18,19}; K=${K:-2}; J=${J:-160}; NC=$(echo $LIST | tr , '\n' | wc -l); NR=$(( NC / K + 1 ))
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
clk() { awk -F"\t" -v L="$2" 'BEGIN{n0=split(L,q,","); for(i=1;i<=n0;i++) want[q[i]+8]=1} NR==1{for(i=2;i<=NF;i++) if($i in want) c[i]=1; next} NF<33{next}
    {a=1; for(i in c) if($i+0<1200) a=0; if(a) up=1; if(!up) next
     for(i in c){n++; if($i+0<1200) lo++; if(m==""||$i+0<m) m=$i+0}} END{print "aiclk samples " n+0 " under1200 " lo+0 " min " m}' $1 2>/dev/null; }
avail() { awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo; }
mkdir -p $F/runs
# the subset state: every 8th particle, the model and sampling files as they are
D=$F/runs/src$IT0
[ -e $D/run_it${IT0}_optimiser.star ] || bash $R/$T/perf/rlx/global/subset.sh ${IT:-25} $D >/dev/null || exit 2
export RLX_LEASE_DIR=/tmp/tt-bio-device-leases RLX_LEASE_HOST=$(hostname)
export RELION_BIN=${RBIN:-$R/$B/build/bin/relion_refine_mpi} GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TT_RELION_PROFILE=1 TT_RELION_DIGITS=13
export PYTHONPATH=$R/$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export TT_RELION_BACKEND=ttnn TT_METAL_INSPECTOR=0 TT_RELION_RESIDENT=1 TT_RELION_BATCHLOG=1
export TT_RELION_BATCH=32 TT_RELION_BATCH_ROWS=1024 TT_RELION_BATCH_WAIT_MS=50
export TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1 TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40
export TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_TABLE_TURNS=4
export RLX_CHIPS_PER_RANK=$K RLX_CHIP_LIST=$LIST
: ${END:?}
cd $R/full || exit 2
for tag in ${ARMS:?}; do
  [ -e $HOME/fleet/HANDBACK ] && { say "lf: HANDBACK"; exit 0; }
  for c in $(echo $LIST | tr , ' '); do for w in $(seq 30); do [ -z "$(cat /proc/driver/tenstorrent/$((c + 8))/pids 2>/dev/null)" ] && break; sleep 2; done; [ -n "$(cat /proc/driver/tenstorrent/$((c + 8))/pids 2>/dev/null)" ] && { say "$tag REFUSED: node $((c + 8)) is open"; exit 3; }; done
  rem=$(( END - $(date +%s) - 30 )); [ $rem -lt 240 ] && { say "$tag skipped: past END"; exit 1; }
  [ $rem -gt ${MAX_S:-900} ] && rem=${MAX_S:-900}
  o=$F/runs/$tag; rm -rf $o; mkdir -p $o
  v=ENV_$tag; extra=${!v:-}; for kv in $extra; do export "$kv"; done
  export TT_RELION_PROFILE_FILE=$o/prof
  say "$tag start chips $LIST x$K ranks $NR --j $J --pool 12 $T $B it$IT1 extra [$extra] rem ${rem}s MemAvailable $(avail) GB"
  setsid timeout -k 30 -s INT $rem $R/$T/perf/rlx/run.sh $o $NR $J --continue $D/run_it${IT0}_optimiser.star --dont_combine_weights_via_disc --pool 12 --o $o/run &
  p=$!
  ( while kill -0 $p 2>/dev/null; do
      if [ -e $o/run_it${IT1}_data.star ]; then sleep 4; kill -INT -- -$p 2>/dev/null; break; fi
      if [ -e $HOME/fleet/HANDBACK ] || [ $(avail) -lt 50 ]; then say "$tag stopped early: handback or memory"; kill -INT -- -$p 2>/dev/null; break; fi
      sleep 2
    done ) &
  wait $p; rc=$?
  grep -q "TTBridge: .* raised\|declined: \|TT_FATAL" $o/refine.log && rc="$rc+FALLBACK"
  say "$tag rc=$rc wall $(grep Elapsed $o/time.txt | awk "{print \$NF}") done=$([ -e $o/run_it${IT1}_data.star ] && echo yes || echo no) $(clk $o/aiclk.tsv $LIST) psm $(ls /dev/shm | grep -c "^psm_")"
  $PY $R/$T/perf/rlx/ttb.py $o/refine.log $NC >> $S 2>&1
  $PY $HOME/rlx-full2/table.py $o/refine.log $NC 1500 $((10#$IT1)) > $o/table.txt 2>&1; grep " all: " $o/table.txt >> $S
  grep -h "TT_FATAL\|declined: \|TTBridge: .* raised" $o/refine.log | sort | uniq -c | head -3 >> $S
  grep -h "backproject \|storeWeightedSums \|oneParticle \|wavg " $o/prof.* 2>/dev/null | head -8 >> $S
  for kv in $extra; do unset "${kv%%=*}"; done
done
say "lf done"
