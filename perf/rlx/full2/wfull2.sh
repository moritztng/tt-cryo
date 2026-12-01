#!/bin/bash
# The second full job: RELION auto-refine of all 105,247 particles (PROTOCOL frozen command, --preread_images dropped on
# the TT side: the stacks are on tmpfs) on all 32 chips, inside rlx-full2's own whole-box window(s). rlx-e2e's wfull.sh
# with the tree, build and switches of wk/rlx-full2.
# usage: START=<epoch> END=<epoch> [TAG=full5] [T=src.18ea0ecc] [B=relion-w] [K=4] [J=288] [EXTRA="K=V K=V"]
#        [FROM=<optimiser.star of a stopped leg>] ./wfull2.sh
# END is the end of the last of this row's back-to-back HOLDER.windows lines. Nothing is killed: it waits up to 10 min
# after START for all 32 nodes to be closed and all 32 leases free, else it refuses. It resets the box first
# (tt-smi -glx_reset, all nodes closed). It stops itself 2 min before END, under 40 GB MemAvailable and at
# ~/fleet/HANDBACK; a stopped leg continues with FROM in a later window (walls then add, and the result says so).
# When the run ends every open line of SLUG (default rlx-full2) in ~/fleet/HOLDER.windows is closed. Lines: S (default
# runs/full2.status).
R=$HOME/rlx-full2; E=$HOME/rlx-e2e; S=${S:-$R/runs/full2.status}; PY=$HOME/fleet/env/bin/python
T=${T:-src.18ea0ecc}; B=${B:-relion-w}; K=${K:-4}; J=${J:-288}; o=$R/runs/${TAG:-full5}
: ${START:?} ${END:?}
LD=/tmp/tt-bio-device-leases; H=$(hostname)
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
opened() { for x in $(seq 0 31); do [ -n "$(cat /proc/driver/tenstorrent/$x/pids 2>/dev/null)" ] && echo -n "node$x "; flock -n $LD/$H-card$x.json true 2>/dev/null || echo -n "lease$x "; done; }
close() { $PY $R/$T/perf/rlx/full3/winclose.py ${SLUG:-rlx-full2} "$1"; }      # the window goes back the minute the work ends
[ -e $o ] && { say "full: $o exists, choose another TAG"; exit 2; }
[ -x $R/$B/build/bin/relion_refine_mpi ] && [ -d $R/$T/tt_relion ] || { say "full: no build $B or tree $T"; close "no build"; exit 2; }
while [ $(date +%s) -lt $START ]; do
  [ -e $HOME/fleet/HANDBACK ] && { say "full: HANDBACK"; exit 0; }
  [ -e $R/STOP ] && { say "full: STOP"; close "called off"; exit 0; }
  sleep 5; done
t=0; while [ -n "$(opened)" ]; do t=$((t + 10)); [ $t -gt 600 ] && { say "full: REFUSED, still taken 10 min into the window: $(opened)"; close "refused, chips taken"; exit 3; }; sleep 10; done
[ $(avail) -ge ${NEED_GB:-420} ] || { say "full: REFUSED, MemAvailable $(avail) GB under ${NEED_GB:-420} (the job peaks near 350 GB RSS and is stopped at 40 left); /dev/shm holds $(df -BG --output=used /dev/shm | tail -1 | tr -dc 0-9) GB"; close "refused, host memory"; exit 3; }
if [ "${RESET:-1}" = 1 ]; then timeout 600 tt-smi -glx_reset > $R/runs/full_reset.log 2>&1; say "tt-smi -glx_reset rc $?"; fi
export RELION_BIN=$R/$B/build/bin/relion_refine_mpi TT_RELION_DIGITS=13 TT_RELION_TABLE_TURNS=${TURNS:-16}
export PYTHONPATH=$R/$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export TT_RELION_PREP=1 TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1
export TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_BATCH_ROWS=1024 TT_RELION_CAND_WINDOW=40
export TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1
export TT_RELION_BACKEND=ttnn TT_METAL_INSPECTOR=0 RLX_CHIPS_PER_RANK=$K RLX_LEASE_DIR=$LD RLX_LEASE_HOST=$H
export TT_RELION_BATCH=32 TT_RELION_BATCH_WAIT_MS=50 TT_RELION_RESIDENT=1 TT_RELION_BATCHLOG=1 TT_RELION_PROFILE=1
export RLX_CHIP_LIST=$(seq -s, 0 31)
unset TT_RELION_MIN_ORI TT_RELION_SPLAT_DEFER
for kv in ${EXTRA:-}; do export "$kv"; done
NR=$(( 32 / K + 1 ))
cd $E/full || exit 2
if [ -n "${FROM:-}" ]; then args="--continue $FROM"
else args="--i full.star --ref emd_2660.map --ini_high 60 --firstiter_cc --auto_refine --split_random_halves --particle_diameter 360 --ctf --flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --norm --scale --pad 2 --sym C1 --low_resol_join_halves 40 --random_seed 0"; fi
mkdir -p $o
say "full job $(basename $o): $T $(cat $R/$T/SHA 2>/dev/null) $B, 32 chips x$K per rank, ranks $NR --j $J, pool ${POOL:-12} batch 32 rows 1024 cand 40 digits 13 table turns $TT_RELION_TABLE_TURNS, prep 1 oz_zig 1 sync_sleep 0.85 kcache 1 stage 1 own_form 1500, direct fold on proj_ahead $TT_RELION_PROJ_AHEAD, extra [${EXTRA:-}], no preread, hugetlb, profile on, from ${FROM:-start}, MemAvailable $(avail) GB, psm $(ls /dev/shm | grep -c '^psm_')"
echo 800 > /proc/self/oom_score_adj
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 setsid timeout -k 60 -s INT $(( END - 120 - $(date +%s) )) $R/$T/perf/rlx/run.sh $o $NR $J \
  $args --dont_combine_weights_via_disc --pool ${POOL:-12} --o $o/run &
p=$!
( echo -e "t\tavail_gb\tload1\tpid\trss_gb\tcomm" > $o/rss.tsv
  while kill -0 $p 2>/dev/null; do
    a=$(avail); t=$(date +%s); l=$(cut -d' ' -f1 /proc/loadavg)
    ps -eo pid,rss,comm,args --no-headers | awk -v t=$t -v a=$a -v l=$l '/relion_refine_mpi|device_server/ && $2 > 262144 {printf "%s\t%s\t%s\t%s\t%.2f\t%s\n", t, a, l, $1, $2/1048576, $3}' >> $o/rss.tsv
    if [ -e $HOME/fleet/HANDBACK ] || [ -e $R/STOP ] || [ $a -lt 40 ]; then
      say "full job stopped: handback, STOP or MemAvailable $a GB; largest others: $(ps -eo rss,pid,comm,args --sort=-rss --no-headers | grep -v 'relion_refine_mpi\|device_server' | head -6 | awk '{printf "%.0fGB pid %s %s %s; ", $1/1048576, $2, $3, $5}')"
      kill -INT -- -$p 2>/dev/null; sleep 20; kill -KILL -- -$p 2>/dev/null; break; fi
    sleep 5
  done ) &
wait $p; rc=$?; grep -q "TTBridge: .* raised\|declined: " $o/refine.log && rc="$rc+FALLBACK"
say "full job rc=$rc wall $(grep Elapsed $o/time.txt | awk '{print $NF}') last $(ls $o | grep _data.star | tail -1); $(grep -h 'Final resolution' $o/refine.log | tail -1)"
close "full job ended rc=$rc"
say "peak rss GB by comm: $(awk -F'\t' 'NR>1{k=$6; if($5>m[k]) m[k]=$5} END{for(k in m) printf "%s %.1f ", k, m[k]}' $o/rss.tsv); sum of rss peak $(awk -F'\t' 'NR>1{s[$1]+=$5} END{for(t in s) if(s[t]>m) m=s[t]; printf "%.0f", m}' $o/rss.tsv) GB; min MemAvailable $(awk -F'\t' 'NR>1&&(m==""||$2<m){m=$2} END{print m}' $o/rss.tsv) GB; load1 $(awk -F'\t' 'NR>1{if(a==""||$3<a)a=$3; if($3>b)b=$3} END{print a "-" b}' $o/rss.tsv); psm $(ls /dev/shm | grep -c '^psm_')"
say "$(awk -F'\t' 'NR==1{next} NF<33{next} {a=1; for(i=2;i<=NF;i++) if($i+0<1200) a=0; if(a) up=1; if(!up) next
  for(i=2;i<=NF;i++){n++; if($i+0<1200) lo++; if(m==""||$i+0<m) m=$i+0}} END{print "aiclk all 32 nodes, from the first sample with all up: samples " n+0 " under1200 " lo+0 " min " m}' $o/aiclk.tsv)"
$PY $R/$T/perf/rlx/iters.py $o/refine.log >> $S 2>&1
grep -h "TT_FATAL\|declined: \|TTBridge: .* raised" $o/refine.log | sort | uniq -c | head -3 >> $S
$PY $R/$T/perf/rlx/ttb.py $o/refine.log 32 >> $S 2>&1
if [ -s $o/run_class001.mrc ]; then
  for m in run_class001.mrc run_half1_class001_unfil.mrc run_half2_class001_unfil.mrc; do
    say "fsc $m vs ref_gpu_full_s0 (no verdict here: the PROTOCOL gate is fsc.py --floor S1 S2 --res=<masked resolution>, after postprocess): $($PY $R/$T/perf/rlx/fsc.py $E/runs/ref_gpu_full_s0/$m $o/$m 2>&1 | tail -1)"
  done
fi
say "wfull2 done ($(basename $o))"
