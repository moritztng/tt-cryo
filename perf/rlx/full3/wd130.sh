#!/bin/bash
# rlx-full3, D130: rank threads against chip-server cores on the full job's 32-chip layout (9 ranks, K=4). Each arm is
# one iteration of full5's own state (--continue from its it003 or it025 optimiser, all 105,247 particles), stopped when
# the iteration's data.star is written, inside this row's whole-box window. Layouts: --j 288 (the job), --j 144,
# TT_RELION_NICE=19, servers pinned to 16 cores with the ranks on the other 48. The first arm of a shape also pays the
# programs a new source tree builds (slow_excess_s). Per arm: E wall, busy share, chip-ms per particle by term,
# AICLK min over the 32 nodes, load1, pose rows against full5's own iteration.
# D136: a tag that starts with f is a final-iteration arm (--continue from the last optimiser before convergence): it runs
# to RELION's own exit and keeps its maps.
# An arm's K=V list may hold TREE=src.<sha>: the arm then runs that tree's tt_relion and run.sh (same RELION build),
# and MEM=<GB>: the arm is skipped when less host memory is available at its start.
# usage: START=<epoch> END=<epoch> T=src.<sha> [ARMS="tag:it:j:cap[:K=V...] ..."] ./wd130.sh     Lines: runs/full3.status.
R=$HOME/rlx-full2; E=$HOME/rlx-e2e; S=${S:-$R/runs/full3.status}; PY=$HOME/fleet/env/bin/python
: ${START:?} ${END:?}; T=${T:?tree dir under ~/rlx-full2}; K=4
LD=/tmp/tt-bio-device-leases; H=$(hostname)
say() { echo "$(date -u +%FT%TZ) d130 $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
opened() { for x in $(seq 0 31); do [ -n "$(cat /proc/driver/tenstorrent/$x/pids 2>/dev/null)" ] && echo -n "node$x "; flock -n $LD/$H-card$x.json true 2>/dev/null || echo -n "lease$x "; done; }
close() { $PY $R/$T/perf/rlx/full3/winclose.py ${SLUG:-rlx-full3} "$1"; }
stop() { [ -e $HOME/fleet/HANDBACK ] || [ -e $R/STOP ]; }
while [ $(date +%s) -lt $START ]; do stop && { say "called off before the window"; close "called off"; exit 0; }; sleep 5; done
# relion-x (wide + lsum's splat levers) only if its it026 arm fx1 read 0 changed pose rows against fa5; else the job's build
if [ -z "${B:-}" ]; then
  B=relion-w
  [ "$(grep -A4 '^cmp fa5 fx1' $R/runs/full2.status | grep -c 'Angle.* differ 0 ')" = 3 ] && B=relion-x
  # relion-xc = relion-x + lsum's sums-chip (batched chip wavg behind TT_RELION_WAVG, off unless an arm sets it; lc0 read 0 pose rows)
  [ $B = relion-x ] && [ -x $R/relion-xc/build/bin/relion_refine_mpi ] && B=relion-xc
fi
[ -x $R/$B/build/bin/relion_refine_mpi ] && [ -d $R/$T/tt_relion ] || { say "no build $B or tree $T"; close "no build"; exit 2; }
t=0; while [ -n "$(opened)" ]; do t=$((t + 10)); [ $t -gt 600 ] && { say "REFUSED, still taken 10 min into the window: $(opened)"; close "refused, chips taken"; exit 3; }; sleep 10; done
timeout 600 tt-smi -glx_reset > $R/runs/d130_reset.log 2>&1; say "tt-smi -glx_reset rc $? tree $T $(cat $R/$T/SHA) build $B"
export RELION_BIN=$R/$B/build/bin/relion_refine_mpi TT_RELION_DIGITS=13 TT_RELION_TABLE_TURNS=${TURNS:-16}
export PYTHONPATH=$R/$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export TT_RELION_PREP=1 TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1
export TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_BATCH_ROWS=1024 TT_RELION_CAND_WINDOW=40
export TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_CHIP_TABLE=1
export TT_RELION_BACKEND=ttnn TT_METAL_INSPECTOR=0 RLX_CHIPS_PER_RANK=$K RLX_LEASE_DIR=$LD RLX_LEASE_HOST=$H
export TT_RELION_BATCH=32 TT_RELION_BATCH_WAIT_MS=50 TT_RELION_RESIDENT=1 TT_RELION_BATCHLOG=1 TT_RELION_PROFILE=1
export RLX_CHIP_LIST=$(seq -s, 0 31) GLIBC_TUNABLES=glibc.malloc.hugetlb=1
[ $B != relion-w ] && export TT_RELION_SPLAT_AHEAD=32
unset TT_RELION_MIN_ORI TT_RELION_SPLAT_DEFER TT_RELION_PROJ_AHEAD      # fill ln1c: no gain from PROJ_AHEAD, 0 pose rows either way
cd $E/full || exit 2
arm() {     # arm <tag> <iteration before> <--j> <cap s> [K=V ...]
  local tag=$1 it=$2 j=$3 cap=$4; shift 4
  local o=$R/runs/$tag n=$(printf %03d $((10#$it + 1))) rem=$(( END - 90 - $(date +%s) ))
  local tr=$T bin=$B mem=0 pool=${POOL:-12} kv; for kv in "$@"; do [ "${kv%%=*}" = TREE ] && tr=${kv#TREE=}; [ "${kv%%=*}" = BIN ] && bin=${kv#BIN=}; [ "${kv%%=*}" = MEM ] && mem=${kv#MEM=}; [ "${kv%%=*}" = POOL ] && pool=${kv#POOL=}; done      # TREE=src.<sha>, BIN=relion-<tag>: per-arm overrides
  stop && { say "$tag: STOP or HANDBACK"; return 1; }
  [ -e $o ] && { say "$tag: exists, skipped"; return 0; }
  [ $rem -lt $cap ] && { say "$tag skipped: ${rem}s left, needs $cap"; return 0; }
  [ $(avail) -lt $mem ] && { say "$tag skipped: MemAvailable $(avail) GB, needs $mem"; return 0; }      # MEM=<GB>: skip rather than meet the 40 GB guard mid-arm
  t=0; while [ -n "$(opened)" ]; do t=$((t + 2)); [ $t -gt 90 ] && { say "$tag: chips not closed: $(opened)"; return 1; }; sleep 2; done
  mkdir -p $o
  say "$tag start it$n --j $j --pool $pool [$*] MemAvailable $(avail) GB"
  env "$@" RELION_BIN=$R/$bin/build/bin/relion_refine_mpi PYTHONPATH=$R/$tr:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PROFILE_FILE=$o/prof setsid timeout -k 30 -s INT $cap $R/$tr/perf/rlx/run.sh $o 9 $j \
    --continue $R/runs/full5/run_it${it}_optimiser.star --dont_combine_weights_via_disc --pool $pool --o $o/run &
  local p=$!
  ( while kill -0 $p 2>/dev/null; do
      if [ ${tag:0:1} != f ] && [ -e $o/run_it${n}_data.star ]; then sleep 4; kill -INT -- -$p 2>/dev/null; break; fi
      if stop || [ $(avail) -lt 40 ]; then say "$tag stopped early: STOP, handback or memory"; kill -INT -- -$p 2>/dev/null; break; fi
      echo "$(date +%s) $(cut -d' ' -f1 /proc/loadavg)" >> $o/load.txt; sleep 2
    done ) &
  wait $p; local rc=$?
  grep -q "TTBridge: .* raised\|declined: \|TT_FATAL" $o/refine.log && rc="$rc+FALLBACK"
  say "$tag rc=$rc wall $(grep Elapsed $o/time.txt | awk '{print $NF}') done=$([ -e $o/run_it${n}_data.star ] && echo yes || echo no) $(awk -F'\t' 'NR==1{next} NF<33{next} {a=1; for(i=2;i<=NF;i++) if($i+0<1200) a=0; if(a) up=1; if(!up) next
    for(i=2;i<=NF;i++){c++; if($i+0<1200) lo++; if(m==""||$i+0<m) m=$i+0}} END{print "aiclk samples " c+0 " under1200 " lo+0 " min " m}' $o/aiclk.tsv) load1 during $(sort -k2 -n $o/load.txt | awk '{v[NR]=$2} END{print v[1] "-" v[NR] " median " v[int((NR+1)/2)]}')"
  $PY $R/$T/perf/rlx/iters.py $o/refine.log 2>&1 | tail -2 >> $S
  $PY $R/$T/perf/rlx/ttb.py $o/refine.log 32 2>&1 | grep "^estep" | head -2 >> $S
  $PY $R/$T/perf/rlx/ttsplit.py $o/refine.log 32 2>&1 | head -4 >> $S
  grep -h "storeWeightedSums \|oneParticle " $o/prof.* 2>/dev/null | head -4 >> $S
  grep -h "TT_FATAL\|declined: \|TTBridge: .* raised" $o/refine.log | sort | uniq -c | head -3 >> $S
  if [ -e $o/run_it${n}_data.star ]; then
    echo "cmp full5 $tag it$n" >> $S; $PY $R/$T/perf/rlx/star_cmp.py $R/runs/full5/run_it${n}_data.star $o/run_it${n}_data.star 2>&1 | grep "rows\|Angle\|Origin\|Significant" >> $S
  fi
  [ ${tag:0:1} = f ] || rm -f $o/run_it*_half?_class001*.mrc $o/run_it*_class001*.mrc      # the maps are not graded here; the data.star stays
}
PIN="TT_RELION_SERVER_CPUS=0-15 RLX_RANK_CPUS=16-63"
say "armed $(basename $R/$T) $B window to $(date -u -d @$END +%H:%MZ)"
if [ -n "${ARMS:-}" ]; then for a in $ARMS; do arm ${a//:/ }; done
else
  arm a04_288  003 288 300
  arm a04_144  003 144 300
  arm a04_n19  003 288 300 TT_RELION_NICE=19
  arm a04_pin  003 288 300 $PIN
  arm a04_288b 003 288 300
  arm a26_288  025 288 540
  [ $B = relion-xc ] && arm a26_wavg 025 288 540 TT_RELION_WAVG=1      # D133: batched chip wavg against this window's base
  arm a26_144  025 144 540
  arm a26_n19  025 288 540 TT_RELION_NICE=19
  arm a26_pin  025 288 540 $PIN
  arm a26_288b 025 288 540
  [ $B = relion-xc ] && arm a26_wavgb 025 288 540 TT_RELION_WAVG=1
fi
close "D130 arms ended"
say "wd130 done"
