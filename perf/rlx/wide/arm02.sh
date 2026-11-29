#!/bin/bash
# arm02.sh <tag> <relion_refine_mpi> [max seconds, 1200]: the it002 cell of the full job on chips 16-23 with a
# given RELION build, to read the host cost of the weighted sums in a RELION-called run. Same configuration as the
# reference arm dc37 (3 ranks x --j 160, K=4, 105,247 particles, continues full2's it001), graded against it.
# Opens nothing while a whole-box window is booked within its own time cap plus 12 minutes, waits 10 minutes for closed nodes, stops
# itself 12 minutes before a window, on HANDBACK, on a STOP file or under 50 GB of free memory.
# Env: W (work dir, default ~/rlx-wide), E (the reference runs and bridge source, default ~/rlx-e2e), SRC (src-x),
# CPUS (a taskset list for RELION and the chip servers; 16 threads for 8 chips is the full job's 64 for 32).
set -u
tag=${1:?tag}; BIN=${2:?relion_refine_mpi}; max_s=${3:-1200}
W=${W:-$HOME/rlx-wide}; E=${E:-$HOME/rlx-e2e}; T=$E/${SRC:-src-x}; S=$W/runs/$tag.status; PY=$HOME/fleet/env/bin/python; o=$W/runs/$tag
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
clk() { awk -F"\t" -v L="$2" 'BEGIN{n0=split(L,q,","); for(i=1;i<=n0;i++) want[q[i]+8]=1} NR==1{for(i=2;i<=NF;i++) if($i in want) c[i]=1; next} NF<33{next}
    {a=1; for(i in c) if($i+0<1200) a=0; if(a) up=1; if(!up) next
     for(i in c){n++; if($i+0<1200) lo++; if(m==""||$i+0<m) m=$i+0}} END{print "aiclk samples " n+0 " under1200 " lo+0 " min " m}' $1 2>/dev/null; }
avail() { awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo; }
closed() { for n in 24 25 26 27 28 29 30 31; do [ "$(fuser /dev/tenstorrent/$n 2>/dev/null | wc -w)" = 0 ] || return 1; done; }
# a booked window that is open or starts within $1 seconds
window() { local now=$(date +%s) lead=$1 row a b rest; while read -r row a b rest; do
    case "$a" in 20??-*) ;; *) continue;; esac; case "$rest" in *"CLOSED EARLY"*) continue;; esac
    [ $(date -d "$a" +%s) -le $((now + lead)) ] && [ $(date -d "$b" +%s) -gt $now ] && return 0
  done < $HOME/fleet/HOLDER.windows; return 1; }
stop() { [ -e $HOME/fleet/HANDBACK ] || [ -e $W/STOP ] || window 720; }

: > $S
window $((max_s + 720)) && { say "$tag refused: a whole-box window starts before the arm could end"; exit 1; }
w=0; while ! closed && [ $w -lt 60 ]; do sleep 10; w=$((w + 1)); done
closed || { say "$tag refused: chips 16-23 not closed after 10 min"; exit 1; }

export RLX_LEASE_DIR=/tmp/tt-bio-device-leases RLX_LEASE_HOST=$(hostname)
export RELION_BIN=$BIN GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TT_RELION_PROFILE=1 TT_RELION_DIGITS=13
export PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export TT_RELION_BACKEND=ttnn TT_METAL_INSPECTOR=0 TT_RELION_RESIDENT=1 TT_RELION_BATCHLOG=1
export TT_RELION_BATCH=32 TT_RELION_BATCH_ROWS=1024 TT_RELION_BATCH_WAIT_MS=50
export TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1 TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40
export TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_TABLE_TURNS=4
unset TT_RELION_MIN_ORI TT_RELION_SPLAT_DEFER
LIST=16,17,18,19,20,21,22,23
export RLX_CHIPS_PER_RANK=4 RLX_CHIP_LIST=$LIST

rm -rf $o; mkdir -p $o; cd $E/full || exit 2
export TT_RELION_PROFILE_FILE=$o/prof
say "$tag start chips $LIST x4 ranks 3 --j 160 --pool 12 bin $BIN cpus ${CPUS:-all} max ${max_s}s MemAvailable $(avail) GB"
setsid ${CPUS:+taskset -c $CPUS} timeout -k 30 -s INT $max_s $T/perf/rlx/run.sh $o 3 160 \
  --continue $E/runs/full2/run_it001_optimiser.star --dont_combine_weights_via_disc --pool 12 --o $o/run &
p=$!
( echo -e "t\tavail_gb\tload1\tpid\trss_gb" > $o/rss.tsv
  while kill -0 $p 2>/dev/null; do
    a=$(avail)
    ps -eo pid,rss,comm,args --no-headers | awk -v t=$(date +%s) -v a=$a -v l=$(cut -d" " -f1 /proc/loadavg) -v tag="runs/$tag/" '$3=="relion_refine_m" && index($0, tag) && $2>262144 {printf "%s\t%s\t%s\t%s\t%.2f\n", t, a, l, $1, $2/1048576}' >> $o/rss.tsv
    if [ -e $o/run_it002_data.star ]; then sleep 4; kill -INT -- -$p 2>/dev/null; break; fi
    if stop || [ $a -lt 50 ]; then say "$tag stopped early: window, handback, STOP or MemAvailable $a GB"; kill -INT -- -$p 2>/dev/null; break; fi
    sleep 2
  done ) &
wait $p; rc=$?
grep -q "TTBridge: .* raised\|declined: \|TT_FATAL" $o/refine.log && rc="$rc+FALLBACK"
say "$tag rc=$rc wall $(grep Elapsed $o/time.txt | awk '{print $NF}') it002=$([ -e $o/run_it002_data.star ] && echo yes || echo no) peak_relion_rss=$(awk -F"\t" 'NR>1 && $5>m{m=$5} END{printf "%.2f", m+0}' $o/rss.tsv)GB min_avail=$(awk -F"\t" 'NR>1 && (m==""||$2<m){m=$2} END{print m+0}' $o/rss.tsv)GB $(clk $o/aiclk.tsv $LIST) open nodes now: $(closed && echo none || echo SOME)"
$PY $T/perf/rlx/iters.py $o/refine.log >> $S 2>&1
$PY $T/perf/rlx/ttb.py $o/refine.log 8 >> $S 2>&1
$PY $(dirname $0)/../ttsplit.py $o/refine.log 8 > $o/split.txt 2>&1; tail -12 $o/split.txt >> $S
if [ -e $o/run_it002_data.star ]; then
  $PY $T/perf/rlx/star_cmp.py $E/runs/dc37_T/run_it002_data.star $o/run_it002_data.star >> $S 2>&1
  $PY $T/perf/rlx/d32_cmp.py 2 $E/runs/dc37_T $o 2>&1 | tail -1 >> $S
fi
grep -h "rank_pid\|oneParticle\|storeWeightedSums\|TTPROF wavg\|backproject\|shared_splat\|TTPROF n_" $o/prof.* >> $S 2>/dev/null
say "$tag done"
