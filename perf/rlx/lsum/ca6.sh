#!/bin/bash
# rlx-lsum ca6.sh: it026 through RELION on chips 16-23 (K=4, 3 ranks, --j 288) of the job it025 state, as la0 / lh2,
# tree ~/rlx-lsum/src, binary ~/rlx-lsum/relion-r, with the chip wavg sent many particles per request.
# lb1: TT_RELION_WAVG=1 at the defaults (32 particles or 100 ms); lb2: 64 particles or 250 ms. Compared with la0
# (pose rows, half maps) and timed by TTPROF. Each arm waits for closed nodes, never inside or within 15 min of a
# window. touch ~/rlx-lsum/STOP ends it.
L=$HOME/rlx-lsum; cd $L; S=$L/runs/lsum.status; PY=$HOME/fleet/env/bin/python; R=$L/src/perf/rlx
say() { echo "$(date -u +%FT%TZ) ca6 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T16:00:00Z} +%s)
OWN="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1 TT_RELION_SPLAT_AHEAD=32 TT_RELION_WAVG=1 TT_RELION_BATCHLOG=1"
. $HOME/rlx-full2/win.sh
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
wait_free() { until { ! inwin && nodes_closed "$@"; }; do
    [ -e $L/STOP ] && { say STOP; exit 3; }; [ -e $HOME/fleet/HANDBACK ] && { say HANDBACK; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }; sleep 10; done; }
say "armed arms [${ARMS:-lb1 lb2}] src $(md5sum src/tt_relion/relion.py | cut -c1-8)"
for a in ${ARMS:-lb1 lb2}; do
  extra="$OWN"
  [ $a = lb2 ] && extra="$OWN TT_RELION_WAVG_BATCH=64 TT_RELION_WAVG_WAIT_MS=250"
  echo "# RLX-LSUM CHIPS 16-23 (rlx-lsum $(date -u +%FT%H:%MZ)): anx ~/rlx-lsum/ca6.sh, RELION arm $a (K=4, it026, <= 7 min) under the lease flock, waits for closed nodes and the end of any window; touch ~/rlx-lsum/STOP ends it." >> $HOME/fleet/HOLDER
  ran=0
  for try in $(seq 2000); do
    [ -e runs/$a/run_it026_data.star ] && break
    wait_free 24 25 26 27 28 29 30 31; t0=$(date +%s)
    env END=$END LIST=16,17,18,19,20,21,22,23 K=4 J=288 T=../rlx-lsum/src B=relion-r RBIN=$L/relion-r/build/bin/relion_refine_mpi ARMS=$a "ENV_$a=$extra" MAX_S=420 ./lf.sh
    [ -e runs/$a/run_it026_data.star ] && break
    [ $(( $(date +%s) - t0 )) -gt 60 ] && ran=$((ran + 1))
    [ $ran -ge 2 ] && { say "$a failed twice, no more tries"; break; }; sleep 30
  done
  if [ -e runs/$a/run_it026_data.star ]; then
    for ref in runs/la0 runs/lh2; do [ -e $ref/run_it026_data.star ] || continue
      echo "cmp $(basename $ref) $a" >> $S; $PY $R/star_cmp.py $ref/run_it026_data.star runs/$a/run_it026_data.star >> $S 2>&1
      $PY $R/d32_cmp.py 26 $ref runs/$a 2>&1 | tail -1 >> $S; done
    grep -h "TTPROF.*\(oneParticle\|storeWeightedSums\| wavg \| backproject \)" runs/$a/prof* 2>/dev/null | tail -12 >> $S
    grep -h "TTWAVG\|wavgShells" runs/$a/refine.log runs/$a/*.err 2>/dev/null | tail -12 >> $S
    echo "TTW requests $(grep -h "^TTW " runs/$a/* 2>/dev/null | awk '{n++; s+=$3; o+=$4; p+=$5} END {if (n) printf "%d s %.1f orientations/request %.1f particles/request %.1f", n, s, o/n, p/n}')" >> $S
  else
    tail -5 runs/$a/refine.log 2>/dev/null | cut -c1-300 >> $S; grep -h "Traceback\|Error\|declined" -A3 runs/$a/* 2>/dev/null | head -20 | cut -c1-300 >> $S
  fi
done
echo "# RLX-LSUM (rlx-lsum $(date -u +%FT%H:%MZ)): ca6.sh ended, nothing of rlx-lsum armed on chips." >> $HOME/fleet/HOLDER
say done
