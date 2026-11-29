#!/bin/bash
# rlx-full2 chain4: check of the integration tree with rlx-global's row layout and chip shift (266e3063) and rlx-fill's
# table build (fffef1ee) on top of the flat direct form, switched as the full job will run it. Tree ~/rlx-full2/$T.
# (1) replay of the recorded it026 calls (l26, 320 calls) on chip 16 against float64;
# (2) replay of the job's recorded it004 fine calls (rlx-global rec/f04, 160 calls) on chip 16 against float64;
# (3) RELION arm fa3 on chips 16-23 (K=4, it026 of the job's it025 state, every 8th particle, --j 288, relion-h),
#     compared with rlx-fill's lf10 (flat direct form before this merge);
# (4) RELION arms m04_a, m04_b (K=4, it004 and it005 of the job's it003 state, 16 cores as rlx-global's arms),
#     compared with rlx-global's k04_1 (its own tree, lever on) and f04_0 (before the lever).
# A leg whose chip is leased with its node closed tries again every 30 s. Each leg waits for closed nodes, never inside or within 14 min of a window. touch ~/rlx-full2/STOP ends it.
F=$HOME/rlx-full2; cd $F; S=$F/runs/full2.status; T=${T:?tree dir under ~/rlx-full2}; GG=$HOME/rlx-global
PY=$HOME/fleet/env/bin/python; R=$F/$T/perf/rlx
say() { echo "$(date -u +%FT%TZ) chain4 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T10:00:00Z} +%s)
OWN="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1"
. $R/global/win.sh
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
wait_free() { until { ! inwin && nodes_closed "$@"; }; do
    [ -e $F/STOP ] && { say "STOP"; exit 3; }
    [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }
    sleep 10; done; }
hold() { echo "# RLX-FULL2 $1 (rlx-full2 $(date -u +%FT%H:%MZ)): anx ~/rlx-full2/chain4.sh, $2 under the lease flock; touch ~/rlx-full2/STOP ends the chain after it." >> $HOME/fleet/HOLDER; }
replay_env() { export TT_RELION_BACKEND=ttnn TT_RELION_RESIDENT=1 TT_RELION_BATCH=32 TT_RELION_BATCH_ROWS=1024 TT_RELION_BATCH_WAIT_MS=50 TT_RELION_DIGITS=13
  export TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1 TT_RELION_CAND_WINDOW=40 TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_TABLE_TURNS=4 TT_RELION_BATCHLOG=1
  export $OWN; }
say "armed tree $T $(cat $F/$T/SHA)"
# 1. it026 calls against float64
if [ ! -s $HOME/rlx-bridge/runs/i26_full2_g/replay.jsonl ]; then
  hold "CHIP 16" "one replay leg of <= 170 s"
  for try in $(seq 600); do
    wait_free 24
    ( replay_env; export NOT_AFTER=$END CORES=8
      TO=170 CORE_BASE=32 $R/bridge/replay_chips.sh l26 i26_full2_g "16" --think 0 --limit 320 --warm 64 --threads 96 )
    [ -s $HOME/rlx-bridge/runs/i26_full2_g/replay.jsonl ] && break
    sleep 30
  done
  say "replay i26_full2_g: $(tail -c 700 $HOME/rlx-bridge/runs/i26_full2_g/replay.jsonl 2>&1 | tr '\n' ' ')"
fi
# 2. it004 fine calls against float64
if ! grep -q "chain4 gate f04 \(PASS\|FAIL\) " $S; then
  rec=$(ls $GG/rec/f04/rec.*.pkl | head -1); ref=$GG/rec/f04/ref64.npz
  hold "CHIP 16" "one replay leg of <= 300 s"
  for try in $(seq 600); do
    wait_free 24
    out=$( exec {fd}>/tmp/tt-bio-device-leases/$(hostname)-card16.json; flock -n $fd || exit 3
      printf '{"host":"%s","card":"16","holder":"worker:rlx-full2","pid":%d,"acquired":%d,"released":null}\n' "$(hostname)" $$ "$(date +%s)" >&$fd
      replay_env; export PYTHONPATH=$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$PY
      export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 GLIBC_TUNABLES=glibc.malloc.hugetlb=1
      taskset -c 32-39 bash $R/bridge/replay_gate.sh $rec $ref $F/runs/g04_full2 CHIP=16 TO=300 LIMIT=160 2>&1 | tail -1 )
    case "$out" in PASS*|FAIL\ [CF]*) say "gate f04 $out"; break;; esac
    sleep 30
  done
fi
# 3. it026 through RELION, K=4 on 16-23
ran=0; hold "CHIPS 16-23" "RELION arm fa3 (K=4, it026, <= 7 min)"
for try in $(seq 600); do
  [ -e runs/fa3/run_it026_data.star ] && break
  wait_free 24 25 26 27 28 29 30 31; t0=$(date +%s)
  END=$END LIST=16,17,18,19,20,21,22,23 K=4 J=288 T=../rlx-full2/$T B=relion-h RBIN=$F/relion-h/build/bin/relion_refine_mpi ARMS=fa3 ENV_fa3="$OWN" MAX_S=420 ./lf.sh
  [ -e runs/fa3/run_it026_data.star ] && break
  [ $(( $(date +%s) - t0 )) -gt 60 ] && ran=$((ran + 1))      # it ran and failed, not a refused lease
  [ ${ran:-0} -ge 2 ] && { say "fa3 failed twice, no more tries"; break; }; sleep 30
done
if [ -e runs/fa3/run_it026_data.star ]; then
  for ref in $HOME/rlx-fill/runs/lf10 runs/fa2; do [ -e $ref/run_it026_data.star ] || continue
    echo "cmp $(basename $ref) fa3" >> $S; $PY $R/star_cmp.py $ref/run_it026_data.star runs/fa3/run_it026_data.star >> $S 2>&1
    $PY $R/d32_cmp.py 26 $ref runs/fa3 2>&1 | tail -1 >> $S; done
fi
# 4. it004 and it005 through RELION, K=4 on 16-23, pinned to 16 cores
if [ ! -e runs/m04_b/run_it004_data.star ]; then
  wait_free 24 25 26 27 28 29 30 31; hold "CHIPS 16-23" "two K=4 RELION arms of ~2 min (it004, it005)"
  X="${OWN// /,},RELION_BIN=$F/relion-h/build/bin/relion_refine_mpi"
  G=$F END_AT=$(date -u -d @$END +%FT%TZ) DATA=$HOME/rlx-e2e/full NAME=runs/m04 P=m FROM=03 STATE=$GG/st/f03 REF=$GG/runs/k04_1 ARMS="m04_a 1 $T $X;m04_b 1 $T $X" bash $R/global/wg4.sh
  cat $F/runs/m04.status >> $S
  for a in m04_a m04_b; do [ -e runs/$a/run_it004_data.star ] || continue
    echo "cmp f04_0 $a" >> $S; $PY $R/star_cmp.py $GG/runs/f04_0/run_it004_data.star runs/$a/run_it004_data.star >> $S 2>&1
    $PY $R/d32_cmp.py 04 $GG/runs/f04_0 runs/$a 2>&1 | tail -1 >> $S; done
fi
echo "# RLX-FULL2 (rlx-full2 $(date -u +%FT%H:%MZ)): chain4 ended, nothing of rlx-full2 armed on chips." >> $HOME/fleet/HOLDER
say "done"
