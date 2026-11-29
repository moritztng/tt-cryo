#!/bin/bash
# rlx-full2 chain3: check of the integration tree with rlx-fill's flat direct form (43d4cc0e) switched on, as the
# full job will run it. (1) replay of the recorded it026 call stream (l26, 320 calls) on chip 16 against float64;
# (2) one K=4 RELION arm fa2 on chips 16-23, it026 of the full job's it025 state on every 8th particle, --j 288,
#     relion-h, compared with rlx-fill's lf5 (digit path), lf10 (same code, its own build) and this row's fa1 (ef717b8a).
# Each leg waits for closed nodes, never inside or within 14 min of a window. touch ~/rlx-full2/STOP ends it.
F=$HOME/rlx-full2; cd $F; S=$F/runs/full2.status
say() { echo "$(date -u +%FT%TZ) chain3 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T09:00:00Z} +%s)
free_box() { python3 - <<PY
import datetime, os, re, sys
now = datetime.datetime.utcnow()
for l in open(os.path.expanduser("~/fleet/HOLDER.windows")):
    m = re.match(r"(\S+) (\S+Z) (\S+Z)", l)
    if not m or "CLOSED EARLY" in l:
        continue
    a, b = (datetime.datetime.strptime(x, "%Y-%m-%dT%H:%MZ") for x in m.groups()[1:])
    if a - datetime.timedelta(minutes=14) <= now <= b:
        sys.exit(1)
PY
}
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
wait_free() { until { free_box && nodes_closed "$@"; }; do
    [ -e $F/STOP ] && { say "STOP"; exit 3; }
    [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }
    sleep 10; done; }
until grep -q "build h rc=" $S; do [ $(date +%s) -ge $END ] && exit 3; sleep 20; done
grep -q "build h rc=0" $S || { say "no build, stop"; exit 2; }
# 1. replay against float64
if [ ! -s $HOME/rlx-bridge/runs/i26_full2_f/replay.jsonl ]; then
  for try in 1 2 3 4 5 6 7 8; do
    wait_free 24
    echo "# RLX-FULL2 CHIP 16 (rlx-full2 $(date -u +%FT%H:%MZ)): anx ~/rlx-full2/chain3.sh, one replay leg of <= 170 s under the lease flock; touch ~/rlx-full2/STOP ends it." >> $HOME/fleet/HOLDER
    ( export TT_RELION_BACKEND=ttnn TT_RELION_RESIDENT=1 TT_RELION_BATCH=32 TT_RELION_BATCH_ROWS=1024 TT_RELION_BATCH_WAIT_MS=50 TT_RELION_DIGITS=13
      export TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1 TT_RELION_CAND_WINDOW=40 TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_TABLE_TURNS=4 TT_RELION_BATCHLOG=1
      export NOT_AFTER=$END CORES=8 TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1
      TO=170 CORE_BASE=32 $F/src/perf/rlx/bridge/replay_chips.sh l26 i26_full2_f "16" --think 0 --limit 320 --warm 64 --threads 96 )
    [ -s $HOME/rlx-bridge/runs/i26_full2_f/replay.jsonl ] && break
    say "replay try $try got no chip"; sleep 30
  done
  say "replay i26_full2_f: $(tail -c 700 $HOME/rlx-bridge/runs/i26_full2_f/replay.jsonl 2>&1 | tr '\n' ' ')"
fi
# 2. through RELION, K=4 on 16-23
for tag in fa2; do
  for try in 1 2 3 4 5 6 7 8; do
    [ -e runs/$tag/run_it026_data.star ] && break
    wait_free 24 25 26 27 28 29 30 31
    echo "# RLX-FULL2 CHIPS 16-23 (rlx-full2 $(date -u +%FT%H:%MZ)): anx ~/rlx-full2/chain3.sh, RELION arm $tag (K=4, it026, <= 7 min) under the lease flock; touch ~/rlx-full2/STOP ends the chain after it." >> $HOME/fleet/HOLDER
    END=$END LIST=16,17,18,19,20,21,22,23 K=4 J=288 T=../rlx-full2/src B=relion-h RBIN=$F/relion-h/build/bin/relion_refine_mpi ARMS=$tag ENV_fa2="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1" MAX_S=420 ./lf.sh
    [ -e runs/$tag/run_it026_data.star ] || { say "$tag try $try: no it026"; sleep 30; }
  done
done
PY=$HOME/fleet/env/bin/python; R=$F/src/perf/rlx
if [ -e runs/fa2/run_it026_data.star ]; then
  echo "cmp lf5 fa2" >> $S; $PY $R/star_cmp.py $HOME/rlx-fill/runs/lf5/run_it026_data.star runs/fa2/run_it026_data.star >> $S 2>&1
  $PY $R/d32_cmp.py 26 $HOME/rlx-fill/runs/lf5 runs/fa2 2>&1 | tail -1 >> $S
  echo "cmp lf10 fa2" >> $S; $PY $R/star_cmp.py $HOME/rlx-fill/runs/lf10/run_it026_data.star runs/fa2/run_it026_data.star >> $S 2>&1
  $PY $R/d32_cmp.py 26 $HOME/rlx-fill/runs/lf10 runs/fa2 2>&1 | tail -1 >> $S
  echo "cmp fa1 fa2" >> $S; $PY $R/star_cmp.py runs/fa1/run_it026_data.star runs/fa2/run_it026_data.star >> $S 2>&1
  $PY $R/d32_cmp.py 26 runs/fa1 runs/fa2 2>&1 | tail -1 >> $S
fi
echo "# RLX-FULL2 (rlx-full2 $(date -u +%FT%H:%MZ)): chain3 ended." >> $HOME/fleet/HOLDER
say "done"
