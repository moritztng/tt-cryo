#!/bin/bash
# wg6.sh: float64 reference of the it004 record (wg4's arm r04, first follower, first 160 calls), then its replay gate on
# chip 20 with TT_RELION_CHIP_SHIFT on and off, tree src-b. Starts when AFTER_PID is gone; opens nothing near a window.
set -u
G=$HOME/rlx-global; PY=$HOME/fleet/env/bin/python; S=$G/wg6.status; T=$G/src-b; . $G/win.sh
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
END=$(date -d ${END_AT:-2026-11-29T04:40:00Z} +%s)
while kill -0 ${AFTER_PID:-0} 2>/dev/null; do sleep 10; done
rec=$(ls $G/rec/g04/rec.*.pkl 2>/dev/null | head -1); [ -n "$rec" ] || { say "no record"; exit 1; }
ref=$G/rec/g04/ref64.npz
PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages OMP_NUM_THREADS=1 nice -n 10 timeout 1500 $PY $T/perf/rlx/bridge/ref64.py \
  --rec $rec --out $ref --limit 160 --procs 8 > $G/rec/g04/ref64.log 2>&1
say "ref64 rc=$? $(ls -la $ref 2>/dev/null | awk '{print $5}') bytes"
[ -s $ref ] || exit 1
while inwin || [ "$(fuser /dev/tenstorrent/28 2>/dev/null | wc -w)" != 0 ]; do [ -e $G/STOP ] || [ $(date +%s) -gt $END ] && { say "stop"; exit 0; }; sleep 10; done
for a in "t1 1" "t0 0"; do set -- $a
  RECS=g04 REC=$rec REF=$ref SRC=src-b TO=240 bash $G/gate.sh $1 20 "TT_RELION_CHIP_SHIFT=$2 LIMIT=160"; done
say "gates: $(grep "^t[01] " $G/gate.status | tail -4 | tr '\n' ';')"
