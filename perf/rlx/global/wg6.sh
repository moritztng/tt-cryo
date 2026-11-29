#!/bin/bash
# wg6.sh: float64 reference of an it004 record (RECDIR under rec/, the record arm of wg4.sh; first follower, first 160 calls), then its replay gate on
# chip 20 with TT_RELION_CHIP_SHIFT on and off, tree SRC (src-b; tags get SUFFIX). A reference already there is kept.
# Starts when AFTER_PID is gone; opens nothing near a window.
set -u
G=$HOME/rlx-global; PY=$HOME/fleet/env/bin/python; R=${RECDIR:-g04}; X=${SUFFIX:-}; S=$G/wg6_$R$X.status; T=$G/${SRC:-src-b}; . $G/win.sh
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
END=$(date -d ${END_AT:-2026-11-29T04:40:00Z} +%s)
while kill -0 ${AFTER_PID:-0} 2>/dev/null; do sleep 10; done
rec=$(ls $G/rec/$R/rec.*.pkl 2>/dev/null | head -1); [ -n "$rec" ] || { say "no record"; exit 1; }
ref=$G/rec/$R/ref64.npz
[ -s $ref ] || PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages OMP_NUM_THREADS=1 nice -n 10 timeout 1500 $PY $T/perf/rlx/bridge/ref64.py \
  --rec $rec --out $ref --limit 160 --procs 8 > $G/rec/$R/ref64.log 2>&1
say "ref64 rc=$? $(ls -la $ref 2>/dev/null | awk '{print $5}') bytes"
[ -s $ref ] || exit 1
while inwin || [ "$(fuser /dev/tenstorrent/28 2>/dev/null | wc -w)" != 0 ]; do [ -e $G/STOP ] || [ $(date +%s) -gt $END ] && { say "stop"; exit 0; }; sleep 10; done
for a in "t1$R$X 1" "t0$R$X 0"; do set -- $a
  RECS=$R REC=$rec REF=$ref SRC=${SRC:-src-b} TO=240 bash $G/gate.sh $1 20 "TT_RELION_CHIP_SHIFT=$2 LIMIT=160"; done
say "gates: $(grep "^t[01]$R$X " $G/gate.status | tail -4 | tr '\n' ';')"
