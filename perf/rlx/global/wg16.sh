#!/bin/bash
# wg16.sh: the float64 replay gate of a record (RECDIR under rec/, reference ref64.npz already there) on two borrowed chips at once,
# TT_RELION_CHIP_SHIFT on (chip A) and off (chip B), tree SRC. Tries again every 30 s while a chip, its lock or a window is in the way.
set -u
G=$HOME/rlx-global; R=${RECDIR:-f04}; X=${SUFFIX:-c}; S=$G/wg16_$R$X.status; . $G/win.sh
A=(${CHIP_A:-28 20 $HOME/flx/locks/c28}); B=(${CHIP_B:-29 21 $HOME/flx/locks/c29})      # chip, node, owner lock
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
END=$(date -d ${END_AT:-2026-11-29T06:00:00Z} +%s)
rec=$(ls $G/rec/$R/rec.*.pkl | head -1); ref=$G/rec/$R/ref64.npz; [ -s $ref ] || { say "no reference"; exit 1; }
ok() { grep -q "^$1 $R .* \(PASS\|FAIL\) " $G/gate.status; }
leg() { ok $1 || NODE=$3 LOCK=$4 RECS=$R REC=$rec REF=$ref SRC=${SRC:-src-c} TO=${TO:-300} bash $G/gate.sh $1 $2 "TT_RELION_CHIP_SHIFT=$5 LIMIT=160"; }
: > $S
until ok t1$R$X && ok t0$R$X; do
  [ -e $G/STOP ] || [ $(date +%s) -gt $END ] && { say "stop"; exit 0; }
  if inwin; then sleep 30; continue; fi
  leg t1$R$X ${A[@]} 1 & leg t0$R$X ${B[@]} 0 & wait; sleep 30
done
say "gates: $(grep "^t[01]$R$X $R " $G/gate.status | tail -2 | tr '\n' ';')"
