#!/bin/bash
# rlx-full3, D148: reset-only window. Chip 16 (node 24) hung every device server from 2026-11-29 20:18Z and only a
# whole-box reset clears it. At START: wait up to 10 min for 32 closed nodes, take all 32 lease flocks, tt-smi -glx_reset,
# close the line. Then rlx-global2's float64 replay gate on chip 16 (its tree, one leg of <= 300 s, outside the window).
# usage: START=<epoch> ./wreset.sh        Lines: runs/full3.status. Stop: touch ~/rlx-full2/STOP.
F=$HOME/rlx-full2; S=$F/runs/full3.status; PY=$HOME/fleet/env/bin/python; G=$HOME/rlx-global2; GT=${GT:-src.d2e6884b}
: ${START:?}; LD=/tmp/tt-bio-device-leases; H=$(hostname); D=$(dirname $(readlink -f $0))
say() { echo "$(date -u +%FT%TZ) wreset $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
close() { $PY $D/winclose.py rlx-full3 "$1"; }
stop() { [ -e $HOME/fleet/HANDBACK ] || [ -e $F/STOP ]; }
open() { cat /proc/driver/tenstorrent/*/pids 2>/dev/null; }
while [ $(date +%s) -lt $START ]; do stop && { say "called off before the window"; close "called off"; exit 0; }; sleep 5; done
for t in $(seq 60); do
  ( for c in $(seq 0 31); do exec {fd}>>$LD/$H-card$c.json; flock -n $fd || exit 4; done
    [ -z "$(open)" ] || exit 4
    timeout 600 tt-smi -glx_reset > $F/runs/wreset.log 2>&1; say "tt-smi -glx_reset rc $?" ) && break
  [ $t = 60 ] && { say "REFUSED, still taken 10 min into the window: nodes $(grep -l . /proc/driver/tenstorrent/*/pids 2>/dev/null | cut -d/ -f5 | tr '\n' ' ')"; close "refused, chips taken"; exit 3; }
  sleep 10
done
close "reset ended"
GIVE_UP=$(date -u -d "+7 min" +%FT%TZ) T=$GT CHIP=16 LEGS=s1 timeout 420 bash $G/$GT/perf/rlx/global/wg2a.sh > $F/runs/wreset_gate.out 2>&1
r=$(grep "gate f04 s1" $G/wg2a.status | tail -1)
case "$r" in *"] PASS"*) v="PASS, usable again";; *) v="NOT PASSED, keep arms on 17-23";; esac
[ $(date -d "$(echo "$r" | cut -c1-20)" +%s 2>/dev/null || echo 0) -ge $START ] || { r="no gate line after the reset"; v="NOT GATED, keep arms on 17-23"; }
say "chip 16 gate after reset: $r | node 24 openers now: $(cat /proc/driver/tenstorrent/24/pids 2>/dev/null | tr '\n' ' ')"
echo "# CHIP 16 (node 24) (rlx-full3 $(date -u +%FT%H:%MZ)): whole-box tt-smi -glx_reset done (anx ~/rlx-full2/runs/full3.status, wreset), float64 replay gate on chip 16: $v." >> $HOME/fleet/HOLDER
say "wreset done"
