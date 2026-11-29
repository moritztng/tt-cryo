#!/bin/bash
# wg3.sh: after wg2, the corner-table probe on chip 20 under its lease, AICLK sampled. Hard stop 01:25Z.
G=$HOME/rlx-global; c=20; node=28; END=$(date -d 2026-11-29T01:25:00Z +%s)
while ! grep -q "wg2 done\|wg2: stop" $G/wg2.status 2>/dev/null; do [ $(date +%s) -gt $END ] && exit 0; sleep 10; done
[ -e $G/STOP ] || [ -e $HOME/fleet/HANDBACK ] && exit 0
[ "$(fuser /dev/tenstorrent/$node 2>/dev/null | wc -w)" = 0 ] || { echo "probe_table: node $node busy" >> $G/wg2.status; exit 3; }
exec {fd}>/tmp/tt-bio-device-leases/$(hostname)-card$c.json
flock -n $fd || { echo "probe_table: chip $c leased" >> $G/wg2.status; exit 3; }
( exec {fd}>&-; while :; do echo "$(date +%s) $(cat /sys/class/tenstorrent/tenstorrent\!$node/tt_aiclk)"; sleep 1; done > $G/aiclk_table.tsv ) & S=$!
export PYTHONPATH=$G/src:$HOME/fleet/env/lib/python3.10/site-packages TT_METAL_INSPECTOR=0
TT_VISIBLE_DEVICES=$c timeout -k 10 -s INT 240 taskset -c 32-39 $HOME/fleet/env/bin/python $G/src/perf/rlx/resident/probe_table_chip.py > $G/probe_table.log 2>&1
echo "$(date -u +%FT%TZ) probe_table rc=$? $(grep -c '^{' $G/probe_table.log) lines, aiclk $(sort -k2 -n $G/aiclk_table.tsv | awk '{print $2}' | uniq -c | tr '\n' ' ')" >> $G/wg2.status
kill $S
