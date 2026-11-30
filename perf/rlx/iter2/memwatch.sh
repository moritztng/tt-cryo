#!/bin/bash
# One line a second: UTC epoch, MemAvailable GB, memory PSI some/full avg10, and the deltas of the
# vmstat counters that make a first touch slow (direct compaction stalls, direct reclaim scans, THP
# fault fallbacks). Joins the TTIT clock marks by epoch to say whether a slow setup waited on memory.
# usage: memwatch.sh <out.tsv> [seconds]   (stops after <seconds>, default 6 h)
out=${1:?out.tsv}; end=$(( $(date +%s) + ${2:-21600} ))
keys="compact_stall pgscan_direct thp_fault_alloc thp_fault_fallback"
vm() { awk -v k=" $keys " 'index(k," "$1" ") {printf "%s ", $2}' /proc/vmstat; }
echo "epoch avail_gb psi_some10 psi_full10 $keys" > "$out"
prev=($(vm))
while [ $(date +%s) -lt $end ]; do
  sleep 1
  cur=($(vm))
  a=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
  p=$(awk -F'[= ]' '/^some/{s=$3} /^full/{f=$3} END{print s, f}' /proc/pressure/memory)
  d=""; for i in "${!cur[@]}"; do d+=" $(( cur[i] - prev[i] ))"; done
  echo "$(date +%s) $a $p$d" >> "$out"
  prev=("${cur[@]}")
done
