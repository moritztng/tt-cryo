# rlx-iter2 arms on anx (sourced): relion-ya = the job series + relion5-peer-memory, on rlx-iter's arm.sh.
# arm TAG EVERY MAX_S "ENV" chips|"" [IT]; cmp A B IT: pose rows and half maps of run B against run A.
LIST=${LIST:-18,19,20,21,22,23}; NR=${NR:-7}   # default 6 chips, 7 ranks (RELION needs an odd count); the job's layout is LIST=16,...,23 NR=9
I=$HOME/rlx-iter2; F=$HOME/rlx-full2; T=$I/src; S=$I/runs/status; PY=$HOME/fleet/env/bin/python
B=${B:-$I/relion-ya/build/bin/relion_refine_mpi}; J="TT_RELION_WAVG=252 TT_RELION_SPLAT_AHEAD=32 TT_RELION_ITER_CLOCK=1"
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
cmp() { say "cmp $1 $2 it$3: $($PY $T/perf/rlx/star_cmp.py $I/runs/$1/run_it$3_data.star $I/runs/$2/run_it$3_data.star 2>&1 | tr '\n' ' ')"
  say "map $1 $2 it$3: $($PY $T/perf/rlx/wide/mapcmp.py $((10#$3)) $I/runs/$1 $I/runs/$2 2>&1 | tr '\n' ' ')"; }
# soon S: a window line of HOLDER.windows is open or starts within S seconds. chipsfree MAX_S: the chips of LIST are closed
# and no window comes before the arm can end. The other rows' arms poll every 3 s; arm.sh's own 120 s retry never won a
# gap (chain4 ran nothing in 3 h). arm.sh stops a chip arm that a later-booked window would meet (soon 120).
soon() { local now=$(date +%s) n a b rest
  while read -r n a b rest; do case "$a" in 20*T*Z) ;; *) continue;; esac; case "$rest" in *"CLOSED EARLY"*) continue;; esac
    [ $now -ge $(($(date -d $a +%s) - $1)) ] && [ $now -lt $(date -d $b +%s) ] && return 0
  done < $HOME/fleet/HOLDER.windows; return 1; }
export -f soon
chipsfree() { local c; for c in ${LIST//,/ }; do [ -z "$(cat /proc/driver/tenstorrent/$((c + 8))/pids 2>/dev/null)" ] || return 1; done
  ! soon $(($1 + 120)); }
arm() { local tag=$1 every=$2 max=$3 extra=$4 chips=$5 it=$6
  for try in $(seq 150); do
    while [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -lt 80 ]; do say "$tag waits: / under 80 GB free"; sleep 600; done
    [ -n "$chips" ] && until chipsfree $max; do [ -e $HOME/fleet/HANDBACK ] && break; sleep 2; done
    env I=$I T=$T TAG=$tag EVERY=$every ${it:+IT=$it} ${chips:+LIST=$LIST K=1} NR=$NR MAX_S=$max RBIN=$B EXTRA="$extra" $T/perf/rlx/iter/arm.sh; rc=$?
    grep -q "^rc=3" $I/runs/$tag/rc 2>/dev/null && rc=3   # run.sh lost a chip lease to another row's arm: arm.sh still exits 0
    tail -4 $S | grep -q " $tag stopped: window" && rc=3   # a window booked mid-arm cut it (chain11's t0 was lost this way)
    [ $rc = 3 ] || break; sleep 5
  done; sleep 20   # another row's arm takes the chips next
  say "$tag arm rc=$rc tries $try peer lines: same $(grep -c 'TTPEER.*same' $I/runs/$tag/refine.log) DIFFERS $(grep -c 'TTPEER.*DIFFERS' $I/runs/$tag/refine.log) fallback $(grep -c 'TT_FATAL\|declined: \|TTBridge: .* raised' $I/runs/$tag/refine.log)"
  $PY $T/perf/rlx/iter/gaps.py $I/runs/$tag 2>&1 | tail -4 >> $S; }
# keep TAG: the clock lines of an arm, its per-iteration half maps deleted. marm: arm, and the peak resident memory of its ranks.
keep() { grep "TTIT" $I/runs/$1/refine.log > $I/runs/$1.ttit; rm -f $I/runs/$1/run_it???_half?_class001*.mrc; }
marm() { local m=0 r; arm "$@" & local a=$!
  while kill -0 $a 2>/dev/null; do
    r=$(pgrep -f "^$B" | xargs -r ps -o rss= -p | awk '{s += $1} END {print int(s / 1048576)}'); [ "${r:-0}" -gt $m ] && m=$r; sleep 2
  done; wait $a; say "$1 peak resident memory of the ranks $m GB"; }
