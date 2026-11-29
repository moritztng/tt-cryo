# rlx-iter2 arms on anx (sourced): relion-ya = the job series + relion5-peer-memory, on rlx-iter's arm.sh.
# arm TAG EVERY MAX_S "ENV" chips|"" [IT]; cmp A B IT: pose rows and half maps of run B against run A.
LIST=${LIST:-18,19,20,21,22,23}; NR=${NR:-7}   # default 6 chips, 7 ranks (RELION needs an odd count); the job's layout is LIST=16,...,23 NR=9
I=$HOME/rlx-iter2; F=$HOME/rlx-full2; T=$I/src; S=$I/runs/status; PY=$HOME/fleet/env/bin/python
B=${B:-$I/relion-ya/build/bin/relion_refine_mpi}; J="TT_RELION_WAVG=252 TT_RELION_SPLAT_AHEAD=32 TT_RELION_ITER_CLOCK=1"
say() { echo "$(date -u +%FT%TZ) $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
cmp() { say "cmp $1 $2 it$3: $($PY $T/perf/rlx/star_cmp.py $I/runs/$1/run_it$3_data.star $I/runs/$2/run_it$3_data.star 2>&1 | tr '\n' ' ')"
  say "map $1 $2 it$3: $($PY $T/perf/rlx/wide/mapcmp.py $((10#$3)) $I/runs/$1 $I/runs/$2 2>&1 | tr '\n' ' ')"; }
arm() { local tag=$1 every=$2 max=$3 extra=$4 chips=$5 it=$6
  for try in $(seq 150); do
    while [ $(df --output=avail -BG / | tail -1 | tr -dc 0-9) -lt 80 ]; do say "$tag waits: / under 80 GB free"; sleep 600; done
    env I=$I T=$T TAG=$tag EVERY=$every ${it:+IT=$it} ${chips:+LIST=$LIST K=1} NR=$NR MAX_S=$max RBIN=$B EXTRA="$extra" $T/perf/rlx/iter/arm.sh; rc=$?
    grep -q "^rc=3" $I/runs/$tag/rc 2>/dev/null && rc=3   # run.sh lost a chip lease to another row's arm: arm.sh still exits 0
    [ $rc = 3 ] || break; sleep 120
  done
  say "$tag arm rc=$rc tries $try peer lines: same $(grep -c 'TTPEER.*same' $I/runs/$tag/refine.log) DIFFERS $(grep -c 'TTPEER.*DIFFERS' $I/runs/$tag/refine.log) fallback $(grep -c 'TT_FATAL\|declined: \|TTBridge: .* raised' $I/runs/$tag/refine.log)"
  $PY $T/perf/rlx/iter/gaps.py $I/runs/$tag 2>&1 | tail -4 >> $S; }
