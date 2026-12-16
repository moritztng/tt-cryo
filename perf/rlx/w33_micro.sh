#!/usr/bin/env bash
# micro.sh: book the qb1 card that frees first, hold its flock, run interleaved proj_rot_blk16 micro-benchmark legs
# (stock kernel vs the 4-corner scatter ceiling probe), drop the booking. Log ~/tmx3-w33/micro.log, results micro.jsonl.
set -u
W=$HOME/tmx3-w33 BK=$HOME/spd/feed/book.py OWN=tmx3-perf-wave33; cd $W
log() { echo "$(date -u +%FT%TZ) $*" >> $W/micro.log; }
trap 'python3 $BK rm $OWN; log "exit, booking dropped"' EXIT
best=9999999999 C=-1
for c in 0 1 2 3; do read S X < <(python3 $BK add $OWN $c 1800 --note "tmx3 wave33 projection micro-bench (1 chip)"); [ "$S" -lt "$best" ] && { best=$S; C=$c; }; done
log "card $C earliest $(date -u -d @$best +%T)"
# Keep the booking on the card that frees first (so the feed stops starting jobs there), but take whichever qb1 card
# goes idle first: on 12-16 a 6 h fleet hold and the gapboard both landed on booked card 0 inside our window.
read S X < <(python3 $BK add $OWN $C 1800 --note "tmx3 wave33 projection micro-bench (1 chip)")
log "booked card $C from $(date -u -d @$S +%T)"
while :; do got=-1
  for c in $C 0 1 2 3; do python3 $BK active $c --except $OWN > /dev/null || { got=$c; break; }; done
  if [ $got -ge 0 ]; then
    [ $got != $C ] && { python3 $BK add $OWN $got 1800 --now --note "tmx3 wave33 projection micro-bench (1 chip)" > /dev/null; C=$got; }
    break; fi
  python3 $BK list | grep -q " $OWN " || { read S X < <(python3 $BK add $OWN $C 1800 --note "tmx3 wave33 projection micro-bench (1 chip)"); log "rebooked card $C from $(date -u -d @$S +%T)"; }
  sleep 20; done
exec {fd}> $HOME/spd_qb1_card$C.lock; flock -w 900 $fd || { log "flock card $C timeout"; exit 3; }
log "card $C held"
export PATH="$HOME/.local/bin:/usr/bin:$PATH:$HOME/.tenstorrent-venv/bin" PYTHONPATH=$W/tt-cryo
export TT_VISIBLE_DEVICES=$C TT_BIO_LEASE_CARDS=$C TT_BIO_LEASE_HOLDER=worker:$OWN
mkdir -p /tmp/tt-bio-device-leases
for leg in s1 h1 s2 h2 s3 h3 s4 h4; do
  case $leg in s*) K="";; h*) K="--kdir $W/hack4";; esac
  L0=$(cut -d" " -f1 /proc/loadavg)
  timeout 900 /usr/bin/python3 $W/tt-cryo/perf/rlx/w33_projbench.py $K --reps 10 > $W/out_$leg.log 2>&1
  rc=$?; R=$(grep '^{"kdir"' $W/out_$leg.log | tail -1)
  log "leg $leg rc=$rc load=$L0"
  [ -z "$R" ] && { log "leg $leg gave no result, stop (see out_$leg.log)"; break; }
  echo "{\"leg\": \"$leg\", \"load0\": $L0, \"load1\": $(cut -d" " -f1 /proc/loadavg), \"r\": ${R:-null}}" >> $W/micro.jsonl
done
log "ALL DONE"
