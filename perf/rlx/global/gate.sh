#!/bin/bash
# gate.sh <tag> <chip> "<KEY=VAL ...>": replay gates g16h and l24h on one chip under its lease, AICLK sampled.
# NODE: the chip's device node when it is not chip + 8; LOCK: a second flock to hold (a borrowed chip's owner lock).
tag=$1; c=$2; kv=$3; G=$HOME/rlx-global; B=$HOME/rlx-bridge; node=${NODE:-$((c + 8))}
[ $(date +%s) -gt ${NOT_AFTER:-9999999999} ] && { echo "$tag past NOT_AFTER" >> $G/gate.status; exit 3; }
[ "$(fuser /dev/tenstorrent/$node 2>/dev/null | wc -w)" = 0 ] || { echo "$tag node $node busy" >> $G/gate.status; exit 3; }
[ -z "${LOCK:-}" ] || { exec {lk}>>$LOCK; flock -n $lk || { echo "$tag $LOCK held" >> $G/gate.status; exit 3; }; }
exec {fd}>/tmp/tt-bio-device-leases/$(hostname)-card$c.json
flock -n $fd || { echo "$tag chip $c leased" >> $G/gate.status; exit 3; }
printf '{"host":"%s","card":"%s","holder":"worker:rlx-global","pid":%d,"acquired":%d,"released":null}\n' "$(hostname)" "$c" $$ "$(date +%s)" >&$fd
export PYTHONPATH=$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 GLIBC_TUNABLES=glibc.malloc.hugetlb=1
mkdir -p $G/runs
( exec {fd}>&-; while :; do echo "$(date +%s) $(cat /sys/class/tenstorrent/tenstorrent\!$node/tt_aiclk) $(cut -d' ' -f1 /proc/loadavg)"; sleep 1; done > $G/runs/aiclk_$tag.tsv ) & S=$!
for r in ${RECS:-g16h.rec.3268128 l24h}; do
  rt=${r%%.*}; rec=$(ls $B/rec/$rt/rec.*.pkl | head -1); [ "$r" != "$rt" ] && rec=$B/rec/$rt/${r#*.}.pkl
  ref=$B/runs/ref/$rt.$(basename $rec .pkl).npz
  [ -n "${REC:-}" ] && rec=$REC ref=$REF          # a record of one's own (RECS names its tag)
  echo "$tag $rt $(date -u +%T) $(taskset -c $((c%8*8))-$((c%8*8+7)) bash $G/${SRC:-src}/perf/rlx/bridge/replay_gate.sh $rec $ref $G/runs/${tag}_$rt CHIP=$c TT_RELION_BATCH=32 TO=${TO:-240} $kv 2>&1 | tail -1)" >> $G/gate.status
done
kill $S
echo "$tag end $(date -u +%T) aiclk $(awk '{n++; if($2<1200) lo++; if(m==""||$2<m) m=$2} END{print "samples " n " under1200 " lo+0 " min " m}' $G/runs/aiclk_$tag.tsv)" >> $G/gate.status
