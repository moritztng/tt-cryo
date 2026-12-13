#!/usr/bin/env bash
# Program-cache guard check on one chip: branch (guard) and a baseline checkout (no guard), multi-shape vs solo.
#   perf/progcache/run.sh <chip> <python> <baseline tt-cryo checkout> <outdir>
set -u
chip=$1 py=$2 base=$3 out=$4
here=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
export TT_VISIBLE_DEVICES=$chip
for arm in guard:$here base:$base; do
  name=${arm%%:*} tree=${arm#*:}
  for order in A,B,C,A A B C; do
    tag=$(echo "$order" | tr -d , | tr A-Z a-z)
    PYTHONPATH=$tree timeout 1800 "$py" "$here/perf/progcache/multishape.py" --chip "$chip" --order "$order" \
      --out "$out/$name-$tag.npz" > "$out/$name-$tag.log" 2>&1
    echo "$name $order rc=$? $(grep PROGCACHE "$out/$name-$tag.log")"
  done
  "$py" "$here/perf/progcache/compare.py" "$out/$name-abca.npz" --solo A="$out/$name-a.npz" B="$out/$name-b.npz" C="$out/$name-c.npz"
  echo "$name compare rc=$?"
done
"$py" "$here/perf/progcache/compare.py" "$out/guard-a.npz" --solo A="$out/base-a.npz"; echo "guard-vs-base solo A rc=$?"
echo PROGCACHE_RUN_END
