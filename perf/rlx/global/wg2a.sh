#!/bin/bash
# wg2a.sh: float64 replay gate of the job's it004 fine calls (rlx-global rec/f04, 160 calls) on one chip, the direct
# form with the image pages made on the chip (s1, default) and uploaded from the host (s0, TT_RELION_CHIP_SHIFT=0),
# same tree. One leg of <= 300 s each under the chip's lease flock, outside every whole-box window, AICLK of the
# chip's node sampled each second. Status: $G/wg2a.status. Stop: touch $G/STOP.
G=$HOME/rlx-global2; GG=$HOME/rlx-global; T=${T:-src}; C=${CHIP:-16}; node=$((C + 8)); S=$G/wg2a.status
PY=$HOME/fleet/env/bin/python; R=$G/$T/perf/rlx
say() { echo "$(date -u +%FT%TZ) wg2a $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-30T06:00:00Z} +%s)
. $R/global/win.sh
wait_free() { until { ! inwin && [ -z "$(cat /proc/driver/tenstorrent/$node/pids 2>/dev/null)" ]; }; do
    [ -e $G/STOP ] && { say "STOP"; exit 3; }
    [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chip $C never free"; exit 3; }
    sleep 10; done; }
# REC, REF, RT, LIMIT: another record with its float64 reference under its own tag (legs k1 / k0: TT_RELION_K_PACK on / off)
# legs w1 / w0: a program's page groups as one tensor (default) / one build a group (TT_RELION_PAGE_WIDE=0)
# legs f1 / f0: the product's K runs sized to K (TT_RELION_K_FIT=1) / whole 480-wide runs (default)
# legs h1 / w1: a translation's phase made once for its re and im page (TT_RELION_PAGE_HALF=1) / per page (default)
rec=${REC:-$(ls $GG/rec/f04/rec.*.pkl | head -1)}; ref=${REF:-$GG/rec/f04/ref64.npz}; RT=${RT:-f04}
say "armed tree $T chip $C"
echo "# RLX-GLOBAL2 CHIP $C (rlx-global2 $(date -u +%FT%H:%MZ)): anx ~/rlx-global2/src/perf/rlx/global/wg2a.sh, two replay legs of <= 300 s under the lease flock, waits for the chip; touch ~/rlx-global2/STOP ends it." >> $HOME/fleet/HOLDER
for leg in ${LEGS:-s1 s0 s1b}; do
  kv=; [ $leg = s0 ] && kv=TT_RELION_CHIP_SHIFT=0; [ $leg = k0 ] && kv=TT_RELION_K_PACK=0; [ $leg = w0 ] && kv=TT_RELION_PAGE_WIDE=0; [ $leg = f1 ] && kv=TT_RELION_K_FIT=1; [ $leg = h1 ] && kv=TT_RELION_PAGE_HALF=1; [ $leg = p1 ] && kv=TT_RELION_PAGE_FMA=1; [ $leg = cs1 ] && kv=TT_RELION_CAND_SLICE=1; [ $leg = pk1 ] && kv=TT_RELION_PAGE_KERN=1; [ $leg = oz1 ] && kv=TT_RELION_OZ_ALL=1
  for try in $(seq 600); do
    wait_free
    o=$G/runs/g${RT#f}_$leg; rm -f $o/log $o/replay.jsonl   # a refused try must not read the last tree's leg
    ( while :; do echo "$(date +%s) $(cat /sys/class/tenstorrent/tenstorrent\!$node/tt_aiclk) $(cut -d' ' -f1 /proc/loadavg)"; sleep 1; done > $G/runs/aiclk_$leg.tsv ) & A=$!
    out=$( exec {fd}>/tmp/tt-bio-device-leases/$(hostname)-card$C.json; flock -n $fd || exit 3
      printf '{"host":"%s","card":"%s","holder":"worker:rlx-global2","pid":%d,"acquired":%d,"released":null}\n' "$(hostname)" $C $$ "$(date +%s)" >&$fd
      export TT_RELION_BACKEND=ttnn TT_RELION_RESIDENT=1 TT_RELION_BATCH=32 TT_RELION_BATCH_ROWS=1024 TT_RELION_BATCH_WAIT_MS=50 TT_RELION_DIGITS=13
      export TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1 TT_RELION_CAND_WINDOW=40 TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500
      export TT_RELION_TABLE_TURNS=4 TT_RELION_BATCHLOG=1 TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_CHIP_TABLE=1
      export PYTHONPATH=$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$PY
      export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 GLIBC_TUNABLES=glibc.malloc.hugetlb=1
      taskset -c 32-39 bash $R/bridge/replay_gate.sh $rec $ref $o CHIP=$C TO=300 LIMIT=${LIMIT:-160} $kv 2>&1 | tail -1 )
    kill $A
    case "$out" in PASS*|FAIL\ [CF]*) ;; *) [ -s $o/log ] || { sleep 30; continue; };; esac
    say "gate $RT $leg [$kv] $out | aiclk $(awk '{n++; if($2<1200) lo++; if(m==""||$2<m) m=$2} END{print "samples " n " under1200 " lo+0 " min " m}' $G/runs/aiclk_$leg.tsv) load1 $(cut -d' ' -f1 /proc/loadavg)"
    say "  $leg replay: $(tail -c 900 $o/replay.jsonl 2>/dev/null | tr '\n' ' ')"
    case "$out" in PASS*|FAIL\ [CF]*) ;; *) say "  $leg log: $(grep -v '^TT[BP] ' $o/log | tail -8 | cut -c1-300 | tr '\n' '|')";; esac
    break
  done
done
say "done"
