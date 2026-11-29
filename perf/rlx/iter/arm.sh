#!/bin/bash
# rlx-iter arm: it026 (and it027 if RELION goes on) from the full job's it025 state on every Nth particle, at the
# job's rank layout (9 ranks, --j 288), stdout clocked (RLX_CLOCK). Reads the host seconds between E-steps.
# LIST unset: CPU only (no chip opened). LIST=16,...,23 K=1: the chips of LIST under the lease flock.
# usage: TAG=c0 EVERY=400 [LIST=.. K=1] [RBIN=relion_refine_mpi] [EXTRA="A=1 B=2"] [MAX_S=600] arm.sh
# Waits while a whole-box window is open or starts within 15 min (HOLDER.windows); ~/fleet/HANDBACK stops it.
set -u
I=${I:-$HOME/rlx-iter}; F=$HOME/rlx-full2; E=$HOME/rlx-e2e; T=${T:-$F/src.3be05dab}; S=$I/runs/status
TAG=${TAG:?}; EVERY=${EVERY:-400}; NR=${NR:-9}; J=${J:-288}; FROM=${FROM:-$F/runs/full5}; IT=${IT:-025}
here=$(cd "$(dirname "$0")" && pwd); PY=$HOME/fleet/env/bin/python
say() { echo "$(date -u +%FT%TZ) $TAG $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
mkdir -p $I/runs; . $F/win.sh
while inwin; do [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 0; }; sleep 30; done
[ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 0; }
D=$I/st/e$EVERY
if [ ! -e $D/run_it${IT}_optimiser.star ]; then
  mkdir -p $D
  awk -v N=$EVERY '/^data_particles/{p=1} p && /mrcs/{n++; if(n%N!=1) next} {print}' $FROM/run_it${IT}_data.star > $D/run_it${IT}_data.star
  for f in half1_model half2_model sampling; do cp $FROM/run_it${IT}_$f.star $D/; done
  for f in $FROM/run_it${IT}_half?_class001.mrc; do ln -sf $f $D/; done
  sed "s|$FROM/run_it${IT}|$D/run_it${IT}|g" $FROM/run_it${IT}_optimiser.star > $D/run_it${IT}_optimiser.star
  sed -i "s|$FROM/run_it${IT}|$D/run_it${IT}|g" $D/run_it${IT}_half?_model.star
fi
export RELION_BIN=${RBIN:-$F/relion-w/build/bin/relion_refine_mpi} GLIBC_TUNABLES=glibc.malloc.hugetlb=1 RLX_CLOCK=1
export PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$PY
export TT_RELION_PREP=1 TT_RELION_PROFILE=1 TT_RELION_DIGITS=13
if [ -n "${LIST:-}" ]; then
  export TT_RELION_BACKEND=ttnn TT_METAL_INSPECTOR=0 RLX_CHIPS_PER_RANK=${K:-1} RLX_CHIP_LIST=$LIST
  export RLX_LEASE_DIR=/tmp/tt-bio-device-leases RLX_LEASE_HOST=$(hostname)
  export TT_RELION_TABLE_TURNS=4 TT_RELION_OZ_ZIG=1 TT_RELION_SYNC_SLEEP=0.85 TT_RELION_KERNEL_CACHE=1
  export TT_RELION_STAGE=1 TT_RELION_OWN_FORM=1500 TT_RELION_BATCH_ROWS=1024 TT_RELION_CAND_WINDOW=40
  export TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1 TT_RELION_CHIP_TABLE=1
  export TT_RELION_BATCH=32 TT_RELION_BATCH_WAIT_MS=50 TT_RELION_RESIDENT=1 TT_RELION_BATCHLOG=1
  for c in $(echo $LIST | tr , ' '); do
    [ -n "$(cat /proc/driver/tenstorrent/$((c + 8))/pids 2>/dev/null)" ] && { say "REFUSED: node $((c + 8)) is open"; exit 3; }
  done
fi
for kv in ${EXTRA:-}; do export "$kv"; done
o=$I/runs/$TAG; rm -rf $o; mkdir -p $o
n=$(grep -c mrcs $D/run_it${IT}_data.star); nx=$(printf %03d $((10#$IT + 2)))
say "start particles $n ranks $NR --j $J chips [${LIST:-cpu}] bin $RELION_BIN extra [${EXTRA:-}] MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB"
cd $E/full || exit 2
setsid timeout -k 30 -s INT ${MAX_S:-600} $here/../run.sh $o $NR $J --continue $D/run_it${IT}_optimiser.star \
  --dont_combine_weights_via_disc --pool 12 --o $o/run &
p=$!
( while kill -0 $p 2>/dev/null; do
    if [ -e $o/run_it${nx}_data.star ] || [ -e $o/run_data.star ]; then sleep 3; kill -INT -- -$p 2>/dev/null; break; fi
    [ -e $HOME/fleet/HANDBACK ] && { say "stopped: HANDBACK"; kill -INT -- -$p 2>/dev/null; break; }
    sleep 2
  done ) &
wait $p; rc=$?
say "rc=$rc wall $(grep Elapsed $o/time.txt | awk '{print $NF}') files $(ls $o | grep -c optimiser)"
[ -n "${LIST:-}" ] && awk -F"\t" 'NR>1{for(i=2;i<=NF;i++) if($i>900){n++; if($i<1200) lo++; if(m==""||$i<m) m=$i}} END{print "aiclk open-chip samples " n+0 " under1200 " lo+0 " min " m}' $o/aiclk.tsv >> $S
$PY $here/phases.py $o >> $S 2>&1
say "done"
