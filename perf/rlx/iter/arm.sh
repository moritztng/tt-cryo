#!/bin/bash
# rlx-iter arm: it026 (and it027 if RELION goes on) from the full job's it025 state on every Nth particle, at the
# job's rank layout (9 ranks, --j 288), stdout clocked (RLX_CLOCK). Reads the host seconds between E-steps.
# LIST unset: CPU only (no chip opened). LIST=16,...,23 K=1: the chips of LIST under the lease flock.
# IT=000: from the start instead, it001 only (the cross-correlation iteration).
# usage: TAG=c0 EVERY=400 [IT=000] [LIST=.. K=1] [RBIN=relion_refine_mpi] [EXTRA="A=1 B=2"] [MAX_S=600] arm.sh
# Waits while a whole-box window is open or starts within 15 min (HOLDER.windows); ~/fleet/HANDBACK stops it.
set -u
I=${I:-$HOME/rlx-iter}; F=$HOME/rlx-full2; E=$HOME/rlx-e2e; T=${T:-$F/src.3be05dab}; S=$I/runs/status
TAG=${TAG:?}; EVERY=${EVERY:-400}; NR=${NR:-9}; J=${J:-288}; FROM=${FROM:-$F/runs/full5}; IT=${IT:-025}
here=$(cd "$(dirname "$0")" && pwd); PY=$HOME/fleet/env/bin/python
say() { echo "$(date -u +%FT%TZ) $TAG $* load1 $(cut -d" " -f1 /proc/loadavg)" >> $S; }
mkdir -p $I/runs; . $F/win.sh
exec 9> $I/runs/arm.lock; flock 9   # this row's arms run one at a time (a CPU arm beside a chip arm voids both walls)
while inwin; do [ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 0; }; sleep 30; done
[ -e $HOME/fleet/HANDBACK ] && { say "HANDBACK"; exit 0; }
D=$I/st/e$EVERY; mkdir -p $D
if [ $IT = 000 ]; then      # from the start: it001 only (the job's own arguments, wfull2.sh)
  [ -e $D/full.star ] || awk -v N=$EVERY '/mrcs/{n++; if(N>1 && n%N!=1) next} {print}' $E/full/full.star > $D/full.star
  args="--i $D/full.star --ref emd_2660.map --ini_high 60 --firstiter_cc --auto_refine --split_random_halves --particle_diameter 360 --ctf --flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --norm --scale --pad 2 --sym C1 --low_resol_join_halves 40 --random_seed 0"
  n=$(grep -c mrcs $D/full.star); nx=001
elif [ ! -e $D/run_it${IT}_optimiser.star ]; then
  awk -v N=$EVERY '/^data_particles/{p=1} p && /mrcs/{n++; if((n-1)%N) next} {print}' $FROM/run_it${IT}_data.star > $D/run_it${IT}_data.star
  for f in half1_model half2_model sampling; do cp $FROM/run_it${IT}_$f.star $D/; done
  for f in $FROM/run_it${IT}_half?_class001.mrc; do ln -sf $f $D/; done
  sed "s|$FROM/run_it${IT}|$D/run_it${IT}|g" $FROM/run_it${IT}_optimiser.star > $D/run_it${IT}_optimiser.star
  sed -i "s|$FROM/run_it${IT}|$D/run_it${IT}|g" $D/run_it${IT}_half?_model.star
fi
[ $IT = 000 ] || { args="--continue $D/run_it${IT}_optimiser.star"; n=$(grep -c mrcs $D/run_it${IT}_data.star); nx=$(printf %03d $((10#$IT + 2))); }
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
# A CPU arm runs 2,304 threads: it waits (up to 40 min) while a timed arm of another row holds chips 16-23
busy() { for c in 16 17 18 19 20 21 22 23; do [ -n "$(cat /proc/driver/tenstorrent/$((c + 8))/pids 2>/dev/null)" ] && return 0; done; return 1; }
if [ -z "${LIST:-}" ]; then for i in $(seq 240); do busy || break; sleep 10; done; fi
for kv in ${EXTRA:-}; do export "$kv"; done
o=$I/runs/$TAG; rm -rf $o; mkdir -p $o
say "start particles $n ranks $NR --j $J chips [${LIST:-cpu}] bin $RELION_BIN extra [${EXTRA:-}] MemAvailable $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB"
cd $E/full || exit 2
setsid timeout -k 30 -s INT ${MAX_S:-600} $here/../run.sh $o $NR $J $args \
  --dont_combine_weights_via_disc --pool 12 --o $o/run &
p=$!
( while kill -0 $p 2>/dev/null; do
    if [ -e $o/run_it${nx}_data.star ] || [ -e $o/run_data.star ]; then sleep 3; kill -INT -- -$p 2>/dev/null; break; fi
    [ -e $HOME/fleet/HANDBACK ] && { say "stopped: HANDBACK"; kill -INT -- -$p 2>/dev/null; break; }
    k=$((${k:-0} + 1))   # a window booked after the start (iter2's lib.sh exports soon)
    [ -n "${LIST:-}" ] && [ $((k % 10)) = 0 ] && soon 120 2>/dev/null && { say "stopped: window"; kill -INT -- -$p 2>/dev/null; break; }
    sleep 2
  done ) &
wait $p; rc=$?
say "rc=$rc wall $(grep Elapsed $o/time.txt | awk '{print $NF}') files $(ls $o | grep -c optimiser)"
[ -n "${LIST:-}" ] && awk -F"\t" 'NR>1{for(i=2;i<=NF;i++) if($i>900){n++; if($i<1200) lo++; if(m==""||$i<m) m=$i}} END{print "aiclk open-chip samples " n+0 " under1200 " lo+0 " min " m}' $o/aiclk.tsv >> $S
$PY $here/phases.py $o >> $S 2>&1
say "done"
