#!/bin/bash
# wg2t.sh: float64 reference for particles two arms disagree on. ROWS (0-based rows of the job's data star) and both
# neighbours of each are continued one iteration from the job's FROM state on RELION's own CPU kernels with the bridge
# calls recorded (one thread a rank, --pool 1: calls come in star order per half set), then ref64.py recomputes every
# recorded call in float64. No chip. Pinned to CORES, outside every whole-box window. Status $G/wg2t.status.
set -u
G=$HOME/rlx-global2; T=$G/${T:?tree}; S=$G/wg2t.status; PY=$HOME/fleet/env/bin/python; o=$G/runs/${NAME:-t04}
F=${STATE:-$HOME/rlx-full2/runs/full5}/run_it0${FROM:-03}; ROWS=${ROWS:-5323,52684,55052,67578}; CORES=${CORES:-0-7}
say() { echo "$(date -u +%FT%TZ) wg2t $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
END=$(date -d ${END_AT:-2026-11-30T06:00:00Z} +%s)
. $T/perf/rlx/global/win.sh
while inwin; do { [ -e $G/STOP ] || [ -e $HOME/fleet/HANDBACK ] || [ $(date +%s) -gt $END ]; } && { say "stopped before start"; exit 3; }; sleep 20; done
rm -rf $o; mkdir -p $o/st; st=$o/st/run_it0${FROM:-03}
awk -v R=$ROWS 'BEGIN{n=split(R,q,","); for(i=1;i<=n;i++) for(d=-1;d<=1;d++) want[q[i]+d]=1}
  /^data_particles/{p=1} p && /mrcs/{if(!((k++) in want)) next} {print}' ${F}_data.star > ${st}_data.star
for f in half1_model half2_model sampling; do cp ${F}_$f.star ${st}_$f.star; done
for f in half1_class001.mrc half2_class001.mrc; do ln -sf ${F}_$f ${st}_$f; done
sed "s|$F|$st|g" ${F}_optimiser.star > ${st}_optimiser.star
sed -i "s|$F|$st|g" ${st}_half?_model.star
say "armed tree $T rows $ROWS particles $(grep -c mrcs ${st}_data.star)"
for v in $(env | grep -o '^TT_RELION_[A-Z_0-9]*'); do unset $v; done
export RELION_BIN=${RELION_BIN:-$HOME/rlx-full2/relion-xc/build/bin/relion_refine_mpi} GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export PYTHONPATH=$T:$HOME/fleet/env/lib/python3.10/site-packages TT_RELION_PYTHON=$PY
export TT_RELION_BACKEND=nullbase TT_RELION_RECORD=$o/rec
cd ${DATA:-$HOME/rlx-e2e/full} || exit 2
setsid taskset -c $CORES timeout -k 30 -s INT 1500 $T/perf/rlx/run.sh $o 3 1 --continue ${st}_optimiser.star --dont_combine_weights_via_disc --pool 1 --o $o/run &
p=$!; star=$o/run_it0$(printf %02d $((10#${FROM:-03} + 1)))_data.star
while kill -0 $p 2>/dev/null; do [ -e $star ] && { sleep 4; kill -INT -- -$p 2>/dev/null; break; }
  { [ -e $G/STOP ] || inwin; } && { say "stopped early"; kill -INT -- -$p 2>/dev/null; break; }; sleep 2; done
wait $p; say "record rc=$? star=$([ -e $star ] && echo yes || echo no) recs $(ls $o/rec 2>/dev/null | tr '\n' ' ') $(grep -h 'raised\|rror' $o/refine.log | head -2 | cut -c1-200 | tr '\n' '|')"
for r in $o/rec/rec.*.pkl; do [ -s $r ] || continue
  say "ref64 $(basename $r): $(cd $T && taskset -c $CORES $PY perf/rlx/bridge/ref64.py --rec $r --out ${r%.pkl}.ref64.npz --procs 8 2>&1 | tail -1 | cut -c1-200)"
done
say "done"
