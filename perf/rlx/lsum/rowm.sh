#!/bin/bash
# rlx-lsum: the by-row splat through RELION, CPU kernels only (no chip), nice 19, 2 followers x 4 threads.
# 1. waits for the relion-m build, 2. records it026 sums under TT_RELION_SPLAT_ROW=1 (the record runs the same
# kernel into a private volume) and grades the 48 particles of t48 against float64, 3. times backproject with the
# switch off and on (same binary, 400 particles per follower).
L=$HOME/rlx-lsum; S=$L/runs/rowm.status; cd $L
echo "$(date -u +%FT%TZ) rowm armed" >> $S
while ! grep -q "build m rc=" runs/build.status; do sleep 20; done
grep -q "build m rc=0" runs/build.status || { echo "$(date -u +%FT%TZ) build failed, stop" >> $S; exit 1; }
export R=$L RELION_BIN=$L/relion-m/build/bin/relion_refine_mpi GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
TT_RELION_SPLAT_ROW=1 N=160 REC=96 TO=1500 src/perf/rlx/wsum/prof_arm.sh s26m $ST 26 > runs/s26m.out 2>&1
echo "$(date -u +%FT%TZ) s26m $(tail -1 runs/s26m/status) records $(ls runs/s26m/rec | wc -l)" >> $S
mkdir -p t48m
for f in t48/sums.*.bin; do
  n=$(basename $f | cut -d. -f3); g=$(ls runs/s26m/rec/sums.*.$n.bin 2>/dev/null | head -1)
  [ -n "$g" ] || continue
  ln -sf $L/$g t48m/; p=$(basename $g | cut -d. -f2); ln -sf $L/runs/s26m/rec/model.$p.0.bin t48m/
done
echo "$(date -u +%FT%TZ) t48m holds $(ls t48m/sums.* 2>/dev/null | wc -l) of 48" >> $S
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=$L/src nice -n 19 $HOME/fleet/env/bin/python src/perf/rlx/wsum/check_sums.py t48m > runs/check_t48m.txt 2> runs/check_t48m.err
echo "$(date -u +%FT%TZ) check rc=$? $(grep worst runs/check_t48m.txt | tr '\n' ';')" >> $S
for a in 0 1; do
  TT_RELION_SPLAT_ROW=$a N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh row_$a $ST 26 > runs/row_$a.out 2>&1
  echo "row_$a $(tail -1 runs/row_$a/status) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $S
  grep -h "oneParticle \|storeWeightedSums \| wavg \| backproject " runs/row_$a/prof.* >> $S
done
echo "$(date -u +%FT%TZ) rowm done" >> $S
