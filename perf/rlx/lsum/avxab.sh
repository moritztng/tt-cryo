#!/bin/bash
# rlx-lsum: build relion-r = relion-q + relion5-sums-avx2 (only the wavg and back-projection kernels compiled for AVX2),
# record it026 sums with it and compare field by field with the stock record (same inputs: bit-equal sums expected),
# then time it against relion-q. CPU kernels only, nice 19, 2 followers x 4 threads.
L=$HOME/rlx-lsum; S=$L/runs/avxab.status; cd $L
SUMS_AVX2=1 JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-r /usr/bin/cmake > $L/runs/build_r.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) build r rc=$rc" >> $S; [ $rc = 0 ] || exit 1
export R=$L GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
RELION_BIN=$L/relion-r/build/bin/relion_refine_mpi N=160 REC=96 TO=1500 src/perf/rlx/wsum/prof_arm.sh s26r $ST 26 > runs/s26r.out 2>&1
echo "$(date -u +%FT%TZ) s26r records $(ls runs/s26r/rec | wc -l)" >> $S
PYTHONPATH=$L/src OMP_NUM_THREADS=4 nice -n 19 $HOME/fleet/env/bin/python inp.py t48 runs/s26r/rec > runs/inp_r.txt 2>&1; cat runs/inp_r.txt >> $S
export TT_RELION_SPLAT_AHEAD=32
for t in a:r b:q c:q d:r; do
  RELION_BIN=$L/relion-${t#*:}/build/bin/relion_refine_mpi N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sx_${t%:*} $ST 26 > runs/sx_${t%:*}.out 2>&1
  echo "sx_${t%:*} build ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h 'oneParticle \|storeWeightedSums \| wavg \| backproject ' runs/sx_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $4, $5}')" >> $S
done
echo "$(date -u +%FT%TZ) avxab done" >> $S
