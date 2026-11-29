#!/bin/bash
# rlx-lsum: build relion-s = relion-r + relion5-proj-avx2 (projector kernels at AVX2 too), record + bit-equality check vs the
# stock record, then time s against r (sums kernels only) and q (stock width). weightPass is printed: the SSE2 diff2 kernels
# now call the projector out of line. CPU kernels only, nice 19, 2 followers x 4 threads.
L=$HOME/rlx-lsum; S=$L/runs/avxab2.status; cd $L
SUMS_AVX2=1 PROJ_AVX2=1 JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-s /usr/bin/cmake > $L/runs/build_s.log 2>&1
rc=$?; echo "$(date -u +%FT%TZ) build s rc=$rc" >> $S; [ $rc = 0 ] || exit 1
export R=$L GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
RELION_BIN=$L/relion-s/build/bin/relion_refine_mpi N=160 REC=96 TO=1500 src/perf/rlx/wsum/prof_arm.sh s26s $ST 26 > runs/s26s.out 2>&1
echo "$(date -u +%FT%TZ) s26s records $(ls runs/s26s/rec | wc -l)" >> $S
PYTHONPATH=$L/src OMP_NUM_THREADS=4 nice -n 19 $HOME/fleet/env/bin/python inp.py t48 runs/s26s/rec > runs/inp_s.txt 2>&1; cat runs/inp_s.txt >> $S
export TT_RELION_SPLAT_AHEAD=32
for t in a:s b:r c:q d:r e:s f:q; do
  RELION_BIN=$L/relion-${t#*:}/build/bin/relion_refine_mpi N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sy_${t%:*} $ST 26 > runs/sy_${t%:*}.out 2>&1
  echo "sy_${t%:*} build ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h 'oneParticle \|weightPass \|storeWeightedSums \| wavg \| backproject ' runs/sy_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $4, $5}')" >> $S
done
echo "$(date -u +%FT%TZ) avxab2 done" >> $S
