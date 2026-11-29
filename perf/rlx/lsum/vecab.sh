#!/bin/bash
# rlx-lsum: RELION built with wider vectors, no contraction (so each element sees the same operations as in the SSE2
# build): relion-v2 = -mavx2, relion-v5 = -march=native (AVX-512 on this host), both -ffp-contract=off, against relion-q.
# Waits for floorab.sh. Per build: one sums record (96 per follower) graded against float64 on the 48 particle ids of
# t48, and timing arms interleaved with relion-q. CPU kernels only, nice 19, 2 followers x 4 threads.
L=$HOME/rlx-lsum; S=$L/runs/vecab.status; cd $L
until grep -q "floorab done\|build q rc=[1-9]" runs/floorab.status 2>/dev/null; do sleep 10; done
for b in v2:-mavx2 v5:-march=native; do
  CXXFLAGS_EXTRA="${b#*:} -ffp-contract=off" JOBS=6 nice -n 19 $L/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $L/relion-${b%:*} /usr/bin/cmake > $L/runs/build_${b%:*}.log 2>&1
  echo "$(date -u +%FT%TZ) build ${b%:*} rc=$?" >> $S
done
export R=$L GLIBC_TUNABLES=glibc.malloc.hugetlb=1 TT_RELION_SPLAT_AHEAD=32
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in a:v2 b:q c:v5 d:q e:v5 f:v2; do
  [ -x $L/relion-${t#*:}/build/bin/relion_refine_mpi ] || continue
  RELION_BIN=$L/relion-${t#*:}/build/bin/relion_refine_mpi N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sv_${t%:*} $ST 26 > runs/sv_${t%:*}.out 2>&1
  echo "sv_${t%:*} build ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h 'oneParticle \|storeWeightedSums \| wavg \| backproject \|splat_\|weightPass \|getFourierTransformsAndCtfs ' runs/sv_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $4, $5}')" >> $S
done
for b in v2 v5; do
  [ -x $L/relion-$b/build/bin/relion_refine_mpi ] || continue
  RELION_BIN=$L/relion-$b/build/bin/relion_refine_mpi N=160 REC=96 TO=1500 src/perf/rlx/wsum/prof_arm.sh s26$b $ST 26 > runs/s26$b.out 2>&1
  mkdir -p t48$b
  for f in t48/sums.*.bin; do
    n=$(basename $f | cut -d. -f3); g=$(ls runs/s26$b/rec/sums.*.$n.bin 2>/dev/null | head -1); [ -n "$g" ] || continue
    ln -sf $L/$g t48$b/; p=$(basename $g | cut -d. -f2); ln -sf $L/runs/s26$b/rec/model.$p.0.bin t48$b/
  done
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=$L/src nice -n 19 $HOME/fleet/env/bin/python src/perf/rlx/wsum/check_sums.py t48$b > runs/check_t48$b.txt 2> runs/check_t48$b.err
  echo "$(date -u +%FT%TZ) check $b rc=$? records $(ls t48$b/sums.* | wc -l)" >> $S
  python3 cmpchk.py runs/check_t48.txt runs/check_t48$b.txt >> $S 2>&1
done
echo "$(date -u +%FT%TZ) vecab done" >> $S
