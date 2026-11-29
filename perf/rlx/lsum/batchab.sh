#!/bin/bash
# rlx-lsum: the deferred splat at larger batches (TT_RELION_SPLAT_BATCH, pixels; default 4M), relion-n, CPU kernels only,
# nice 19, 2 followers x 4 threads, 512 particles per follower, interleaved.
L=$HOME/rlx-lsum; S=$L/runs/batchab.status; cd $L
export R=$L RELION_BIN=$L/relion-n/build/bin/relion_refine_mpi GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in a:16777216 b:4194304 c:67108864 d:4194304 e:16777216 f:67108864; do
  TT_RELION_SPLAT_BATCH=${t#*:} N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh sb_${t%:*} $ST 26 > runs/sb_${t%:*}.out 2>&1
  echo "sb_${t%:*} batch ${t#*:} load1 $(cut -d' ' -f1 /proc/loadavg) $(grep -h ' wavg \| backproject \|splat_' runs/sb_${t%:*}/prof.* | awk '{printf "%s %.2f(%d) ", $2, $3, $5}')" >> $S
done
echo "$(date -u +%FT%TZ) batchab done" >> $S
