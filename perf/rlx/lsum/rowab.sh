#!/bin/bash
# rlx-lsum: backproject with TT_RELION_SPLAT_ROW off / on, interleaved pairs on relion-m. CPU kernels only, nice 19, 2 followers x 4 threads.
L=$HOME/rlx-lsum; S=$L/runs/rowab.status; cd $L
export R=$L RELION_BIN=$L/relion-m/build/bin/relion_refine_mpi GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export TT_RELION_PREP=1 TT_RELION_CAND_WINDOW=40 TT_RELION_PYTHON=$HOME/fleet/env/bin/python
export RANKS=3 J=4 DATA=$HOME/rlx-e2e/full READ=
ST=$HOME/rlx-fill/runs/lf_src/run_it025_optimiser.star
for t in b1 b0 c0 c1 d1 d0; do
  a=${t:1:1}
  TT_RELION_SPLAT_ROW=$a N=400 TO=900 src/perf/rlx/wsum/prof_arm.sh row_$t $ST 26 > runs/row_$t.out 2>&1
  echo "row_$t switch $a load1 start $(sed -n 1p runs/row_$t/status | grep -o 'load: [0-9.]*') end $(cut -d' ' -f1 /proc/loadavg) $(grep -h ' wavg \| backproject ' runs/row_$t/prof.* | awk '{printf "%s %.2f ", $2, $3}')" >> $S
done
echo "$(date -u +%FT%TZ) rowab done" >> $S
