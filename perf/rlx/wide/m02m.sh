#!/bin/bash
# m02m.sh [pid to wait for]: the lever tree rebuilt on the integration branch (relion-m: full series with the
# parallel flusher and mpi-block, SUMS_SHARED=1 REF_CACHE=1 SUMS_Z=1) against the tree the chip arm ran (relion-s),
# on the m02a subset: one it002 on CPU kernels, 1 thread per rank. Lines in runs/m02m.status.
# CPU only, nice 19; the build takes 4 jobs.
cd $HOME/rlx-wide
M=$HOME/rlx-wide/relion-m
if [ ! -x $M/build/bin/relion_refine_mpi ]; then
  SUMS_SHARED=1 REF_CACHE=1 SUMS_Z=1 JOBS=4 nice -n 19 src-m/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $M /usr/bin/cmake > build_m.log 2>&1
  echo "build m rc=$? $(date -u +%FT%TZ)" >> build.status
fi
[ -x $M/build/bin/relion_refine_mpi ] || exit 1
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
R=$HOME/rlx-wide RELION_BIN=$M/build/bin/relion_refine_mpi DATA=$HOME/rlx-e2e/full READ= J=1 RANKS=3 N=999999999 TO=3000 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
  src-m/perf/rlx/wsum/prof_arm.sh m02m $HOME/rlx-wide/runs/m02a_src/run_it001_optimiser.star 2
nice -n 19 $HOME/fleet/env/bin/python - > runs/m02m.status 2>&1 <<'PY'
import numpy as np
m = lambda t, h: np.fromfile("runs/%s/run_it002_half%d_class001.mrc" % (t, h), np.float32, offset=1024).astype(np.float64)
for ref, rname in (("m02s", "levers 1-4 on the old base"), ("m02a_a", "stock fp32")):
    for h in (1, 2):
        r, a = m(ref, h), m("m02m", h); s = (r @ a) / (r @ r)
        print("half%d integration tree vs %s: relative L2 %.3e, scale - 1 %+.3e, after scale %.3e, 1 - corr %.3e" % (h, rname,
              np.linalg.norm(a - r) / np.linalg.norm(r), s - 1, np.linalg.norm(a - s * r) / np.linalg.norm(r), 1 - np.corrcoef(a, r)[0, 1]))
    print("data.star vs %s:" % rname, "same" if open("runs/m02m/run_it002_data.star").read() == open("runs/%s/run_it002_data.star" % ref).read() else "DIFFER")
PY
grep -h "storeWeightedSums\|TTPROF wavg\|backproject\|shared_splat" runs/m02m/prof.* >> runs/m02m.status
echo "m02m done $(date -u +%FT%TZ)" >> build.status
