#!/bin/bash
# after sep.sh: stock (relion-jx) and lever tree (relion-jc) with the volume and row accumulators in double
# (judge_edit.py), on the m02a subset, lever 1 alone and levers 1-3. Then every fp32 map against the stock judge map.
# CPU only, nice 19, at most 8 threads.
cd $HOME/rlx-wide
tail --pid=${WAIT:?pid to wait on} -f /dev/null
echo "judge start $(date -u +%FT%TZ)" >> build.status
mk() { # <name> <source tree>
  rm -rf $1; cp -a $2 $1
  grep -rIl "$2" $1/build | xargs -r sed -i "s#$2#$HOME/rlx-wide/$1#g"
  $HOME/fleet/env/bin/python src/perf/rlx/wide/judge_edit.py $1/src > build_$1.log 2>&1 || { echo "build $1 edit failed $(date -u +%FT%TZ)" >> build.status; return 1; }
  ( cd $1/build && nice -n 19 make -j8 refine_mpi ) >> build_$1.log 2>&1; rc=$?
  echo "build $1 rc=$rc $(date -u +%FT%TZ)" >> build.status; return $rc
}
mk relion-jx $HOME/rlx-e2e/relion-x; okx=$?
mk relion-jc $HOME/rlx-wide/relion-c; okc=$?
O=$HOME/rlx-wide/runs/m02a_src/run_it001_optimiser.star
arm() { R=$HOME/rlx-wide DATA=$HOME/rlx-e2e/full READ= J=1 RANKS=3 N=999999999 TO=3000 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 src/perf/rlx/wsum/prof_arm.sh "$@" $O 2; }
[ $okx = 0 ] && RELION_BIN=$HOME/rlx-wide/relion-jx/build/bin/relion_refine_mpi arm m02j_x &
[ $okc = 0 ] && TT_RELION_REF_CACHE=0 TT_RELION_SUMS_Z=0 RELION_BIN=$HOME/rlx-wide/relion-jc/build/bin/relion_refine_mpi arm m02j_c1 &
wait
[ $okc = 0 ] && RELION_BIN=$HOME/rlx-wide/relion-jc/build/bin/relion_refine_mpi arm m02j_c
nice -n 19 $HOME/fleet/env/bin/python - > runs/m02j.status 2>&1 <<'PY'
import numpy as np, os
m = lambda t, h: np.fromfile("runs/%s/run_it002_half%d_class001.mrc" % (t, h), np.float32, offset=1024).astype(np.float64)
arms = [("m02a_a", "stock fp32"), ("m02a_b", "lever 1 fp32"), ("m02c_b", "levers 1+2 fp32"), ("m02z_b", "levers 1-3 fp32"), ("m02s", "levers 1-4 fp32"),
        ("m02j_c1", "lever 1 double sums"), ("m02j_c", "levers 1-3 double sums")]
print("reference: m02j_x = stock RELION, backprojected volume summed in double")
for h in (1, 2):
    if not os.path.exists("runs/m02j_x/run_it002_half%d_class001.mrc" % h): print("half%d: no reference map" % h); continue
    r = m("m02j_x", h)
    for t, name in arms:
        if not os.path.exists("runs/%s/run_it002_half%d_class001.mrc" % (t, h)): print("half%d %s: missing" % (h, name)); continue
        a = m(t, h); s = (r @ a) / (r @ r)
        print("half%d %-22s relative L2 %.3e, scale - 1 %+.3e, after scale %.3e, 1 - corr %.3e" % (h, name,
              np.linalg.norm(a - r) / np.linalg.norm(r), s - 1, np.linalg.norm(a - s * r) / np.linalg.norm(r), 1 - np.corrcoef(a, r)[0, 1]))
PY
for t in m02j_x m02j_c1 m02j_c; do echo "$t: $(tail -1 runs/$t/status 2>/dev/null) $(grep -i -m1 'error\|segmentation' runs/$t/refine.log 2>/dev/null)" >> runs/m02j.status; done
echo "judge done $(date -u +%FT%TZ)" >> build.status
