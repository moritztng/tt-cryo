#!/bin/bash
# relion-yi = relion-yh + lever 8 (wk/rlx-iter2): the bundle copy of the reference into the float array and the
# backprojector zeroing run on the big-array threads. Elementwise copy / zero: RELION bits unchanged.
cd ~/rlx-iter2
cp -a relion-yh relion-yi && grep -rIl "relion-yh" relion-yi/build | xargs sed -i "s#rlx-iter2/relion-yh#rlx-iter2/relion-yi#g"
cd relion-yi/src
for f in ml_optimiser_mpi.cpp ml_optimiser.cpp; do
  perl -0pi -e "s#^(\s*)// Copy results into complex number array\n\1for \(size_t i = 0; i < mdlXYZ; i \+\+\)#\1// Copy results into complex number array (elementwise, on the big-array threads)\n\1PARALLEL_IF_BIG(mdlXYZ)\n\1for (size_t i = 0; i < mdlXYZ; i ++)#m" $f
  grep -q "PARALLEL_IF_BIG(mdlXYZ)" $f || { echo "rc=9 no edit in $f"; exit 9; }
done
sed -i "s#^\tmemset(d_mdlReal, 0, 3 \* mdlXYZ \* sizeof(XFLOAT));#\tzeroFill(d_mdlReal, 3 * mdlXYZ * sizeof(XFLOAT)); // on the big-array threads, with its first-touch faults#" acc/acc_backprojector_impl.h
grep -q "zeroFill(d_mdlReal" acc/acc_backprojector_impl.h || { echo "rc=9 no edit in acc_backprojector_impl.h"; exit 9; }
cd ../build && nice -n 10 make -j6 refine_mpi
echo "rc=$? $(date -u +%FT%TZ)"
