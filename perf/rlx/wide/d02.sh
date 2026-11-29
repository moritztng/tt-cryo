#!/bin/bash
# d02.sh [pid to wait for]: the it002 chip arm once more with the lever tree's volume and rows summed in double
# (relion-js = relion-s + judge_edit.py). Its half maps are the full job's sums without float32 accumulation, so
# the float32 lever arm and the stock arm can each be placed against them (mapcmp.py). Lines in runs/d02.status.
cd $HOME/rlx-wide
if [ ! -x relion-js/build/bin/relion_refine_mpi ] || [ relion-s/build/bin/relion_refine_mpi -nt relion-js/build/bin/relion_refine_mpi ]; then
  rm -rf relion-js; cp -a relion-s relion-js
  grep -rIl "rlx-wide/relion-s" relion-js/build | xargs -r sed -i "s#rlx-wide/relion-s#rlx-wide/relion-js#g"
  $HOME/fleet/env/bin/python judge/judge_edit.py relion-js/src > build_relion-js.log 2>&1 || { echo "build relion-js edit failed $(date -u +%FT%TZ)" >> build.status; exit 1; }
  ( cd relion-js/build && nice -n 19 make -j4 refine_mpi ) >> build_relion-js.log 2>&1; rc=$?
  echo "build relion-js rc=$rc $(date -u +%FT%TZ)" >> build.status; [ $rc = 0 ] || exit 1
fi
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
src/perf/rlx/wide/wait02.sh d02 $HOME/rlx-wide/relion-js/build/bin/relion_refine_mpi ${END:-05:30Z}
d=$(ls -d runs/d02-* 2>/dev/null | grep -v status | tail -1)
[ -e "$d/run_it002_half1_class001.mrc" ] && nice -n 19 $HOME/fleet/env/bin/python src/perf/rlx/wide/mapcmp.py 2 $d runs/s02-1 $HOME/rlx-e2e/runs/dc37_T > runs/d02.status 2>&1
echo "d02 done $(date -u +%FT%TZ)" >> build.status
