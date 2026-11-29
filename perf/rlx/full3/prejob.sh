#!/bin/bash
# rlx-full3, before the third job: grade the final-shape pair's maps (f27_288 against f27_wavg) and drop them, build
# RELION with rlx-iter's first-iteration patches on top of relion-xc's series (relion-xi), run the host tests, then
# it001 on all particles on the CPU with that build against full5's it001 (rlx-iter's arm.sh, no chip opened).
# usage: T=src.<sha> ./prejob.sh        lines: runs/full3.status
F=$HOME/rlx-full2; S=$F/runs/full3.status; PY=$HOME/fleet/env/bin/python; T=${T:?}; R=$F/runs
say() { echo "$(date -u +%FT%TZ) prejob $*" >> $S; }
for m in run_class001.mrc run_half1_class001_unfil.mrc run_half2_class001_unfil.mrc; do
  [ -e $R/f27_288/$m ] && say "fsc f27_288 f27_wavg $m: $($PY $F/$T/perf/rlx/fsc.py $R/f27_288/$m $R/f27_wavg/$m 2>&1 | tr '\n' ' ')"
done
rm -f $R/f27_288/*.mrc $R/f27_wavg/*.mrc
say "build xi start tree $T SUMS_SHARED REF_CACHE SUMS_Z + sums-chip + cc-coarse + cc-ref + iter-clock"
SUMS_SHARED=1 REF_CACHE=1 SUMS_Z=1 JOBS=6 nice -n 19 $F/$T/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $F/relion-xi /usr/bin/cmake > $R/build_xi.log 2>&1
say "build xi rc=$? $(ls -la $F/relion-xi/build/bin/relion_refine_mpi 2>&1 | cut -c1-90)"
[ -x $F/relion-xi/build/bin/relion_refine_mpi ] || exit 2
say "host tests $T: $(cd $F/$T && PYTHONPATH=$F/$T nice -n 19 $PY -m pytest -q tests 2>&1 | tail -1)"
I=$F/xi T=$F/$T TAG=xi1 EVERY=1 IT=000 RBIN=$F/relion-xi/build/bin/relion_refine_mpi MAX_S=900 $F/$T/perf/rlx/iter/arm.sh
tail -25 $F/xi/runs/status >> $S
say "cmp full5 xi1 it001: $($PY $F/$T/perf/rlx/star_cmp.py $R/full5/run_it001_data.star $F/xi/runs/xi1/run_it001_data.star 2>&1 | tr '\n' ' ')"
rm -f $F/xi/runs/xi1/*.mrc
say "done $(df -h $HOME | awk 'END{print $4}') free"
