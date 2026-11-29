#!/bin/bash
# rlx-full2: RELION with wide's sums patches and lsum's splat patches (prof, ahead, floor), built from src.1ae9bd2a
# into ~/rlx-full2/relion-x, then the host tests of that tree. No chip, niced. Waits for the full job (pid $1) to end
# first: a build beside it would take host threads from the job's host-bound iterations.
F=$HOME/rlx-full2; S=$F/runs/full2.status; T=$F/src.1ae9bd2a; PY=$HOME/fleet/env/bin/python
while [ -n "$1" ] && kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "$(date -u +%FT%TZ) build x start tree 1ae9bd2a SUMS_SHARED REF_CACHE SUMS_Z + splat prof / ahead / floor" >> $S
SUMS_SHARED=1 REF_CACHE=1 SUMS_Z=1 JOBS=6 nice -n 19 $T/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $F/relion-x /usr/bin/cmake > $F/runs/build_x.log 2>&1
echo "$(date -u +%FT%TZ) build x rc=$? $(ls -la $F/relion-x/build/bin/relion_refine_mpi 2>&1 | cut -c1-90)" >> $S
cd $T && echo "$(date -u +%FT%TZ) host tests 1ae9bd2a: $(PYTHONPATH=$T nice -n 19 $PY -m pytest -q tests/test_resident_host.py tests/test_sums.py tests/test_wavg_wire.py 2>&1 | tail -1)" >> $S
