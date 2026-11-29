#!/bin/bash
# rlx-full2: RELION built from the integration tree (~/rlx-full2/src) into ~/rlx-full2/relion-h. No chip, niced.
F=$HOME/rlx-full2; S=$F/runs/full2.status; mkdir -p $F/runs
echo "$(date -u +%FT%TZ) build h start tree $(cat $F/src/SHA 2>/dev/null)" >> $S
JOBS=6 nice -n 19 $F/src/perf/rlx/build_relion.sh $HOME/rlx/relion 7f45a711105bc6c15976c2e47d087233d643f568 $F/relion-h /usr/bin/cmake > $F/runs/build_h.log 2>&1
echo "$(date -u +%FT%TZ) build h rc=$? $(ls -la $F/relion-h/build/bin/relion_refine_mpi 2>&1 | cut -c1-90)" >> $S
