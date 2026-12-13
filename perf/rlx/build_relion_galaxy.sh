#!/bin/bash
# Rebuild the exact relion_refine_mpi behind the 32-chip Galaxy Refine3D runs (results/relion_galaxy_32chip.json,
# hostopt_n9_run127 697.85 s and run129 699.26 s).
#
# That binary was not built from an ordered list of integrations/relion/*.patch: its tree was patched in place over
# many passes, and several feature patches were cut against intermediate states, so no order of the 111 files
# reproduces it. integrations/relion/trees/galaxy-host-opt-7f45a711.patch is the whole tree instead: RELION
# 3dem/relion 7f45a711 (5.0.1-17) plus every patch it carried, captured with `git diff` from the build tree and
# checked to reproduce it file for file (only RELION's downloaded external/ differs). src/acc/tt comes from
# integrations/relion/src_acc_tt, unchanged.
#
# usage: build_relion_galaxy.sh <relion git repo with 7f45a711> <out dir> [cmake]
# env:   JOBS (make jobs, default nproc/4)
set -euo pipefail
SRC=$1 OUT=$2 CMAKE=${3:-cmake}
REV=7f45a711105bc6c15976c2e47d087233d643f568
HERE=$(cd "$(dirname "$0")/../.." && pwd)/integrations/relion
rm -rf "$OUT"
git clone -q --shared --no-checkout "$SRC" "$OUT"
cd "$OUT"
git checkout -q "$REV"
git apply "$HERE/trees/galaxy-host-opt-7f45a711.patch"
mkdir -p src/acc/tt build-opt
cp "$HERE"/src_acc_tt/* src/acc/tt/
cd build-opt
# The flags of the measured build (its CMakeCache): Release, -O3, ALTCPU, TT, single-precision accelerator path,
# AVX-512 back-projection (-DTT_BP_AVX512) for the host it runs on (-march=native: build on the box that runs it).
"$CMAKE" .. -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release -DALTCPU=ON -DTT=ON -DCUDA=OFF \
  -DDoublePrec_ACC=OFF -DMKLFFT=OFF -DGUI=OFF -DFETCH_WEIGHTS=OFF \
  "-DCMAKE_CXX_FLAGS=-march=native -DTT_BP_AVX512"
make -j"${JOBS:-$(( $(nproc) / 4 ))}" refine_mpi
