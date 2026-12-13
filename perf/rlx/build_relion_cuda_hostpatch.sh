#!/bin/bash
# CUDA build of the Galaxy host-optimized RELION tree, for timing NVIDIA GPUs on the same host code as the Galaxy
# Refine3D runs (build_relion_galaxy.sh builds the TT binary from the same tree).
#
# Same tree (trees/galaxy-host-opt-7f45a711.patch) and host flags (Release, -march=native -DTT_BP_AVX512) as the
# Galaxy build; CUDA accelerator instead of TT (TT=OFF, ALTCPU=OFF). Host-side code shared by every backend (reconstruct,
# FFT windowing, masks, MRC writes, MPI sums, job scheduling) builds as is. Build glue, not a code change (two parts): the tree calls
# the host reduction TTPrep::reduce_wdiff2s from backend-neutral code but includes its header only when TT is on, so
# here tt_prep.h is included for non-TT builds and tt_prep.cpp (plain host C++, no device code) is compiled in,
# with the FFTW planner lock it shares with RELION's CPU backend (mkl_mutex) defined beside it.
# The host-opt tree needs a CPU with AVX-512 (its MPI sum code is built for avx512f).
#
# usage: build_relion_cuda_hostpatch.sh <relion git repo with 7f45a711> <out dir> <sm arch, e.g. 120> [cmake]
# env:   JOBS (build jobs, default nproc). Needs libtbb-dev (tt_prep.cpp uses tbb::spin_mutex).
set -euo pipefail
SRC=$1 OUT=$2 ARCH=$3 CMAKE=${4:-cmake}
REV=7f45a711105bc6c15976c2e47d087233d643f568
HERE=$(cd "$(dirname "$0")/../.." && pwd)/integrations/relion
rm -rf "$OUT"
git clone -q --shared --no-checkout "$SRC" "$OUT"
cd "$OUT"
git checkout -q "$REV"
git apply "$HERE/trees/galaxy-host-opt-7f45a711.patch"
mkdir -p src/acc/tt
cp "$HERE"/src_acc_tt/tt_prep.h "$HERE"/src_acc_tt/tt_prep.cpp src/acc/tt/
python3 - <<'PY'
p = "src/acc/acc_ml_optimiser_impl.h"
s = open(p).read()
anchor = "static omp_lock_t global_mutex;\n"
assert s.count(anchor) == 1, "anchor moved in " + p
s = s.replace(anchor, anchor + '\n#ifndef _TT_ENABLED\n#include "src/acc/tt/tt_prep.h"\n#endif\n')
open(p, "w").write(s)
p = "src/apps/CMakeLists.txt"
s = open(p).read()
old = 'file(GLOB REL_SRC "${CMAKE_SOURCE_DIR}/src/*.cpp" "${CMAKE_BINARY_DIR}/macros.cpp" "${CMAKE_SOURCE_DIR}/src/*.c" "${CMAKE_SOURCE_DIR}/src/acc/*.cpp" )'
assert s.count(old) == 1, "non-ALTCPU REL_SRC glob moved in " + p
s = s.replace(old, old[:-2] + ' "${CMAKE_SOURCE_DIR}/src/acc/tt/tt_prep.cpp" )')
open(p, "w").write(s)
# The tree's host reduction after wdiff2s.cpToHost() takes its inputs through operator~, which is the host buffer on
# TT/ALTCPU but the DEVICE pointer on CUDA (stock RELION reads wdiff2s[j], the host copy). Point those host reads at
# the host copy; the kernel arguments that want the device pointer are left alone.
import re
p = "src/acc/acc_ml_optimiser_impl.h"
s = open(p).read()
s, n = re.subn(r"(const XFLOAT \*w(?:sum|aa|xa)_p = )&\(~wdiff2s\)\[([^\]]*)\]", r"\1&wdiff2s[\2]", s)
assert n == 5, f"expected 5 host reads of ~wdiff2s in {p}, found {n}"
open(p, "w").write(s)
# tt_prep.cpp serializes its FFTW planning on RELION's CPU-backend lock, which only ALTCPU builds define.
with open("src/acc/tt/tt_prep.cpp", "a") as f:
    f.write("\ntbb::spin_mutex mkl_mutex;\n")
PY
"$CMAKE" -S . -B build -GNinja -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
  -DCUDA=ON -DCUDA_ARCH="$ARCH" -DALTCPU=OFF -DTT=OFF -DDoublePrec_ACC=OFF -DGUI=OFF -DFETCH_WEIGHTS=OFF \
  "-DCMAKE_CXX_FLAGS=-march=native -DTT_BP_AVX512"
ninja -C build -j"${JOBS:-$(nproc)}" refine_mpi mask_create postprocess
