#!/bin/bash
# End-to-end 1x NVIDIA GPU benchmark runner (supports sm_80/sm_89/sm_90/sm_120).
# Expects /work/tt-cryo.tar.gz, /work/base_data.tar.gz, and /work/eer_data.tar staged.
# Usage: bash /work/run_1gpu_on_box.sh <label>   (e.g. l40s | rtx5090 | rtx4090 | rtxpro6000)
set -uo pipefail

LABEL=${1:-gpu}
W=/work
cd "$W"
rm -f DONE FAILED
LOG=$W/box.log
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
fail() { st "FAIL $*"; touch "$W/FAILED"; exit 1; }

st "starting 1-GPU benchmark box setup (label=$LABEL)"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm,compute_cap --format=csv >> "$LOG" 2>&1
nvidia-smi topo -m >> "$LOG" 2>&1 || true

# Detect CUDA_ARCH cleanly from live GPU (e.g. "8.9" -> "89", "12.0" -> "120")
CC=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ -n "$CC" ] || fail "could not detect compute_cap"
st "detected CUDA compute capability sm_${CC}"

# 1. Install build deps + Python if using nvidia/cuda base image
export DEBIAN_FRONTEND=noninteractive
st "installing apt deps"
apt-get update -qq >> "$LOG" 2>&1 && \
  apt-get install -y -qq --no-install-recommends \
    python3 python3-pip python3-dev cmake ninja-build git build-essential \
    libfftw3-dev libopenmpi-dev openmpi-bin libtiff-dev libpng-dev ca-certificates curl unzip \
    >> "$LOG" 2>&1 || fail "apt-get"

# 2. Unpack repo + datasets in parallel
st "unpacking repo, base_data, and eer_data"
mkdir -p "$W/repo" "$W/data" "$W/eer" "$HOME/.cache/tt-cryo"
tar -xzf "$W/tt-cryo.tar.gz" -C "$W/repo" & P1=$!
tar -xzf "$W/base_data.tar.gz" -C "$W/data" & P2=$!
tar -xf "$W/eer_data.tar" -C "$W/eer" & P3=$!
wait $P1 $P2 $P3 || fail "unpack"

# Pre-populate tt-cryo weights cache so zero HuggingFace/network fetches happen during timing
if [ -d "$W/data/weights" ]; then
  ln -sfn "$W/data/weights" "$HOME/.cache/tt-cryo/weights"
  st "linked cached weights: $(ls "$W/data/weights" | tr '\n' ' ')"
fi

# 3. Install PyTorch cu128 (supports sm_80, sm_89, sm_90, AND Blackwell sm_120!) + scipy/numpy
st "verifying/installing PyTorch cu128 + tt-cryo"
if ! python3 -c "import torch; assert torch.cuda.is_available(); x=torch.randn(16,16,device='cuda'); (x@x).sum().item(); print('torch ok:', torch.__version__)" >> "$LOG" 2>&1; then
  st "installing PyTorch cu128 wheel (required for sm_${CC})"
  pip install -q --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch >> "$LOG" 2>&1 || fail "pip torch cu128"
fi
pip install -q --no-cache-dir numpy scipy mrcfile >> "$LOG" 2>&1 || true
pip install -q --no-build-isolation --no-deps -e "$W/repo" >> "$LOG" 2>&1 || \
  pip install -q --no-deps -e "$W/repo" >> "$LOG" 2>&1 || fail "pip tt-cryo"

python3 -c "import torch, tt_cryo; x=torch.randn(32,32,device='cuda'); (x@x).sum().item(); print('VERIFIED:', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))" >> "$LOG" 2>&1 || fail "torch cuda smoke"

# 4. Build pinned RELION 5.0.x CUDA (BOTH stock upstream AND fair CPU-patched!)
SHA=7f45a711105bc6c15976c2e47d087233d643f568
st "cloning RELION 5.0 @ $SHA"
git clone -q https://github.com/3dem/relion "$W/relion-src" >> "$LOG" 2>&1 && \
  git -C "$W/relion-src" checkout -q "$SHA" >> "$LOG" 2>&1 || fail "git relion"

# Build fair-patched RELION 5 (apply coarse-blocking + nonzeroprob, plus host-fast if it applies & compiles cleanly)
cp -a "$W/relion-src" "$W/relion-fair"
APPLIED_PATCHES=""
for p in relion5-coarse-blocking.patch relion5-nonzeroprob.patch; do
  git -C "$W/relion-fair" apply "$W/repo/integrations/relion/$p" >> "$LOG" 2>&1 || fail "patch $p"
  APPLIED_PATCHES="$APPLIED_PATCHES $p"
done
# Also apply relion5-host-fast.patch if it applies cleanly (shared acc_ml_optimiser_impl.h host speedup)
if git -C "$W/relion-fair" apply --check "$W/repo/integrations/relion/relion5-host-fast.patch" >/dev/null 2>&1; then
  git -C "$W/relion-fair" apply "$W/repo/integrations/relion/relion5-host-fast.patch" >> "$LOG" 2>&1
  APPLIED_PATCHES="$APPLIED_PATCHES relion5-host-fast.patch"
fi
st "building RELION fair (sm_${CC}, patches:$APPLIED_PATCHES)"
mkdir -p "$W/relion-fair/build"
cmake -S "$W/relion-fair" -B "$W/relion-fair/build" -GNinja -DCUDA=ON -DCUDA_ARCH="$CC" \
  -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCMAKE_BUILD_TYPE=Release > "$W/cmake-fair.log" 2>&1 && \
  ninja -C "$W/relion-fair/build" -j"$(nproc)" refine refine_mpi > "$W/build-fair.log" 2>&1 || {
    st "WARN: fair build with extra patches failed; retrying with core 2 patches only"
    tail -20 "$W/build-fair.log" >> "$LOG"
    rm -rf "$W/relion-fair"
    cp -a "$W/relion-src" "$W/relion-fair"
    for p in relion5-coarse-blocking.patch relion5-nonzeroprob.patch; do
      git -C "$W/relion-fair" apply "$W/repo/integrations/relion/$p" >> "$LOG" 2>&1 || fail "patch $p"
    done
    mkdir -p "$W/relion-fair/build"
    cmake -S "$W/relion-fair" -B "$W/relion-fair/build" -GNinja -DCUDA=ON -DCUDA_ARCH="$CC" \
      -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCMAKE_BUILD_TYPE=Release > "$W/cmake-fair.log" 2>&1 && \
      ninja -C "$W/relion-fair/build" -j"$(nproc)" refine refine_mpi > "$W/build-fair.log" 2>&1 || {
        tail -30 "$W/build-fair.log" >> "$LOG"
        fail "relion-fair build"
      }
  }
st "RELION fair built (sm_${CC})"

# Build stock upstream RELION 5
st "building RELION stock upstream (sm_${CC})"
mkdir -p "$W/relion-src/build"
cmake -S "$W/relion-src" -B "$W/relion-src/build" -GNinja -DCUDA=ON -DCUDA_ARCH="$CC" \
  -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCMAKE_BUILD_TYPE=Release > "$W/cmake-stock.log" 2>&1 && \
  ninja -C "$W/relion-src/build" -j"$(nproc)" refine refine_mpi > "$W/build-stock.log" 2>&1 || {
    tail -30 "$W/build-stock.log" >> "$LOG"
    fail "relion-stock build"
  }
st "RELION stock built (sm_${CC})"

# 5. Build native UCSF MotionCor3 CUDA from source for exact sm_${CC} SASS (zero JIT penalty!)
MC3_BIN=""
st "cloning and building UCSF MotionCor3 CUDA from source (sm_${CC})"
if git clone -q --depth 1 https://github.com/czimaginginstitute/MotionCor3 "$W/mc3-src" >> "$LOG" 2>&1; then
  cd "$W/mc3-src"
  if [ ! -f /usr/local/cuda/lib64/libnvToolsExt.so ] && [ ! -f /usr/lib/x86_64-linux-gnu/libnvToolsExt.so ]; then
    sed -i 's/-lnvToolsExt//g' makefile11
  fi
  sed -i 's/\$(NVCC) -g -G -m64/$(NVCC) -m64 -Xlinker -no-pie/g' makefile11
  if make -j"$(nproc)" exe -f makefile11 CUDAHOME=/usr/local/cuda CONDA=/usr \
      CUFLAG="-Xptxas -dlcm=ca -O2 -gencode arch=compute_${CC},code=sm_${CC}" \
      > "$W/mc3_build.log" 2>&1 && [ -x "$W/mc3-src/MotionCor3" ]; then
    MC3_BIN="$W/mc3-src/MotionCor3"
    st "MotionCor3 native sm_${CC} built: $(ls -lh "$MC3_BIN")"
  else
    st "WARN: MotionCor3 source build failed; tail:"
    tail -25 "$W/mc3_build.log" >> "$LOG" 2>&1 || true
  fi
  cd "$W"
fi
if [ -z "$MC3_BIN" ]; then
  st "falling back to official MotionCor3 v1.0.1 Cuda122 binary"
  mkdir -p "$W/mc3-bin"
  if curl -fsSL -o "$W/mc3.zip" "https://github.com/czimaginginstitute/MotionCor3/releases/download/v1.0.1/MotionCor3_1.0.1_10-26-2023.zip" >> "$LOG" 2>&1 && \
     unzip -qo "$W/mc3.zip" -d "$W/mc3-bin" >> "$LOG" 2>&1; then
    MC3_BIN="$W/mc3-bin/MotionCor3_1.0.1_Cuda122_10-26-2023"
    chmod +x "$MC3_BIN"
  fi
fi

# 6. Start 1 Hz nvidia-smi telemetry and run benchmark suite
nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv -l 1 > "$W/smi.csv" 2>&1 &
SMI_PID=$!

st "running run_nvidia_benchmarks.py (label=$LABEL)"
python3 "$W/repo/benchmarks/nvidia/run_nvidia_benchmarks.py" \
  --data-dir "$W/data" \
  --relion-fair-bin "$W/relion-fair/build/bin" \
  --relion-stock-bin "$W/relion-src/build/bin" \
  --motioncor3-bin "$MC3_BIN" \
  --eer-dir "$W/eer/empiar-10424" \
  --work-dir "$W/bench_tmp" \
  --out "$W/results_${LABEL}.json" \
  --n-runs 3 >> "$LOG" 2>&1
RC=$?
kill "$SMI_PID" 2>/dev/null || true

if [ "$RC" -ne 0 ] || [ ! -s "$W/results_${LABEL}.json" ]; then
  fail "benchmark rc=$RC"
fi

st "ALL DONE rc=0"
touch "$W/DONE"
