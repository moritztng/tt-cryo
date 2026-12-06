#!/bin/bash
# End-to-end 1x NVIDIA H100 benchmark runner executed on an H100 GPU host.
# Expects /work/tmx3_h100_base_data.tar.gz, /work/tmx3_h100_eer_data.tar,
# and /work/tt-cryo.tar.gz already staged.
set -uo pipefail

W=/work
cd "$W"
rm -f DONE FAILED
LOG=$W/box.log
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

st "starting H100 benchmark box setup"
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm --format=csv >> "$LOG" 2>&1

# 1. Install minimal build deps for RELION-5 CUDA & MotionCor3
st "installing apt build deps"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >> "$LOG" 2>&1 && \
  apt-get install -y -qq --no-install-recommends \
    cmake ninja-build git libfftw3-dev libopenmpi-dev openmpi-bin libtiff-dev libpng-dev ca-certificates curl unzip \
    >> "$LOG" 2>&1 || { st "FAIL apt-get"; touch FAILED; exit 1; }

# 2. Unpack repo + base datasets + EMPIAR-10424 EER movies in parallel
st "unpacking repo, base datasets, and EMPIAR-10424 EER movies"
mkdir -p "$W/repo" "$W/data" "$W/eer"
tar -xzf "$W/tt-cryo.tar.gz" -C "$W/repo" & P1=$!
tar -xzf "$W/tmx3_h100_base_data.tar.gz" -C "$W/data" & P2=$!
tar -xf "$W/tmx3_h100_eer_data.tar" -C "$W/eer" & P3=$!
wait $P1 $P2 $P3 || { st "FAIL unpack"; touch FAILED; exit 1; }

# 3. Install tt-cryo editable (no-deps for torch since PyTorch CUDA is preinstalled)
st "installing tt-cryo"
pip install -q --no-build-isolation --no-deps -e "$W/repo" >> "$LOG" 2>&1 || \
  pip install -q --no-deps -e "$W/repo" >> "$LOG" 2>&1 || { st "FAIL pip install"; touch FAILED; exit 1; }
python3 -c "import scipy" 2>/dev/null || pip install -q scipy >> "$LOG" 2>&1 || true
python3 -c "import torch, tt_microscopy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" >> "$LOG" 2>&1 || { st "FAIL python import"; touch FAILED; exit 1; }

# 4. Build pinned RELION 5.0.x CUDA (sm_90 for H100 Hopper, fair CPU patches, refine + refine_mpi only)
st "cloning and building RELION 5.0 CUDA (sm_90, refine + refine_mpi)"
SHA=7f45a711105bc6c15976c2e47d087233d643f568
git clone -q https://github.com/3dem/relion "$W/relion-src" >> "$LOG" 2>&1 && \
  git -C "$W/relion-src" checkout -q "$SHA" >> "$LOG" 2>&1 || { st "FAIL git relion"; touch FAILED; exit 1; }
for p in relion5-coarse-blocking.patch relion5-nonzeroprob.patch; do
  git -C "$W/relion-src" apply "$W/repo/integrations/relion/$p" >> "$LOG" 2>&1 || { st "FAIL patch $p"; touch FAILED; exit 1; }
done
mkdir -p "$W/relion-src/build"
cd "$W/relion-src/build"
cmake .. -GNinja -DCUDA=ON -DCUDA_ARCH=90 -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCMAKE_BUILD_TYPE=Release \
  > "$W/cmake.log" 2>&1 || { tail -40 "$W/cmake.log" >> "$LOG"; st "FAIL cmake"; touch FAILED; exit 1; }
ninja -j"$(nproc)" refine refine_mpi > "$W/build.log" 2>&1 || { tail -40 "$W/build.log" >> "$LOG"; st "FAIL ninja"; touch FAILED; exit 1; }
cd "$W"
st "RELION 5 CUDA built: $(ls -lh "$W/relion-src/build/bin/relion_refine" "$W/relion-src/build/bin/relion_refine_mpi" | tr '\n' ' ')"

# 4b. Install native UCSF MotionCor3 CUDA (prefer official v1.0.1 Cuda122 binary, fallback to sm_90 source build)
MC3_BIN=""
st "installing native UCSF MotionCor3 CUDA"
mkdir -p "$W/mc3-bin"
if curl -fsSL -o "$W/mc3.zip" "https://github.com/czimaginginstitute/MotionCor3/releases/download/v1.0.1/MotionCor3_1.0.1_10-26-2023.zip" >> "$LOG" 2>&1 && \
   unzip -qo "$W/mc3.zip" -d "$W/mc3-bin" >> "$LOG" 2>&1; then
  CAND="$W/mc3-bin/MotionCor3_1.0.1_Cuda122_10-26-2023"
  chmod +x "$CAND"
  if "$CAND" -h > "$W/mc3_help.log" 2>&1 || grep -q "InEer" "$W/mc3_help.log" 2>/dev/null; then
    MC3_BIN="$CAND"
    st "MotionCor3 official binary ready: $(ls -lh "$MC3_BIN")"
  else
    st "WARN: official MotionCor3 binary failed -h check (ldd below); falling back to sm_90 source build"
    ldd "$CAND" >> "$LOG" 2>&1 || true
    tail -10 "$W/mc3_help.log" >> "$LOG" 2>&1 || true
  fi
fi

if [ -z "$MC3_BIN" ]; then
  st "cloning and building MotionCor3 CUDA from source (sm_90)"
  if git clone -q --depth 1 https://github.com/czimaginginstitute/MotionCor3 "$W/mc3-src" >> "$LOG" 2>&1; then
    cd "$W/mc3-src"
    if [ ! -f /usr/local/cuda/lib64/libnvToolsExt.so ] && [ ! -f /usr/lib/x86_64-linux-gnu/libnvToolsExt.so ]; then
      sed -i 's/-lnvToolsExt//g' makefile11
    fi
    # Prebuilt LibSrc/Lib/libmrcfile.a is non-PIE on Ubuntu 22.04+: pass -Xlinker -no-pie to NVCC link step
    sed -i 's/\$(NVCC) -g -G -m64/$(NVCC) -m64 -Xlinker -no-pie/g' makefile11
    if make -j"$(nproc)" exe -f makefile11 CUDAHOME=/usr/local/cuda CONDA=/usr \
        CUFLAG="-Xptxas -dlcm=ca -O2 -gencode arch=compute_90,code=sm_90" \
        > "$W/mc3_build.log" 2>&1 && [ -x "$W/mc3-src/MotionCor3" ]; then
      MC3_BIN="$W/mc3-src/MotionCor3"
      st "MotionCor3 CUDA built from source: $(ls -lh "$MC3_BIN")"
    else
      st "WARN: MotionCor3 source build failed; tail:"
      tail -25 "$W/mc3_build.log" >> "$LOG" 2>&1 || true
    fi
    cd "$W"
  fi
fi

# 5. Start continuous 1 Hz nvidia-smi log and run all benchmarks
nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,utilization.gpu,memory.used --format=csv -l 1 > "$W/smi.csv" 2>&1 &
SMI_PID=$!

st "running run_h100_benchmarks.py"
python3 "$W/repo/benchmarks/h100/run_h100_benchmarks.py" \
  --data-dir "$W/data" \
  --relion-bin "$W/relion-src/build/bin" \
  --motioncor3-bin "$MC3_BIN" \
  --eer-dir "$W/eer/empiar-10424" \
  --mc3-ref-dir "$W/motioncor3_cuda_ref" \
  --work-dir "$W/bench_tmp" \
  --out "$W/results_h100.json" \
  --n-runs 3 >> "$LOG" 2>&1
RC=$?
kill "$SMI_PID" 2>/dev/null || true

if [ -d "$W/motioncor3_cuda_ref" ]; then
  st "archiving motioncor3_cuda_ref"
  tar -czf "$W/motioncor3_cuda_ref.tar.gz" -C "$W" motioncor3_cuda_ref >> "$LOG" 2>&1 || true
  ls -lh "$W/motioncor3_cuda_ref.tar.gz" >> "$LOG" 2>&1 || true
fi

if [ "$RC" -ne 0 ] || [ ! -s "$W/results_h100.json" ]; then
  st "FAIL benchmark rc=$RC"
  touch "$W/FAILED"
  exit 1
fi

st "ALL DONE rc=0"
touch "$W/DONE"
