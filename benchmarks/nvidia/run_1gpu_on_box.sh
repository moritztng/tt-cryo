#!/bin/bash
# End-to-end 1x NVIDIA GPU benchmark runner (supports sm_80/sm_89/sm_90/sm_120).
# Supports TWO staging modes:
#   - Slim mode (fast, ~81 MB upload): /work/tt-cryo.tar.gz + /work/slim_1gpu_data.tar.gz;
#     downloads EMPIAR-10424 (5 .eer + gain) & EMD-17754 half map directly from EBI at datacenter speed.
#   - Full mode: /work/tt-cryo.tar.gz + /work/base_data.tar.gz + /work/eer_data.tar.
#
# Usage: bash /work/run_1gpu_on_box.sh <label> [skip_relion: auto|0|1]
set -uo pipefail

LABEL=${1:-gpu}
SKIP_RELION=${2:-auto}
W=/work
cd "$W"
rm -f DONE FAILED
LOG=$W/box.log
st() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
fail() { st "FAIL $*"; touch "$W/FAILED"; exit 1; }

if [ "$SKIP_RELION" = "auto" ]; then
  if [ -s "$W/slim_1gpu_data.tar.gz" ] && [ ! -s "$W/base_data.tar.gz" ]; then
    SKIP_RELION=1
  else
    SKIP_RELION=0
  fi
fi

st "starting 1-GPU benchmark box setup (label=$LABEL, skip_relion=$SKIP_RELION)"
lscpu | grep -E "Model name|CPU\(s\)|NUMA" >> "$LOG" 2>&1 || true
free -g | head -2 >> "$LOG" 2>&1 || true
nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max,compute_cap,clocks_throttle_reasons.active --format=csv >> "$LOG" 2>&1
nvidia-smi topo -m >> "$LOG" 2>&1 || true

# Detect CUDA_ARCH cleanly from live GPU (e.g. "8.9" -> "89", "12.0" -> "120")
CC=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ -n "$CC" ] || fail "could not detect compute_cap"
st "detected CUDA compute capability sm_${CC}"

# 1. Install build deps + Python
export DEBIAN_FRONTEND=noninteractive
st "installing apt deps"
apt-get update -qq >> "$LOG" 2>&1 && \
  apt-get install -y -qq --no-install-recommends \
    python3 python3-pip python3-dev cmake ninja-build git build-essential \
    libfftw3-dev libopenmpi-dev openmpi-bin libtiff-dev libpng-dev ca-certificates curl unzip \
    >> "$LOG" 2>&1 || fail "apt-get"

# 2. Unpack repo + staged data, and start direct EBI downloads in parallel if in slim mode
st "unpacking repo and datasets"
mkdir -p "$W/repo" "$W/data" "$W/data/empiar_11807" "$W/eer/empiar-10424/Movies" "$HOME/.cache/tt-cryo"
tar -xzf "$W/tt-cryo.tar.gz" -C "$W/repo" || fail "unpack repo"
if [ -s "$W/base_data.tar.gz" ]; then
  tar -xzf "$W/base_data.tar.gz" -C "$W/data" || fail "unpack base_data"
elif [ -s "$W/slim_1gpu_data.tar.gz" ]; then
  tar -xzf "$W/slim_1gpu_data.tar.gz" -C "$W/data" || fail "unpack slim_1gpu_data"
else
  fail "missing base_data.tar.gz or slim_1gpu_data.tar.gz"
fi
if [ -s "$W/eer_data.tar" ]; then
  tar -xf "$W/eer_data.tar" -C "$W/eer" || fail "unpack eer_data"
fi

if [ -d "$W/data/weights" ]; then
  ln -sfn "$W/data/weights" "$HOME/.cache/tt-cryo/weights"
  st "linked cached weights: $(ls "$W/data/weights" | tr '\n' ' ')"
fi

# Fetch public EBI datasets in background while pip & MotionCor3 build run
fetch_ebi_public() {
  local ok=0
  local curl_opts=(-4 -fsSL --retry 12 --retry-all-errors --retry-delay 3 --connect-timeout 20 --max-time 600)

  # A. EMD-17754 half_map_1 (226,493,440 bytes uncompressed) for Blush 3D U-Net
  if [ ! -s "$W/data/empiar_11807/emd_17754_half_map_1.map" ]; then
    echo "downloading EMD-17754 half_map_1..."
    curl "${curl_opts[@]}" \
      "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-17754/other/emd_17754_half_map_1.map.gz" \
      -o "$W/data/empiar_11807/emd_17754_half_map_1.map.gz" && \
      gunzip -f "$W/data/empiar_11807/emd_17754_half_map_1.map.gz" || return 1
    local sz=$(stat -c%s "$W/data/empiar_11807/emd_17754_half_map_1.map" 2>/dev/null || echo 0)
    [ "$sz" -eq 226493440 ] || { echo "BAD EMD-17754 size=$sz"; return 1; }
    echo "EMD-17754 ok ($sz bytes)"
  fi

  # B. 5 EMPIAR-10424 Falcon 4 .eer movies + 8k gain reference (verified byte-exact)
  local base_url="https://ftp.ebi.ac.uk/empiar/world_availability/10424/data"
  cat > "$W/eer_manifest.txt" <<'EOF'
gainImage_8k_defMasked.mrc 268436480
Movies/FoilHole_24015406_Data_24016401_24016403_20200225_0015_Fractions.mrc.eer 179852006
Movies/FoilHole_24015407_Data_24016401_24016403_20200225_0016_Fractions.mrc.eer 179128262
Movies/FoilHole_24015406_Data_24016511_24016513_20200225_0015_Fractions.mrc.eer 179383398
Movies/FoilHole_24015405_Data_24016511_24016513_20200225_0014_Fractions.mrc.eer 178214566
Movies/FoilHole_24015405_Data_24016401_24016403_20200225_0014_Fractions.mrc.eer 177468246
EOF
  xargs -P 6 -n 2 bash -c '
    rel="$1"; expect="$2"; dst="/work/eer/empiar-10424/$rel"
    cur=$(stat -c%s "$dst" 2>/dev/null || echo 0)
    if [ "$cur" -eq "$expect" ]; then exit 0; fi
    mkdir -p "$(dirname "$dst")"
    for a in 1 2 3; do
      curl -4 -fsSL --retry 10 --retry-all-errors --retry-delay 3 --connect-timeout 20 --max-time 600 \
        "https://ftp.ebi.ac.uk/empiar/world_availability/10424/data/$rel" -o "$dst.part" && \
        got=$(stat -c%s "$dst.part" 2>/dev/null || echo 0) && \
        [ "$got" -eq "$expect" ] && mv "$dst.part" "$dst" && echo "ok $rel ($got B)" && exit 0
      rm -f "$dst.part"; sleep 5
    done
    echo "FAIL $rel (expected $expect)"; exit 1
  ' _ < "$W/eer_manifest.txt" || return 1
  return 0
}

fetch_ebi_public > "$W/ebi_fetch.log" 2>&1 &
EBI_PID=$!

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

# 4. Optional RELION 5.0 CUDA tutorial builds (skipped when SKIP_RELION=1)
RELION_ARGS=()
if [ "$SKIP_RELION" != "1" ]; then
  SHA=7f45a711105bc6c15976c2e47d087233d643f568
  st "cloning RELION 5.0 @ $SHA"
  git clone -q https://github.com/3dem/relion "$W/relion-src" >> "$LOG" 2>&1 && \
    git -C "$W/relion-src" checkout -q "$SHA" >> "$LOG" 2>&1 || fail "git relion"

  cp -a "$W/relion-src" "$W/relion-fair"
  APPLIED_PATCHES=""
  for p in relion5-coarse-blocking.patch relion5-nonzeroprob.patch; do
    git -C "$W/relion-fair" apply "$W/repo/integrations/relion/$p" >> "$LOG" 2>&1 || fail "patch $p"
    APPLIED_PATCHES="$APPLIED_PATCHES $p"
  done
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
  st "building RELION stock upstream (sm_${CC})"
  mkdir -p "$W/relion-src/build"
  cmake -S "$W/relion-src" -B "$W/relion-src/build" -GNinja -DCUDA=ON -DCUDA_ARCH="$CC" \
    -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCMAKE_BUILD_TYPE=Release > "$W/cmake-stock.log" 2>&1 && \
    ninja -C "$W/relion-src/build" -j"$(nproc)" refine refine_mpi > "$W/build-stock.log" 2>&1 || {
      tail -30 "$W/build-stock.log" >> "$LOG"
      fail "relion-stock build"
    }
  RELION_ARGS=(--relion-fair-bin "$W/relion-fair/build/bin" --relion-stock-bin "$W/relion-src/build/bin")
fi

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
    SASS=$(cuobjdump --list-elf "$MC3_BIN" 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')
    st "MotionCor3 native sm_${CC} built: $(ls -lh "$MC3_BIN") sass=[$SASS]"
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

# Wait for parallel EBI downloads to complete
st "waiting for EBI dataset fetch (pid=$EBI_PID)"
if ! wait "$EBI_PID"; then
  cat "$W/ebi_fetch.log" >> "$LOG"
  fail "ebi_fetch"
fi
cat "$W/ebi_fetch.log" >> "$LOG"
st "EBI datasets verified ready"

# 6. Start 1 Hz nvidia-smi telemetry and run benchmark suite
nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv -l 1 > "$W/smi.csv" 2>&1 &
SMI_PID=$!

st "running run_nvidia_benchmarks.py (label=$LABEL)"
python3 "$W/repo/benchmarks/nvidia/run_nvidia_benchmarks.py" \
  --data-dir "$W/data" \
  "${RELION_ARGS[@]}" \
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
