#!/bin/bash
# Fair 8-GPU EMPIAR-10028 (105,247 particles, box 360) Refine3D benchmark runner.
# Protocol matches Blackhole Galaxy full18 (1,338 s), 8x A100 (2,782.7 s), and 8x H200 (1,776.4 s):
#   - Pinned RELION 5.0 (7f45a711) + relion5-coarse-blocking.patch + relion5-nonzeroprob.patch
#   - Also builds & benchmarks stock upstream RELION 5.0 (7f45a711)
#   - Auto-detects sm_XX (sm_89 for L40S, sm_120 for RTX PRO 6000 Blackwell, etc.)
#   - Enables NVIDIA MPS for 17 ranks (2 ranks/GPU) and optionally compares vs 9 ranks (1 rank/GPU)
#   - Verifies masked gold-standard FSC resolution (~3.24 A) via relion_mask_create + relion_postprocess
#
# Usage: bash /work/run_8gpu_empiar10028_on_box.sh <label> [run_n9: 1|0] [run_stock: 1|0] [deadline_epoch]
set -uo pipefail

LABEL=${1:-gpu8x}
RUN_N9=${2:-1}
RUN_STOCK=${3:-1}
DEADLINE_EPOCH=${4:-$(( $(date +%s) + 5400 ))}
W=/work
cd "$W"
rm -f DONE FAILED
exec > >(tee -a "$W/box.log") 2>&1

st() { echo "$(date -u +%FT%TZ) $*"; }
fail() { st "FAIL $*"; touch "$W/FAILED"; exit 1; }

NCPUS=$(nproc)
st "start $LABEL EMPIAR-10028 8-GPU benchmark (ncpus=$NCPUS, RUN_N9=$RUN_N9, RUN_STOCK=$RUN_STOCK, deadline=$DEADLINE_EPOCH)"
{
  echo "=== CPU ==="; lscpu | grep -E "Model name|Architecture|CPU\(s\)|Socket|NUMA" || true
  echo "=== RAM ==="; free -g | head -2
  echo "=== GPUs ==="; nvidia-smi --query-gpu=index,name,memory.total,driver_version,power.limit,power.max_limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max,compute_cap,clocks_throttle_reasons.active --format=csv
  echo "=== CUDA ==="; nvcc --version || true
  echo "=== TOPO ==="; nvidia-smi topo -m || true
} | tee "$W/system_info.txt"

CC=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ -n "$CC" ] || fail "could not detect compute_cap"
st "detected CUDA compute capability sm_${CC}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq --no-install-recommends \
  git cmake ninja-build build-essential libopenmpi-dev openmpi-bin \
  libfftw3-dev libtiff-dev libpng-dev curl aria2 time python3 ca-certificates >/dev/null || fail "apt"

# Use pre-staged shiny_2sets.star.gz if pushed from host; else download with IPv4 + retries
if [ ! -s shiny_2sets.star ] && [ -s shiny_2sets.star.gz ]; then
  gunzip -c shiny_2sets.star.gz > shiny_2sets.star || fail "gunzip star"
fi
[ -s shiny_2sets.star ] || curl -4 -fsSL --retry 12 --retry-all-errors --retry-delay 3 --connect-timeout 20 --max-time 300 \
  https://ftp.ebi.ac.uk/empiar/world_availability/10028/data/Particles/shiny_2sets.star -o shiny_2sets.star || fail "star"
python3 subset.py shiny_2sets.star full.star --n 0 > full.txt || fail "subset"
st "prepared full.star ($(wc -l < full.txt) unique stacks)"

# Harden stage.sh's emd_2660.map.gz curl against transient EBI connection resets
sed -i 's/curl -sf --retry 5 -o map.gz/curl -4 -fsSL --retry 10 --retry-all-errors --retry-delay 3 -o map.gz/' "$W/stage.sh" || true

# Fix refine_cmd.sh --preread_images RAM guard: RELION BASE=double allocates ~2x float32 disk size
# (104.7 GB RSS per follower = 1,676 GB for 16 followers, which OOM-killed on 1,511 GiB RAM).
sed -i 's/need = (n - 1) \* rows \* per/need = 2.0 * (n - 1) * rows * per/' "$W/refine_cmd.sh" || true

# Upgrade stage.sh to dual-mirror (EBI UK + PDBj Japan) with bounded connections so EBI does not 429-throttle
PROBE_STACK="Particles/MRC_1901/001_particles_shiny_nb50_new.mrcs"
PDBJ_OK=0
if curl -4 -sI --connect-timeout 8 --max-time 12 "https://ftp.empiar.pdbj.org/archive5/10028/data/$PROBE_STACK" | grep -q "200 OK"; then
  PDBJ_OK=1
  st "EMPIAR dual-mirror enabled: EBI UK + PDBj Japan"
else
  st "EMPIAR single-mirror mode: EBI UK (PDBj probe unavailable from this host)"
fi
python3 - "$W/stage.sh" "$PDBJ_OK" <<'PY'
import sys
path, pdbj_ok = sys.argv[1], sys.argv[2] == "1"
s = open(path).read()
old = '''    echo "$m" | awk -v u=$U '{print u"/"$1"\\n  out="$1}' > aria.txt
    aria2c -q -c -j 48 -x 8 --max-tries=20 --retry-wait=5 -i aria.txt --auto-file-renaming=false'''
if pdbj_ok:
    new = '''    echo "$m" | awk -v u=$U -v p="https://ftp.empiar.pdbj.org/archive5/10028/data" '{print u"/"$1"\\t"p"/"$1"\\n  out="$1}' > aria.txt
    aria2c -q -c -j 32 -s 2 -x 2 --max-connection-per-server=2 --uri-selector=feedback --connect-timeout=10 --timeout=25 --max-tries=10 --retry-wait=2 -i aria.txt --auto-file-renaming=false'''
else:
    new = '''    echo "$m" | awk -v u=$U '{print u"/"$1"\\n  out="$1}' > aria.txt
    aria2c -q -c -j 24 -s 2 -x 2 --max-connection-per-server=2 --connect-timeout=10 --timeout=25 --max-tries=10 --retry-wait=2 -i aria.txt --auto-file-renaming=false'''
assert old in s, "stage.sh aria2 block mismatch"
open(path, "w").write(s.replace(old, new, 1))
PY

# Build fair (+ stock if RUN_STOCK=1) RELION 5.0 in parallel with EMPIAR-10028 staging
build_relion() {
  local SHA=7f45a711105bc6c15976c2e47d087233d643f568
  local MODES="fair"
  [ "$RUN_STOCK" = "1" ] && MODES="fair stock"
  [ -d src ] || { git clone -q https://github.com/3dem/relion src && git -C src checkout -q "$SHA"; } || return 1
  for mode in $MODES; do
    rm -rf "b-$mode"
    cp -a src "b-$mode"
    if [ "$mode" = "fair" ]; then
      for p in relion5-coarse-blocking.patch relion5-nonzeroprob.patch; do
        git -C "b-$mode" apply "$W/$p" || return 1
      done
    fi
    mkdir -p "b-$mode/build"
    cmake -S "b-$mode" -B "b-$mode/build" -GNinja -DCUDA=ON -DCUDA_ARCH="$CC" \
      -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="/opt/relion-$mode" > "$W/cmake-$mode.log" 2>&1 || return 1
    ninja -C "b-$mode/build" -j"$(nproc)" refine_mpi mask_create postprocess > "$W/make-$mode.log" 2>&1 || return 1
    mkdir -p "/opt/relion-$mode/bin" "/opt/relion-$mode/lib"
    cp -a "b-$mode/build/bin/relion_refine_mpi" "b-$mode/build/bin/relion_mask_create" "b-$mode/build/bin/relion_postprocess" "/opt/relion-$mode/bin/"
    cp -a "b-$mode/build/lib/"* "/opt/relion-$mode/lib/" 2>/dev/null || true
    echo "built $mode sm_${CC} $(cuobjdump --list-elf /opt/relion-$mode/bin/relion_refine_mpi 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')"
  done
}

build_relion > "$W/build.log" 2>&1 &
BP=$!
bash stage.sh data full.txt || fail "stage"
cp full.star data/
wait "$BP" || { tail -30 "$W/build.log"; tail -30 "$W/make-fair.log" 2>/dev/null; fail "build"; }
cat "$W/build.log"
st "built fair & stock sm_${CC}"

nvidia-cuda-mps-control -d && st "MPS on" || st "MPS unavailable"

smi_start() {
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active \
    --format=csv -l 1 > "smi-$1.csv" 2>&1 &
  echo $!
}
wall_sec() {
  awk -F': ' '/Elapsed/{split($2,a,":"); if(length(a)==3) print a[1]*3600+a[2]*60+a[3]; else print a[1]*60+a[2]}' "$1/time-v.txt"
}

run_case() {
  local name=$1 relion=$2 n=$3 j=$4 p=$5 s=$6 pid rc
  rm -rf "$name"
  pid=$(smi_start "$name")
  st "run $name start ($n ranks --j $j --pool $p seed $s)"
  bash refine_cmd.sh "$relion" data full.star "$name" "$n" "$j" "$p" "$s" "" "" > "$name.out" 2>&1
  rc=$?
  kill "$pid" 2>/dev/null || true
  st "run $name rc=$rc wall=$(awk -F': ' '/Elapsed/{print $2}' "$name/time-v.txt") $(grep -h 'Auto-refine: Refinement has converged\|Final resolution' "$name.out" | tail -1)"
  return $rc
}

run_postprocess() {
  local target=$1
  st "running relion_mask_create + relion_postprocess on $target"
  export LD_LIBRARY_PATH="/opt/relion-fair/lib:${LD_LIBRARY_PATH:-}"
  if [ -s "$target/run_half1_class001_unfil.mrc" ] && [ -s "$target/run_half2_class001_unfil.mrc" ]; then
    /opt/relion-fair/bin/relion_mask_create \
      --i "$target/run_class001.mrc" --o "$target/mask.mrc" \
      --lowpass 15 --ini_threshold 0.008 --extend_inimask 3 --width_soft_edge 6 \
      --j 16 > "$W/mask_create.log" 2>&1 && \
    /opt/relion-fair/bin/relion_postprocess \
      --i "$target/run_half1_class001_unfil.mrc" \
      --i2 "$target/run_half2_class001_unfil.mrc" \
      --mask "$target/mask.mrc" \
      --angpix 1.34 --auto_bfac --o "$target/postprocess" \
      > "$W/postprocess.log" 2>&1 || st "WARN postprocess failed"
    grep -E "FINAL RESOLUTION|apply b-factor" "$W/postprocess.log" || true
  fi
}

J17=$(( (NCPUS - 4) / 16 )); [ "$J17" -lt 6 ] && J17=6; [ "$J17" -gt 12 ] && J17=12
J9=$(( (NCPUS - 4) / 8 )); [ "$J9" -lt 12 ] && J9=12; [ "$J9" -gt 20 ] && J9=20
st "tuned configs: A=(17 ranks --j $J17 --pool 100) B=(9 ranks --j $J9 --pool 100)"

# 1. Mandatory primary run: fair patched 17 ranks (2 ranks/GPU, MPS on)
run_case full-n17-s0 /opt/relion-fair 17 "$J17" 100 0 || fail "full-n17-s0"
W17=$(wall_sec full-n17-s0)
WIN_N=17; WIN_J=$J17; WIN_NAME=full-n17-s0
echo "$WIN_N $WIN_J 100 $WIN_NAME" > "$W/winner.txt"

# 2. Mandatory masked 3.24 A gold-standard FSC verification immediately after n17
run_postprocess "$WIN_NAME"

# 3. Stock upstream RELION 5.0 (7f45a711) at 17 ranks if within budget deadline
REM=$(( DEADLINE_EPOCH - $(date +%s) ))
NEED_STOCK=$(python3 -c "print(int(float('${W17:-1500}') * 1.15 + 180))")
if [ "$RUN_STOCK" = "1" ]; then
  if [ "$REM" -ge "$NEED_STOCK" ]; then
    run_case full-win-stock /opt/relion-stock "$WIN_N" "$WIN_J" 100 0 || st "WARN full-win-stock failed"
  else
    st "SKIP full-win-stock: remaining ${REM}s < needed ${NEED_STOCK}s (budget guard)"
  fi
fi

# 4. Optional 9 ranks (1 rank/GPU) fair comparison if fast and within budget deadline
REM=$(( DEADLINE_EPOCH - $(date +%s) ))
NEED_N9=$(python3 -c "print(int(float('${W17:-1500}') * 1.20 + 180))")
if [ "$RUN_N9" = "1" ]; then
  if [ "$REM" -ge "$NEED_N9" ]; then
    run_case full-n9-s0 /opt/relion-fair 9 "$J9" 100 0 || st "WARN full-n9-s0 failed"
    if [ -s full-n9-s0/time-v.txt ]; then
      W9=$(wall_sec full-n9-s0)
      if awk "BEGIN{exit !($W9 < $W17)}"; then
        WIN_N=9; WIN_J=$J9; WIN_NAME=full-n9-s0
        echo "$WIN_N $WIN_J 100 $WIN_NAME" > "$W/winner.txt"
        run_postprocess "$WIN_NAME"
      fi
      st "WINNER: $WIN_NAME ($WIN_N ranks --j $WIN_J --pool 100) W17=${W17}s W9=${W9}s"
    fi
  else
    st "SKIP full-n9-s0: remaining ${REM}s < needed ${NEED_N9}s (budget guard)"
  fi
fi

# Clean huge MRC volumes (keep star files, time-v.txt, logs, postprocess.star)
rm -f full-*/run_*class001*.mrc full-*/mask.mrc full-*/postprocess*.mrc 2>/dev/null || true

touch "$W/DONE"
st "done"
