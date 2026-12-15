#!/usr/bin/env bash
# run.sh <outdir> <ranks> <threads> <relion_refine_mpi args...>
# Timed RELION run: /usr/bin/time -v around mpirun, AICLK of every chip sampled at 1 Hz into
# <outdir>/aiclk.tsv for the whole run. Env: RELION_BIN, TT_RELION_BACKEND, PYTHONPATH, RLX_*.
set -u
out=$1 n=$2 j=$3; shift 3
mkdir -p "$out"
# One torch thread per bridge: RELION already runs ranks x --j threads on every core.
export TT_RELION_TORCH_THREADS=${TT_RELION_TORCH_THREADS:-1}
# A one-iteration arm is stopped from outside and never prints the profiler's exit table: keep it in a file per rank.
[ -n "${TT_RELION_PROFILE:-}" ] && export TT_RELION_PROFILE_FILE=${TT_RELION_PROFILE_FILE:-$out/prof}
here=$(cd "$(dirname "$0")" && pwd)
# Columns follow the glob (lexicographic: 0 1 10 11 ..), so the first line names the node of each column.
( printf 't'; for f in /sys/class/tenstorrent/*/tt_aiclk; do d=${f%/tt_aiclk}; printf '\t%s' "${d##*[!0-9]}"; done; echo
  while :; do printf '%s' "$(date +%s.%N)"; for f in /sys/class/tenstorrent/*/tt_aiclk; do
      printf '\t%s' "$(cat "$f")"; done; echo; sleep 1; done ) > "$out/aiclk.tsv" &
sampler=$!
trap 'kill $sampler 2>/dev/null' EXIT
date -u +%FT%TZ > "$out/start"
# vader single copy uses CMA, which fails between sibling ranks under kernel.yama.ptrace_scope=1 ("Read -1 ... errno = 1")
job() { /usr/bin/time -v -o "$out/time.txt" mpirun -n "$n" --oversubscribe --bind-to none --mca btl_vader_single_copy_mechanism none \
    -x PYTHONPATH -x OMP_WAIT_POLICY -x GOMP_SPINCOUNT -x GLIBC_TUNABLES -x MALLOC_MMAP_THRESHOLD_ -x MALLOC_TRIM_THRESHOLD_ -x TT_RELION_PREP_CACHE -x TT_RELION_PREP_CACHE_MB -x TT_RELION_PREP_CACHE_SHM -x TT_RELION_PREP_CACHE_FP16 -x TT_RELION_PREP_CACHE_MIN_CUR -x TT_RELION_RAW_SHM -x TT_RELION_RAW_SHM_MB -x MALLOC_ARENA_MAX -x TT_RELION_BIG_THREADS -x TT_RELION_SERVER_THREADS -x TT_RELION_BACKEND -x RLX_CHIPS -x RLX_CHIP_LIST -x RLX_CHIP_BASE -x RLX_CHIPS_PER_RANK -x RLX_LEASE_DIR -x RLX_LEASE_HOST \
    -x TT_RELION_KCHUNK -x TT_RELION_SPLIT -x TT_RELION_FIDELITY -x TT_RELION_DEV_CHUNK -x TT_RELION_PROFILE -x TT_RELION_PROFILE_FILE -x TT_RELION_TORCH_THREADS -x TT_RELION_BATCH -x TT_RELION_BATCH_ROWS -x TT_RELION_OWN_ROWS -x TT_RELION_OWN_FORM -x TT_RELION_PIX_DROP -x TT_RELION_OP_THREADS -x TT_RELION_OZ_ZIG -x TT_RELION_BATCH_WAIT_MS -x TT_RELION_IDLE_WAIT_MS -x TT_RELION_RESIDENT -x TT_RELION_RECORD -x TT_RELION_RECORD_N -x TT_RELION_RECORD_FROM -x TT_RELION_RECORD_SUMS -x TT_RELION_RECORD_SUMS_N -x TT_RELION_BATCHLOG -x TT_RELION_DIGITS -x TT_RELION_NORM_DIGITS -x TT_RELION_CAND_WINDOW -x TT_RELION_CAND_CAP -x TT_RELION_OCH -x TT_RELION_MIN_ORI -x TT_RELION_PREP -x TT_RELION_PREP_WISDOM -x TT_RELION_RECORD_PREP -x TT_RELION_RECORD_PREP_N -x TT_RELION_NICE -x TT_RELION_SERVER_CPUS -x RLX_RANK_CPUS -x TT_RELION_SWITCH_MS -x TT_RELION_YIELD_MS -x TT_RELION_STAGE -x TT_RELION_STAGE_DUE -x TT_RELION_STAGE_LEAD_MS -x TT_RELION_STAGE_MIN -x TT_RELION_SPLAT_ASYNC -x TT_RELION_KERNEL_CACHE -x TT_RELION_SYNC_SLEEP -x TT_RELION_SYNC_RECENT -x TT_RELION_CHIP_SHIFT -x TT_RELION_SPLAT_DEFER -x TT_RELION_SPLAT_BATCH -x TT_RELION_SPLAT_FLUSHERS -x TT_RELION_SPLAT_CHIP -x TT_RELION_SPLAT_CHIP_BATCH -x TT_RELION_SPLAT_CHIP_FLYING -x TT_RELION_SPLAT_ACC64 -x TT_RELION_SPLAT_BF16 -x TT_RELION_SPLAT_READ_BF16 -x TT_RELION_OWN_DIRECT -x TT_RELION_CHIP_TABLE -x TT_RELION_OWN_FOLD -x TT_RELION_PROJ_AHEAD -x TT_RELION_PROJ_OB -x TT_RELION_PROJ_OB_PIPE -x TT_RELION_PROJ_OB_G3 -x TT_RELION_PROJ_BLK16 -x TT_RELION_PROJ_OB_G3_BLK16 -x TT_RELION_WAVG_SIMD -x TT_RELION_PROJ_OB_T11 -x TT_RELION_WAVG -x TT_RELION_WAVG_BATCH -x TT_RELION_WAVG_WAIT_MS -x TT_RELION_SPLAT_ROW -x TT_RELION_SPLAT_AHEAD -x TT_RELION_SPLAT_YTILE -x TT_RELION_PLAN_CACHE -x LD_LIBRARY_PATH -x TT_RELION_TABLE_TURNS -x TT_RELION_ITER_CLOCK -x TT_RELION_GUEST -x TT_RELION_GUEST_MS -x TT_RELION_K_PACK -x TT_RELION_PAGE_GROUPS -x TT_RELION_COARSE_DIGITS -x TT_RELION_COARSE_NORM_DIGITS -x TT_RELION_COARSE_HIFI4 -x TT_RELION_HIFI4_LAYOUT -x TT_RELION_COARSE_PIPE -x TT_RELION_CAND_CAP_INIT -x TT_RELION_RMIN_ONCHIP -x TT_RELION_RMIN_EXACT -x TT_RELION_WAVG_FUSED -x TT_RELION_SUBPHASE -x TT_RELION_NATIVE -x TT_RELION_POOL_DIV -x TT_RELION_BATCH_WAIT_SCALE -x TT_RELION_SHELL_F32 -x TT_RELION_SHM_BF16 -x TT_RELION_SHM_FP16 -x TT_RELION_SHELL_BF16 -x TT_RELION_PIPE_FINE -x TT_RELION_PIPE_RPC -x TT_RELION_MAX_MODELS -x TT_RELION_OCH_HIFI4 -x TT_RELION_COARSE_MIN_WORK -x TT_RELION_FINE_MIN_WORK -x TT_RELION_BP_WORKERS -x TT_RELION_OWN_CAND -x TT_RELION_SYNC_QUANTILE -x TT_RELION_POWER_CACHE -x TT_RELION_WINDOW_PRUNED -x TT_RELION_SPLAT_READ_WORKERS -x TT_RELION_RECON_TIMES -x TT_METAL_THREADCOUNT \
    "$here/rank.sh" "$RELION_BIN" "$@" --j "$j" --cpu; }
# RLX_CLOCK=1: also write clock.tsv, RELION's own stdout lines with the time each arrived (iter/phases.py reads it)
if [ -n "${RLX_CLOCK:-}" ]; then job "$@" 2>&1 | python3 "$here/iter/clock.py" "$out/refine.log" "$out/clock.tsv"; rc=${PIPESTATUS[0]}
else job "$@" > "$out/refine.log" 2>&1; rc=$?; fi
date -u +%FT%TZ > "$out/end"
echo "rc=$rc" > "$out/rc"
exit $rc
