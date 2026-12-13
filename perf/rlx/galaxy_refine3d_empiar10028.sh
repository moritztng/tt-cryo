#!/usr/bin/env bash
# Reproduce the 32-chip Galaxy EMPIAR-10028 Refine3D headline (675.8 s, run140 in results/relion_galaxy_32chip.json).
#
# usage: galaxy_refine3d_empiar10028.sh <relion_refine_mpi> <python> <data_dir> <out_dir>
#   relion_refine_mpi  built by perf/rlx/build_relion_galaxy.sh (whole-tree host patch + src_acc_tt)
#   python             interpreter with ttnn installed (the device servers run under it)
#   data_dir           holds full.star (105,247 particles, box 360) and emd_2660.map
#   out_dir            created; RELION writes run_* there, run.sh writes timing and aiclk.tsv
# Environment below is the measured run, unchanged (only paths are parameters). 9 MPI ranks, 4 chips per worker
# rank, --j 192. Needs ~92 GB free in /dev/shm for the image caches. Score the maps with relion_postprocess.
set -uo pipefail
[ $# -eq 4 ] || { sed -n 2,10p "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
tree=$(cd "$here/../.." && pwd)
export RELION_BIN=$1 TT_RELION_PYTHON=$2
data=$3 out=$4
site=$("$2" -c 'import site; print(site.getsitepackages()[0])')
mkdir -p "$out"
export PYTHONPATH="$tree:$site"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
export RLX_CHIP_LIST=$(seq -s, 0 31)
export RLX_LEASE_HOST=$(hostname)
export TT_RELION_PREP_CACHE_SHM=/dev/shm/tt_cryo_prep_$$.bin
export TT_RELION_RAW_SHM=/dev/shm/tt_cryo_raw_$$.bin
trap 'rm -f "$TT_RELION_PREP_CACHE_SHM" "$TT_RELION_RAW_SHM"' EXIT
export TT_RELION_BACKEND=ttnn
export TT_RELION_SRV_HEAP=1
export TT_RELION_MODEL_PAD=1
export RLX_CHIPS_PER_RANK=4
export RLX_LEASE_DIR=/tmp/tt-bio-device-leases
export MALLOC_ARENA_MAX=4
export TT_RELION_DIGITS=13
export TT_RELION_TABLE_TURNS=16
export TT_RELION_PREP=1
export TT_RELION_POWER_CACHE=1
export TT_RELION_WINDOW_PRUNED=1
export TT_RELION_OZ_ZIG=1
export TT_RELION_SYNC_SLEEP=0.60
export TT_RELION_SYNC_QUANTILE=0.0
export TT_RELION_SYNC_RECENT=8
export TT_RELION_KERNEL_CACHE=1
export TT_RELION_STAGE=1
export TT_RELION_STAGE_DUE=0
export TT_RELION_STAGE_MIN=0
export TT_RELION_SPLAT_ASYNC=0
export TT_RELION_SHELL_BF16=1
export TT_RELION_SHM_BF16=0
export TT_RELION_SHM_FP16=1
export TT_RELION_OWN_FORM=1500
export TT_RELION_BATCH=64
export TT_RELION_BATCH_WAIT_MS=20
export TT_RELION_BATCH_WAIT_SCALE=0
export TT_RELION_BATCH_ROWS=16384
export TT_RELION_CAND_WINDOW=40
export TT_RELION_OWN_DIRECT=1
export TT_RELION_OWN_FOLD=1
export TT_RELION_CHIP_TABLE=1
export TT_RELION_PROJ_AHEAD=0
export TT_RELION_PROJ_BLK16=1
export TT_RELION_PROJ_OB_G3=6
export TT_RELION_PROJ_OB_G3_BLK16=6
export TT_RELION_SPLAT_AHEAD=8
export TT_RELION_RESIDENT=1
export TT_RELION_BATCHLOG=0
export TT_RELION_PROFILE=0
export TT_RELION_NATIVE=1
export TT_RELION_ITER_CLOCK=1
export TT_RELION_RECON_TIMES=1
export TT_RELION_WAVG=0
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export TT_RELION_WAVG_FUSED=110
export TT_RELION_PREP_CACHE=1
export TT_RELION_PREP_CACHE_FP16=1
export TT_RELION_PREP_CACHE_MIN_CUR=180
export TT_RELION_PREP_CACHE_MB=36864
export TT_RELION_RAW_SHM_MB=56320
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export TT_RELION_MAX_MODELS=2
export TT_RELION_PIPE_RPC=1
export TT_RELION_SPLAT_YTILE=0
export TT_RELION_POOL_DIV=1
export TT_RELION_POOL_REV=0
export TT_RELION_REF_FRAC=0.60
export TT_RELION_RMIN_EXACT=auto
export TT_RELION_COARSE_PIPE=1
export TT_RELION_COARSE_HIFI4=1
export TT_RELION_HIFI4_LAYOUT=1
export TT_RELION_OCH_HIFI4=12288
export TT_RELION_WAVG_SIMD=1
export TT_RELION_SHELL_F32=1
export TT_RELION_PIPE_FINE=1
export TT_RELION_BP_WORKERS=8
export TT_RELION_SERVER_THREADS=2
export TT_RELION_OWN_CAND=1
export TT_RELION_SPLAT_CHIP=220
export TT_RELION_SPLAT_CHIP_FLYING=4
export TT_RELION_SPLAT_ACC64=1
export TT_RELION_SPLAT_BF16=1
export TT_RELION_SPLAT_READ_BF16=1
export TT_RELION_SPLAT_READ_WORKERS=8
export TT_RELION_COARSE_MIN_WORK=0
export TT_RELION_FINE_MIN_WORK=0
export TT_RELION_SPLAT_DEFER=1
export TT_RELION_SPLAT_BATCH=16777216
export RLX_CLOCK=1

cd "$data" || exit 2
"$here/run.sh" "$out" 9 192 \
  --i full.star --ref emd_2660.map --ini_high 60 --firstiter_cc --auto_refine --split_random_halves \
  --particle_diameter 360 --ctf --flatten_solvent --zero_mask --oversampling 1 \
  --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 \
  --norm --scale --pad 2 --sym C1 --low_resol_join_halves 40 --random_seed 0 \
  --dont_combine_weights_via_disc --pool 40 --o "$out/run"
