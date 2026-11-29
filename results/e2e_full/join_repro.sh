#!/usr/bin/env bash
# Does stock RELION's final joined map contain both halves when a half has more than one follower?
# 300-particle auto-refine, CPU only, no TT env: 5 ranks then 3 ranks, then gate4.py on both.
set -u
R=$HOME/rlx-e2e; o=$R/runs/joinrepro; mkdir -p $o; cd $R/full
H=$(grep -n "mrcs" full.star | head -1 | cut -d: -f1)
head -n $((H + 299)) full.star > $o/sub300.star
for n in 5 3; do
  d=$o/n$n; mkdir -p $d
  [ -e $d/run_class001.mrc ] && continue
  /usr/bin/time -v nice -n 19 mpirun -n $n $R/relion/build/bin/relion_refine_mpi --o $d/run --i $o/sub300.star --ref emd_2660.map --ini_high 60 \
    --firstiter_cc --auto_refine --split_random_halves --particle_diameter 360 --ctf --flatten_solvent --zero_mask --oversampling 1 \
    --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --norm --scale --pad 2 --sym C1 \
    --low_resol_join_halves 40 --random_seed 0 --dont_combine_weights_via_disc --pool 3 --j 4 > $d/refine.log 2> $d/time.txt
  echo "n$n rc=$? $(date -u +%FT%TZ)" >> $o/status
done
nice -n 19 env OMP_NUM_THREADS=4 $HOME/fleet/env/bin/python $R/runs/postproc/gate4.py $o/n5 $o/n3 > $o/gate4.out 2>&1
echo "done $(date -u +%FT%TZ)" >> $o/status
# ---- fix arm (join_fix.sh)
# Fix arm for join_repro.sh: same stock-tree binary, 3 ranks, point-to-point MPI block capped at 1 GiB so the
# block byte count fits an int (src/mpi.cpp relion_MPI_Send/Recv pass p2p_blocksize, default 4 GiB, as int count).
R=$HOME/rlx-e2e; o=$R/runs/joinrepro
while pgrep -f join_repro.sh > /dev/null; do sleep 30; done
d=$o/fix3; mkdir -p $d; cd $R/full
MAX_MPI_P2P_BLOCK=1073741824 /usr/bin/time -v nice -n 19 mpirun -n 3 $R/relion/build/bin/relion_refine_mpi --o $d/run --i $o/sub300.star --ref emd_2660.map --ini_high 60 \
  --firstiter_cc --auto_refine --split_random_halves --particle_diameter 360 --ctf --flatten_solvent --zero_mask --oversampling 1 \
  --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --norm --scale --pad 2 --sym C1 \
  --low_resol_join_halves 40 --random_seed 0 --dont_combine_weights_via_disc --pool 3 --j 6 > $d/refine.log 2> $d/time.txt
echo "fix3 rc=$? $(date -u +%FT%TZ)" >> $o/status
nice -n 19 env OMP_NUM_THREADS=4 $HOME/fleet/env/bin/python $R/runs/postproc/gate4.py $o/fix3 > $o/gate4_fix.out 2>&1
echo "done fix $(date -u +%FT%TZ)" >> $o/status
