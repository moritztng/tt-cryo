#!/bin/bash
# PROTOCOL grade of a finished full job, as rlx-e2e graded full4_L3: masked postprocess with the fixed seed-0 mask,
# FSC gate against the worst of the 3 GPU seed pairs minus 0.02 up to the masked resolution, and the join fit.
# usage: grade.sh TAG TREE   waits for "wfull2 done (TAG)" in S (default runs/full3.status). Lines: S, files runs/postproc/.
R=$HOME/rlx-full2; E=$HOME/rlx-e2e/runs; S=${S:-$R/runs/full3.status}; PY=$HOME/fleet/env/bin/python
t=${1:?}; T=${2:?tree dir}; o=$R/runs/$t; P=$R/runs/postproc; PP=$HOME/rlx/relion/build/bin/relion_postprocess
say() { echo "$(date -u +%FT%TZ) grade $t: $*" >> $S; }
mkdir -p $P
while ! grep -q "wfull2 done ($t)" $S; do sleep 10; done
[ -s $o/run_half1_class001_unfil.mrc ] && [ -s $o/run_class001.mrc ] || { say "no final maps, nothing graded"; exit 1; }
pp() { nice -n 19 $PP --i $1/run_half1_class001_unfil.mrc --mask $E/postproc/mask_s0.mrc --auto_bfac --angpix 1.34 --o $P/$2 > $P/$2_pp.out 2>&1
       awk "/FINAL RESOLUTION/{print \$NF}" $P/$2_pp.out; }
c=$(pp $E/full4_L3 check_full4_L3)      # the binary and flags must give the first job its recorded 3.23758
say "self-check postprocess of full4_L3: $c A (recorded 3.23758)"
r=$(pp $o tt_$t); b=$(awk "/apply b-factor of/{print \$NF}" $P/tt_${t}_pp.out)
say "masked resolution $r A, B $b; band [3.2266, 3.2704]: $(awk -v r="$r" "BEGIN{print (r>=3.2266&&r<=3.2704)?\"PASS\":\"FAIL\"}")"
: > $P/tt_${t}_fscgate.out
for m in run_class001.mrc run_half1_class001_unfil.mrc run_half2_class001_unfil.mrc; do
  echo "$m $(nice -n 19 env OMP_NUM_THREADS=8 $PY $R/$T/perf/rlx/fsc.py $E/ref_gpu_full_s0/$m $o/$m --floor $E/ref_gpu_full_s1/$m $E/ref_gpu_full_s2/$m --res=$r 2>&1 | tr "\n" " ")" >> $P/tt_${t}_fscgate.out
done
while read l; do say "fscgate $l"; done < $P/tt_${t}_fscgate.out
( cd $R/runs && nice -n 19 env OMP_NUM_THREADS=8 $PY $E/postproc/gate4.py $t > $P/tt_${t}_gate4.out 2>&1 )
say "join $(grep -m1 "fit c = " $P/tt_${t}_gate4.out)"
say "done"
