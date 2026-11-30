#!/bin/bash
# subset.sh <iteration> <out dir> [job run dir]: the full job's state after that iteration on every 8th particle (13,156), to continue
# one iteration from. The model and sampling are the job's own, so the image size and the candidate sets are the job's.
set -eu
it=$(printf %03d $1); D=$2; F=${3:-$HOME/rlx-e2e/runs/full4}/run_it$it
mkdir -p $D
awk '/^data_particles/{p=1} p && /mrcs/{n++; if(n%8!=1) next} {print}' ${F}_data.star > $D/run_it${it}_data.star
for f in half1_model half2_model sampling; do cp ${F}_$f.star $D/run_it${it}_$f.star; done
for f in half1_class001.mrc half2_class001.mrc; do ln -sf ${F}_$f $D/run_it${it}_$f; done
sed "s|$F|$D/run_it$it|g" ${F}_optimiser.star > $D/run_it${it}_optimiser.star
sed -i "s|$F|$D/run_it$it|g" $D/run_it${it}_half?_model.star
grep -c mrcs $D/run_it${it}_data.star
