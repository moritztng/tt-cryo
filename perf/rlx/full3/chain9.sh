#!/bin/bash
# Before a full job on a new build: wait for this row's one-iteration arms to end, run prejob.sh on the build (host
# tests, it001 on the CPU against full5's), then start the job and its grade. Nothing starts if an it001 pose differs.
# usage: START=<epoch> END=<epoch> T=src.<sha> TAG=full9 [B=xp] [EXTRA="K=V K=V"] ./chain9.sh     lines: runs/full3.status
F=$HOME/rlx-full2; S=$F/runs/full3.status; D=$F/${T:?}/perf/rlx/full3; B=${B:-xp}; : ${START:?} ${END:?} ${TAG:?}
say() { echo "$(date -u +%FT%TZ) chain9 $*" >> $S; }
while pgrep -f '[w]d130.sh' > /dev/null; do sleep 10; done
[ -e $F/STOP ] || [ -e $HOME/fleet/HANDBACK ] && { say "$TAG called off: STOP or handback"; exit 0; }
T=$T B=$B $D/prejob.sh
grep "prejob cmp full5 ${B}1 it001" $S | tail -1 | grep -q "rows 105247 vs 105247 _rlnAngleRot differ 0 .*_rlnAngleTilt differ 0 .*_rlnAnglePsi differ 0 .*_rlnOriginXAngst differ 0 .*_rlnOriginYAngst differ 0 " || {
  say "$TAG called off: relion-$B it001 poses differ from full5's, or no check line"
  $HOME/fleet/env/bin/python $D/winclose.py rlx-full3 "called off, prejob check"; exit 1; }
cd $F
START=$START END=$END T=$T TAG=$TAG B=relion-$B EXTRA="${EXTRA:-}" setsid nohup $D/wfull3.sh > runs/wfull3_$TAG.out 2>&1 < /dev/null &
setsid nohup $D/grade.sh $TAG $T > runs/grade_$TAG.out 2>&1 < /dev/null &
say "$TAG started: $T relion-$B [${EXTRA:-}]"
