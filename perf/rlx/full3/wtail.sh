#!/bin/bash
# rlx-full3: one-iteration arms in the tail of the full job's own HOLDER.windows line. wfull2.sh closes the line on the
# box when the job ends; this puts the line back within a second, waits for wfull2.sh to exit and runs wd130.sh, which
# closes the line when its arms end. No tail if the job did not end rc=0 or under 8 min of the line are left.
# usage: PID=<wfull2.sh pid> START=<epoch> END=<epoch> T=src.<sha> TAG=full6 ARMS="..." ./wtail.sh
R=$HOME/rlx-full2; S=$R/runs/full3.status; W=$HOME/fleet/HOLDER.windows
: ${PID:?} ${START:?} ${END:?} ${T:?} ${TAG:?} ${ARMS:?}
say() { echo "$(date -u +%FT%TZ) tail $* load1 $(cut -d' ' -f1 /proc/loadavg)" >> $S; }
a=$(date -u -d @$START +%FT%H:%MZ)
line=$(grep "^rlx-full3 $a " $W | grep -v CLOSED | tail -1); [ -n "$line" ] || { say "no open line at $a"; exit 2; }
while kill -0 $PID 2>/dev/null; do
  if [ -z "$kept" ] && grep "^rlx-full3 $a " $W | grep -q "CLOSED EARLY .* full job ended rc=0)"; then
    [ $(( END - $(date +%s) )) -lt 480 ] && { say "none: under 8 min left"; exit 0; }
    LINE="$line" A="rlx-full3 $a " python3 -c '
import os
w = os.path.expanduser("~/fleet/HOLDER.windows"); a = os.environ["A"]
out = [os.environ["LINE"] + "\n" if l.startswith(a) and "CLOSED EARLY" in l else l for l in open(w)]
open(w, "w").writelines(out)'
    kept=1; say "line kept to $(date -u -d @$END +%H:%MZ) for the tail arms"
  fi
  sleep 1
done
[ -n "$kept" ] || { say "none: the job did not end rc=0"; exit 0; }
[ -e $R/STOP ] || [ -e $HOME/fleet/HANDBACK ] && { say "none: STOP or HANDBACK"; python3 $R/$T/perf/rlx/full3/winclose.py rlx-full3 "tail called off"; exit 0; }
export START END T ARMS
exec $R/$T/perf/rlx/full3/wd130.sh
