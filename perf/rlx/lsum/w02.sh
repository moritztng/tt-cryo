#!/bin/bash
# rlx-lsum w02.sh: does the chip wavg hold where particles are wide? The full job's it002 cell (105,247 particles,
# chips 16-23, K=4, 3 ranks, rlx-wide's arm02.sh) on the joined RELION (relion-xc) with the job's switches:
# w2a with the wavg on the host, w2b with TT_RELION_WAVG=1. Compared with each other and with the reference dc37_T.
# arm02.sh refuses within 25 min of a whole-box window; this retries until GIVE_UP. touch ~/rlx-lsum/STOP ends it.
L=$HOME/rlx-lsum; cd $L; S=$L/runs/lsum.status; PY=$HOME/fleet/env/bin/python; SRC=${SRC:-src.t2}
say() { echo "$(date -u +%FT%TZ) w02 $*" >> $S; }
END=$(date -d ${GIVE_UP:-2026-11-29T18:00:00Z} +%s)
until [ $(date +%s) -ge $(date -d ${START:-2026-11-29T11:10:00Z} +%s) ]; do [ -e $L/STOP ] && exit 3; sleep 30; done   # an arm is 8-20 min: not before the booked window
until ! ps -eo args | grep -Eq "^/bin/bash ./[c]a1[0-9].sh"; do [ -e $L/STOP ] && exit 3; sleep 20; done
export TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1 TT_RELION_SPLAT_AHEAD=32
say "armed arms [w2a w2b] src $SRC"
for a in w2a w2b; do
  [ $a = w2b ] && export TT_RELION_WAVG=1
  until [ -e runs/$a/run_it002_data.star ]; do
    [ -e $L/STOP ] && { say STOP; exit 3; }; [ -e $HOME/fleet/HANDBACK ] && { say HANDBACK; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up before $a"; exit 3; }
    echo "# RLX-LSUM CHIPS 16-23 (rlx-lsum $(date -u +%FT%H:%MZ)): anx ~/rlx-lsum/w02.sh, RELION it002 arm $a (K=4, 3 ranks, <= 20 min), refuses within 25 min of a window, waits for closed nodes; touch ~/rlx-lsum/STOP ends it." >> $HOME/fleet/HOLDER
    W=$L E=$HOME/rlx-e2e SRC=../rlx-lsum/$SRC $L/$SRC/perf/rlx/wide/arm02.sh $a $L/relion-xc/build/bin/relion_refine_mpi 1200
    cat runs/$a.status >> $S
    [ -e runs/$a/run_it002_data.star ] || sleep 120
  done
  echo "TTW $a $(grep -h "^TTW " runs/$a/* 2>/dev/null | awk '{n++; s+=$3; c+=$7; p+=$5} END {if (n) printf "requests %d wall_s %.1f cpu_s %.1f particles %d", n, s, c, p}')" >> $S
done
echo "cmp w2a w2b" >> $S; $PY $L/$SRC/perf/rlx/star_cmp.py runs/w2a/run_it002_data.star runs/w2b/run_it002_data.star >> $S 2>&1
$PY $L/$SRC/perf/rlx/d32_cmp.py 2 runs/w2a runs/w2b 2>&1 | tail -1 >> $S
echo "# RLX-LSUM (rlx-lsum $(date -u +%FT%H:%MZ)): w02.sh ended, nothing of rlx-lsum armed on chips." >> $HOME/fleet/HOLDER
say done
