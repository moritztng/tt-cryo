#!/bin/bash
# rlx-late la1.sh: the slab-list splat through RELION on chips 16-23 (K=4, 3 ranks, --j 288), tree ~/rlx-late/src.
# Pairs base (relion-xc) / lever (relion-xd), same environment: ld0 / ld1 at it026 (size 258, lsum's lg0 settings),
# le0 / le1 at it004 (size 152, the smallest shape at which the deferred splat is on). Compared arm against arm
# (pose rows, half maps) and timed by TTPROF. Each arm waits for closed nodes, never inside or within 15 min of a
# window. ls0 / ls1 (both relion-xd, it026): TT_RELION_SYNC_RECENT 0 / 8. lv0 / lv1 and ly0 / ly1 (it026), lw0 / lw1 (it004):
# relion-xd against relion-xf (relion5-splat-sse). touch ~/rlx-late/STOP ends it.
L=$HOME/rlx-late; cd $L; S=$L/runs/late.status; PY=$HOME/fleet/env/bin/python; R=$L/src/perf/rlx
say() { echo "$(date -u +%FT%TZ) la1 $*" >> $S; }
END=$(date -d ${GIVE_UP:?} +%s)
OWN="TT_RELION_OWN_DIRECT=1 TT_RELION_OWN_FOLD=1 TT_RELION_PROJ_AHEAD=1 TT_RELION_SPLAT_AHEAD=32 TT_RELION_BATCHLOG=1 TT_RELION_WAVG=252"
. $HOME/rlx-full2/win.sh
nodes_closed() { for n in "$@"; do [ -z "$(cat /proc/driver/tenstorrent/$n/pids 2>/dev/null)" ] || return 1; done; }
wait_free() { until { ! inwin && nodes_closed "$@"; }; do
    [ -e $L/STOP ] && { say STOP; exit 3; }; [ -e $HOME/fleet/HANDBACK ] && { say HANDBACK; exit 3; }
    [ $(date +%s) -ge $END ] && { say "gave up: chips never free"; exit 3; }; sleep 10; done; }
# LIST / K: the chips (TT_VISIBLE_DEVICES ids, node = id + 8) and how many a follower rank gets. Default 16-23, K=4.
LIST=${LIST:-16,17,18,19,20,21,22,23}; K=${K:-4}; NODES=$(echo $LIST | tr , "\n" | while read c; do echo $((c + 8)); done | tr "\n" " ")
say "armed arms [${ARMS:=ld0 ld1 le0 le1}] src $(cat src/SHA 2>/dev/null) xd $(md5sum relion-xd/build/bin/relion_refine_mpi | cut -c1-8)"
for a in $ARMS; do
  case $a in le*|lw*|lh*|lj*|lu*) it=3;; *) it=25;; esac; it1=$(printf %03d $((it + 1)))
  case $a in *0) bin=$HOME/rlx-lsum/relion-xc;; *1) bin=$L/relion-xd;; esac
  case $a in l[vwy]0) bin=$L/relion-xd;; l[vwy]1) bin=$L/relion-xf;; esac                                     # lv (it026) / lw (it004): slab splat scalar / SSE2 rows
  case $a in l[gh]*) bin=$L/relion-xg;; esac                                                              # lg (it026) / lh (it004): relion5-splat-chip off / on, one binary
  x=""; case $a in ls*) bin=$L/relion-xd; x=" TT_RELION_SYNC_RECENT=$(( ${a#ls} * 8 ))";; esac     # ls0 / ls1: the sleep predicted from the shortest ever / of the last 8
  case $a in l[ijm]*) bin=$L/relion-xh;; esac                                                              # li (it026) / lj (it004): the chip splat with the translations summed on the cores, off / on
  case $a in l[ghijm]1) x=" TT_RELION_SPLAT_CHIP=100";; esac
  case $a in lp*|lq*) bin=$L/relion-xh;; esac; case $a in lp[13]|lq[13]) x=" TT_RELION_WAVG_FUSED=252";; esac    # lp0 lp1 lp3 lp2 (it026): the wavg from the fine pass's shell rows off / on / on / off, tree T=../rlx-late/src.<sha>
  RB=$bin/build/bin/relion_refine_mpi
  case $a in ln*) bin=$HOME/rlx-full2/relion-xk; RB=$bin/relion_refine_mpi_xn;; esac; case $a in ln[13]) x=" TT_RELION_NATIVE=1";; esac   # ln0 ln1 ln3 ln2 (it026): the hand-out in Python / in the bridge / bridge / Python, T=../rlx-full2/src.77d4aa96 (rlx-global2 b4762d05 merged)
  case $a in lr*|lu*|lt*) bin=$HOME/rlx-full2/relion-xp; RB=$bin/build/bin/relion_refine_mpi;; esac; case $a in lr[13]|lu1|lt[13]) x=" TT_RELION_WAVG_FUSED=252";; esac   # lr0 lr1 lr3 lr2 (it026): the fused wavg off / on / on / off with the hand-out in the bridge, full9's binary, T=../rlx-late/src.<merge sha>
  echo "# RLX-LATE CHIPS $LIST (rlx-late $(date -u +%FT%H:%MZ)): anx ~/rlx-late/la1.sh, RELION arm $a (K=$K, it$it1, <= 7 min) under the lease flock, waits for closed nodes and the end of any window; touch ~/rlx-late/STOP ends it." >> $HOME/fleet/HOLDER
  ran=0
  for try in $(seq 2000); do
    [ -e $L/STOP ] && { say STOP; exit 3; }
    [ -e runs/$a/run_it${it1}_data.star ] && break
    wait_free $NODES; t0=$(date +%s)
    env END=$END IT=$it LIST=$LIST K=$K J=288 B=$(basename $bin) RBIN=$RB ARMS=$a "ENV_$a=$OWN$x" MAX_S=420 ./lf.sh
    [ -e runs/$a/run_it${it1}_data.star ] && break
    [ $(( $(date +%s) - t0 )) -gt 60 ] && ran=$((ran + 1))
    [ $ran -ge 2 ] && { say "$a failed twice, no more tries"; break; }; sleep 30
  done
  ref=runs/${a%?}0
  if [ -e runs/$a/run_it${it1}_data.star ]; then
    if [ $ref != runs/$a ] && [ -e $ref/run_it${it1}_data.star ]; then
      echo "cmp $(basename $ref) $a" >> $S; $PY $R/star_cmp.py $ref/run_it${it1}_data.star runs/$a/run_it${it1}_data.star >> $S 2>&1
      $PY $R/d32_cmp.py $((it + 1)) $ref runs/$a 2>&1 | tail -1 >> $S; fi
    grep -h "TTPROF.*\(oneParticle\|storeWeightedSums\| wavg \| backproject \|splat_\|shared_splat\)" runs/$a/prof* 2>/dev/null | tail -24 >> $S
  else
    tail -5 runs/$a/refine.log 2>/dev/null | cut -c1-300 >> $S; grep -h "Traceback\|Error\|declined" -A3 runs/$a/* 2>/dev/null | head -20 | cut -c1-300 >> $S
  fi
done
echo "# RLX-LATE (rlx-late $(date -u +%FT%H:%MZ)): la1.sh ended, nothing of rlx-late armed on chips." >> $HOME/fleet/HOLDER
say done
