#!/bin/bash
# wg2k.sh: the product's K holding only the tiles a one-chunk pixel set fills (TT_RELION_K_PACK, default 1) against
# all 32 (=0), same tree T. First the float64 replay gate on chip CHIP with wg2t's records of the job's it004 (coarse
# calls at 285 pixels, fine calls after them), both ways, and the two digests beside each other; then, only if the
# packed legs pass, RELION arms at the job's FROM state in ABBA order (k1 k0 k0b k1b; the reference is k0).
# LIST, K, RANKS, J, POOL as wg4.sh. Status $G/$NAME.status, gate lines in $G/wg2a.status.
# Any other switch takes the same arms: SW=<variable> V1=<on value> V0=<off value> NO_GATE=1, EXTRA=,<k=v> for every arm.
G=$HOME/rlx-global2; T=${T:?tree}; P=${P:-k}; FROM=${FROM:-03}; N=${NAME:-wg2k}; C=${CHIP:-16}
X=$HOME/rlx-full2/relion-xc/build/bin/relion_refine_mpi; PY=$HOME/fleet/env/bin/python; S=$G/$N.status
say() { echo "$(date -u +%FT%TZ) wg2k $*" >> $S; }
if [ -z "${NO_GATE:-}" ]; then
  i=0; for rec in $G/runs/t04/rec/rec.*.pkl; do i=$((i + 1))
    T=$T CHIP=$C REC=$rec REF=${rec%.pkl}.ref64.npz RT=t04$i LIMIT=$($PY -c "import numpy as np, sys; print(len(np.load(sys.argv[1])['handled']))" ${rec%.pkl}.ref64.npz 2>/dev/null) \
      LEGS="k1 k0" GIVE_UP=${END_AT:-2026-11-30T06:00:00Z} bash $G/$T/perf/rlx/global/wg2a.sh
    say "digests t04$i k1 against k0: $($PY - $G/runs/gt04${i}_k1/d.npz $G/runs/gt04${i}_k0/d.npz <<'PYEOF' 2>&1 | tail -1
import sys
import numpy as np
a, b = (np.load(f, allow_pickle=True) for f in sys.argv[1:])
out = []
for k in a.files:
    x, y = a[k], b[k]
    same = x.shape == y.shape and np.array_equal(x, y)
    d = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if not same and x.shape == y.shape and x.dtype.kind in "fiu" else None
    out.append("%s %s" % (k, "equal" if same else "max diff %.3g" % d if d is not None else "differs"))
print("; ".join(out))
PYEOF
)"
  done
  [ "$(sed -n "/armed tree $T /,\$p" $G/wg2a.status | grep -c "gate t04[0-9] k1 \[\] PASS C")" = $i ] || { say "no PASS of the packed legs on $T, no arms"; exit 1; }
fi
cp $G/$T/perf/rlx/global/win.sh $G/win.sh
kv=TT_RELION_OWN_DIRECT=1,TT_RELION_OWN_FOLD=1,TT_RELION_CHIP_TABLE=1,TT_RELION_SPLAT_AHEAD=32,RELION_BIN=$X${EXTRA:-}
SW=${SW:-TT_RELION_K_PACK}; V=(${V0:-0} ${V1:-1})
echo "# RLX-GLOBAL2 CHIPS ${LIST:-16-23} (rlx-global2 $(date -u +%FT%H:%MZ)): anx ~/rlx-global2/$T/perf/rlx/global/wg2k.sh, four RELION arms of ~3 min under the lease flock, outside every window; touch ~/rlx-global2/STOP ends it." >> $HOME/fleet/HOLDER
G=$G END_AT=${END_AT:-2026-11-30T06:00:00Z} DATA=$HOME/rlx-e2e/full NAME=$N.arms P=$P FROM=$FROM STATE=${STATE:-$HOME/rlx-global/st/f03} REF=${P}${FROM}_k0 TREE=$G/$T \
  ARMS="$(for a in ${A:-k1 k0 k0b k1b}; do printf '%s%s_%s 1 %s %s,%s=%s;' $P $FROM $a $T $kv $SW ${V[${a:1:1}]}; done)" bash $G/$T/perf/rlx/global/wg4.sh
cat $G/$N.arms.status >> $S; say "done"
