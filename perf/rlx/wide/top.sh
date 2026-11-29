#!/bin/bash
# after sep.sh, before judge.sh: the 8 particles of the m02 subset whose _rlnNormCorrection moved most under the Z
# form (m02z_a vs m02z_b), recorded with stock relion-x and with relion-c, for the float64 grade on pc.
cd $HOME/rlx-wide
tail --pid=${WAIT:?pid to wait on} -f /dev/null
echo "top start $(date -u +%FT%TZ)" >> build.status
T=$HOME/rlx-wide/runs/top_src; rm -rf $T; mkdir -p $T; cp runs/m02a_src/run_it001_* $T/
$HOME/fleet/env/bin/python - runs/m02z_a/run_it002_data.star runs/m02z_b/run_it002_data.star $T/run_it001_data.star > runs/top.status <<"PY"
import sys
def rows(p):
    part = False; cols = {}
    for line in open(p):
        s = line.split()
        if s and s[0].startswith("data_"):
            part = s[0] == "data_particles"
        if part and s and s[0].startswith("_rln"):
            cols[s[0]] = int(s[1].lstrip("#")) - 1
        yield line, (s if part and s and not s[0].startswith(("data_", "loop_", "_", "#")) else None), cols
a = [(s, dict(c)) for _, s, c in rows(sys.argv[1]) if s]; b = [s for _, s, c in rows(sys.argv[2]) if s]
c = a[0][1]; k = c["_rlnNormCorrection"]; im = c["_rlnImageName"]
d = sorted(((abs(float(x[k]) - float(y[k])) / float(x[k]), x[im], x[k], y[k], x[c["_rlnNrOfSignificantSamples"]]) for (x, _), y in zip(a, b)), reverse=True)[:8]
for r in d: print("%.2e %s stock %s Z %s coarse significant %s" % r)
keep = {r[1] for r in d}; out = []
for line, s, c in rows(sys.argv[3]):
    if s and s[c["_rlnImageName"]] not in keep: continue
    out.append(line)
open(sys.argv[3], "w").writelines(out)
PY
sed -i "s#$HOME/rlx-wide/runs/m02a_src/#$T/#g" $T/run_it001_optimiser.star
arm() { R=$HOME/rlx-wide DATA=$HOME/rlx-e2e/full READ= J=4 RANKS=3 N=8 REC=8 TO=1200 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 src/perf/rlx/wsum/prof_arm.sh "$@" $T/run_it001_optimiser.star 2; }
RELION_BIN=$HOME/rlx-e2e/relion-x/build/bin/relion_refine_mpi arm top_recx
RELION_BIN=$HOME/rlx-wide/relion-c/build/bin/relion_refine_mpi arm top_recc
echo "top done $(date -u +%FT%TZ)" >> build.status
