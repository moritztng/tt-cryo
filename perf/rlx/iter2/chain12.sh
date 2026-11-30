#!/bin/bash
# rlx-iter2 lever 5 on relion-ye, no code: the allocator keeps the volumes' pages between iterations. A rank frees and
# allocates 2.6 GB of volumes per iteration at image size 256 (7.5 GB at the last), each time through mmap, so every
# iteration faults them in again. mmap_max=0 puts them on the heap and trim_threshold keeps the freed heap; with one
# malloc_trim per run (lever 4) the next iteration reuses touched pages.
# v0 v1 v1b v0b: it026 + it027 from full5's it025, every 8th particle, chips 16-23, 9 ranks x --j 288, K=1, ABBA (0 = the job's setting).
# f3: it027 + the final iteration with the setting, against chain10's f2. The peak resident memory decides with the seconds.
export LIST=16,17,18,19,20,21,22,23 NR=9
B=$HOME/rlx-iter2/relion-ye/build/bin/relion_refine_mpi; . "$(dirname "$0")/lib.sh"
until grep -q "chain11 done" $S; do [ -e $HOME/fleet/HANDBACK ] && exit 0; sleep 60; done   # lever 4 first, on the same chips
H="GLIBC_TUNABLES=glibc.malloc.hugetlb=1:glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=1099511627776"
marm v0 8 900 "$J" chips ""
marm v1 8 900 "$J $H" chips ""
marm v1b 8 900 "$J $H" chips ""
marm v0b 8 900 "$J" chips ""
for it in 026 027; do cmp v0 v1 $it; cmp v1 v1b $it; done
for t in v0 v1 v1b v0b; do keep $t; done
marm f3 8 1500 "$J $H" chips 026
say "cmp f2 f3 final: $($PY $T/perf/rlx/star_cmp.py $I/runs/f2/run_data.star $I/runs/f3/run_data.star 2>&1 | tr '\n' ' ')"
keep f3
say "chain12 done"
