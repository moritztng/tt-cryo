#!/bin/bash
# relion-xk + the bridge of a tree (native hand-out): its object is linked ahead of the library. usage: build_xn.sh <tree dir>
set -e
X=$HOME/rlx-full2/relion-xk; B=$X/build/src/apps; T=$1
F=$B/CMakeFiles/relion_lib.dir/flags.make
g() { grep "^$1 = " $F | sed "s/^$1 = //"; }
cd $B
nice -n 19 /usr/bin/mpicxx $(g CXX_DEFINES) $(g CXX_INCLUDES) $(g CXX_FLAGS) -o $X/tt_bridge.xn.o -c $T/integrations/relion/src_acc_tt/tt_bridge.cpp
/usr/bin/mpicxx -fPIC -std=c++17 -fopenmp -O3 -DNDEBUG CMakeFiles/refine_mpi.dir/refine_mpi.cpp.o $X/tt_bridge.xn.o -o $X/relion_refine_mpi_xn $(sed 's/.*-o ..\/..\/bin\/relion_refine_mpi //' CMakeFiles/refine_mpi.dir/link.txt)
ls -la $X/relion_refine_mpi_xn; strings $X/relion_refine_mpi_xn | grep -c "native hand-out on"; strings $X/relion_refine_mpi_xn | grep -c "SPLAT_SSE"
