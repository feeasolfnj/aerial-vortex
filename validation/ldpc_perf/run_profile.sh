#!/usr/bin/env bash
set -euo pipefail
out=${PROFILE_OUT:-$HOME/vortex-ldpc-perf-20261204}
data=${AERIAL_LDPC_DATA:-$HOME/vortex-aerial-ldpc-20261125}
sweep=${VORTEX_SWEEP:-$HOME/vortex-aerial-sweep-20261125}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
mkdir -p "$out"
for topo in c1-w4-t4 c2-w4-t32; do
    rt=$sweep/$topo/runtime
    case $topo in c1*) nt=16;; c2*) nt=128;; esac
    for mode in 0 1 3 4 5 6 7; do
        echo "==== $topo simx mode=$mode ===="
        LD_LIBRARY_PATH="$rt:$tools/llvm-vortex/lib" VORTEX_DRIVER=simx VORTEX_PROFILING=$mode \
            timeout 90s "$data/native_host" "$data" 2 8 0 "$nt" 2>&1 | tee "$out/$topo-simx-mode$mode.log"
    done
done
