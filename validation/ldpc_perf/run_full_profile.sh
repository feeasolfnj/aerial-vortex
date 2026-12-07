#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")/../.." && pwd)
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
out=${PROFILE_OUT:-$HOME/vortex-ldpc-perf-20261204}
data=${AERIAL_FULL_DATA:-$HOME/vortex-aerial-full-20261125}
sweep=${VORTEX_SWEEP:-$HOME/vortex-aerial-sweep-20261125}
mkdir -p "$out"
g++ -std=c++17 -O2 -Wall -Wextra -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" \
    -I"$base/build/sw" "$src/aerial-ldpc/full/full_host.cpp" -L"$base/build/sw/runtime" -lvortex -o "$out/full_host_profile"
for topo in c1-w4-t4 c2-w4-t32; do
    rt=$sweep/$topo/runtime
    case $topo in
        c1*) c=1; t=4; nt=16; kernels=$data;;
        c2*) c=2; t=32; nt=128; kernels=$data/sweep-kernels/nt128;;
    esac
    for rep in 1 2 3; do
        for enable in base detail; do
            echo "==== $topo $enable rep=$rep ===="
            envs=()
            [[ $enable = base ]] || envs+=(AERIAL_FULL_PROFILE=1)
            env -u AERIAL_FULL_PROFILE "${envs[@]}" LD_LIBRARY_PATH="$rt:$tools/llvm-vortex/lib" VORTEX_DRIVER=simx VORTEX_PROFILING=0 \
                timeout 120s "$out/full_host_profile" "$data" seed20261022 packed "$c" 4 "$t" 1 "$nt" "$kernels" 2>&1 | tee "$out/full-$topo-$enable-$rep.log"
        done
    done
done
