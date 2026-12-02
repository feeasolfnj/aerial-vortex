#!/usr/bin/env bash
set -uo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
build=$HOME/vortex/build
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
data=$HOME/vortex-aerial-full-20261125
out=$HOME/vortex-aerial-sweep-20261125
if ! VORTEX_FULL_BUILD_ONLY=1 VORTEX_FULL_BLOCK_THREADS=256 bash "$src/run_full.sh" simx seed20261022 packed > "$out/prepare-nt256.log" 2>&1; then
    tail -n 20 "$out/prepare-nt256.log"; exit 2
fi
for cfg in 2:8:32 8:4:32; do
    IFS=: read -r c w t <<< "$cfg"
    nt=$((w*t)); confdir=$out/c${c}-w${w}-t${t}
    mkdir -p "$confdir/runtime"
    cp "$build/sw/runtime/libvortex.so" "$confdir/runtime/"
    config="-DVX_CFG_NUM_CORES=$c -DVX_CFG_NUM_WARPS=$w -DVX_CFG_NUM_THREADS=$t"
    echo "BUILD simx $cfg"
    if ! make -j8 -C "$build/sw/runtime/simx" DESTDIR="$confdir/runtime" CONFIGS="$config" > "$confdir/build-simx.log" 2>&1; then
        tail -n 12 "$confdir/build-simx.log" | cut -c1-250
        printf 'BUILD_FAIL simx c%s-w%s-t%s\n' "$c" "$w" "$t" >> "$out/status.log"
        continue
    fi
    for block in 16 "$nt"; do
      kernel_dir=$data
      if [[ "$block" != 16 ]]; then kernel_dir=$data/sweep-kernels/nt$block; fi
      for n in 1 16; do
        log=$confdir/simx-nt${block}-b${n}.log
        echo "RUN simx $cfg nt=$block batch=$n"
        if (cd "$confdir" && env VORTEX_DRIVER=simx LD_LIBRARY_PATH="$confdir/runtime:$tools/llvm-vortex/lib" \
            timeout 240 "$data/full_host" "$data" seed20261022 packed "$c" "$w" "$t" "$n" "$block" "$kernel_dir") > "$log" 2>&1; then
            grep -E '^PIPELINE|^PASSED!' "$log"
            printf 'PASS simx c%s-w%s-t%s nt=%s batch=%s\n' "$c" "$w" "$t" "$block" "$n" >> "$out/status.log"
        else
            rc=$?;tail -n 12 "$log"
            printf 'FAIL simx c%s-w%s-t%s nt=%s batch=%s exit=%s\n' "$c" "$w" "$t" "$block" "$n" "$rc" >> "$out/status.log"
        fi
      done
    done
done
