#!/usr/bin/env bash
set -uo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
base=${VORTEX_ROOT:-$HOME/vortex}
build=$base/build
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
data=$HOME/vortex-aerial-full-20261125
out=$HOME/vortex-aerial-sweep-20261125
mkdir -p "$out"

# One shared, fixed-profile native LDPC binary, and specialized caller
# kernels with identical algorithms but different workgroup sizes.
for nt in 16 32 64 128; do
    echo "PREPARE block_threads=$nt"
    if ! VORTEX_FULL_BUILD_ONLY=1 VORTEX_FULL_BLOCK_THREADS=$nt bash "$src/run_full.sh" simx seed20261022 packed > "$out/prepare-nt$nt.log" 2>&1; then
        tail -n 20 "$out/prepare-nt$nt.log";exit 2
    fi
done

run_one() {
    local c=$1 w=$2 t=$3 nt=$4 batch=$5 backend=${6:-simx}
    local name=c${c}-w${w}-t${t} confdir=$out/c${c}-w${w}-t${t}
    local dir=$data
    if [[ "$nt" != 16 ]]; then dir=$data/sweep-kernels/nt$nt; fi
    local log=$confdir/$backend-nt${nt}-b${batch}.log
    echo "RUN $backend $name nt=$nt batch=$batch"
    if ( cd "$confdir" && env VORTEX_DRIVER="$backend" LD_LIBRARY_PATH="$confdir/runtime:$tools/llvm-vortex/lib" \
        timeout 240 "$data/full_host" "$data" seed20261022 packed "$c" "$w" "$t" "$batch" "$nt" "$dir" ) > "$log" 2>&1; then
        grep -E '^PIPELINE|^PASSED!' "$log"
        printf 'PASS %s %s nt=%s batch=%s\n' "$backend" "$name" "$nt" "$batch" >> "$out/status.log"
    else
        local rc=$?
        tail -n 12 "$log"
        printf 'FAIL %s %s nt=%s batch=%s exit=%s\n' "$backend" "$name" "$nt" "$batch" "$rc" >> "$out/status.log"
        return 1
    fi
}

build_config() {
    local c=$1 w=$2 t=$3 backend=$4
    local confdir=$out/c${c}-w${w}-t${t}
    mkdir -p "$confdir/runtime"
    local config="-DVX_CFG_NUM_CORES=$c -DVX_CFG_NUM_WARPS=$w -DVX_CFG_NUM_THREADS=$t"
    if [[ "$c:$w:$t" == 1:4:4 ]]; then
        cp "$build/sw/runtime/libvortex.so" "$confdir/runtime/"
        cp "$build/sw/runtime/libvortex-$backend.so" "$confdir/runtime/"
        cp "$build/sw/runtime/lib$backend.so" "$confdir/runtime/"
    elif [[ ! -e "$confdir/runtime/libvortex-$backend.so" ]]; then
        echo "BUILD $backend c=$c w=$w t=$t"
        cp "$build/sw/runtime/libvortex.so" "$confdir/runtime/"
        if ! THREADS=4 make -j8 -C "$build/sw/runtime/$backend" DESTDIR="$confdir/runtime" CONFIGS="$config" > "$confdir/build-$backend.log" 2>&1; then
            tail -n 12 "$confdir/build-$backend.log" | cut -c1-220
            printf 'BUILD_FAIL %s c%s-w%s-t%s\n' "$backend" "$c" "$w" "$t" >> "$out/status.log"
            return 1
        fi
    fi
}

# The one-core default is the baseline. Keep the 16-thread block in the core
# sweep. For each nondefault warp/lane config, compare the same block against
# a larger block matching the per-core hardware-thread capacity.
configs=(1:4:4 2:4:4 4:4:4 8:4:4 16:4:4 2:8:4 2:16:4 2:4:8 2:4:16 2:4:32 4:8:16)
for config in "${configs[@]}"; do
    IFS=: read -r c w t <<< "$config"
    if ! build_config "$c" "$w" "$t" simx; then continue; fi
    nt=$((w*t))
    for b in 1 16; do run_one "$c" "$w" "$t" 16 "$b" simx || true; done
    if (( nt>16 )); then
        for b in 1 16; do run_one "$c" "$w" "$t" "$nt" "$b" simx || true; done
    fi
done

# Cross-check representative configurations in the RTL model, without
# building the largest RTL variants on the host. The exact same binaries and
# references are used as in SimX.
for config in 1:4:4 2:4:4 2:8:4; do
    IFS=: read -r c w t <<< "$config"
    if ! build_config "$c" "$w" "$t" rtlsim; then continue; fi
    nt=$((w*t))
    run_one "$c" "$w" "$t" "$nt" 1 rtlsim || true
done
echo DONE
