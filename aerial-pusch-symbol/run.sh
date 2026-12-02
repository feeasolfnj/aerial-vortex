#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
workspace=$(cd "$src/.." && pwd)
aerial=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
build=$base/build
out=$HOME/vortex-aerial-symbol-20261125
backend=${1:-simx};seed=${2:-seed20261022};c=${3:-2};w=${4:-4};t=${5:-32};batch=${6:-1};nt=${7:-128}
case "$backend" in simx|rtlsim) ;; *) exit 2;; esac
case "$seed" in seed20261022|seed42|seed0|negative|link50) ;; *) exit 2;; esac
mkdir -p "$out"
if [[ ! -e "$out/manifest.json" || "$src/prepare.py" -nt "$out/manifest.json" ]]; then
    PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps python3 "$src/prepare.py" \
        "${AERIAL_SYMBOL_VECTOR:-$workspace/fixtures/random-50rb.h5}" "$aerial/build-pyaerial-x86/cuPHY/src/cuphy/LUTS" "$out"
fi
runtime=$HOME/vortex-aerial-sweep-20261125/c${c}-w${w}-t${t}/runtime
if [[ ! -e "$runtime/libvortex-$backend.so" ]]; then
    echo "No prebuilt Vortex backend for $c:$w:$t $backend" >&2;exit 2
fi
export LD_LIBRARY_PATH=$runtime:$tools/llvm-vortex/lib
export VORTEX_DRIVER=$backend
cd "$out"
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf"
       --gcc-toolchain="$tools/riscv32-gnu-toolchain" -Xclang -target-feature -Xclang +xvortex
       -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
       -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions
       -ffp-contract=off -nostartfiles -nostdlib -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG
       -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32
       -I"$base/sw/kernel/include" -I"$build/sw" -I"$build/hw" -I"$base/sw/common")
for i in 0 1 2 3 4; do
    printf -v addr '0x%x' "$((0x81000000+i*0x10000))"
    links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
           "$build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
    if [[ ! -e stage$i.vxbin || "$src/kernel.cpp" -nt stage$i.vxbin || "$src/args.h" -nt stage$i.vxbin || "$src/run.sh" -nt stage$i.vxbin ]]; then
        "$clang" "${flags[@]}" -DSYMBOL_STAGE="$i" -c "$src/kernel.cpp" -o stage$i.o
        "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o pre$i.elf
        read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
        "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o stage$i.elf
        OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" stage$i.elf stage$i.vxbin
    fi
done
if [[ ! -x host || "$src/host.cpp" -nt host || "$src/args.h" -nt host ]]; then
    g++ -std=c++17 -O2 -Wall -Wextra -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" \
        -I"$build/sw" "$src/host.cpp" -L"$runtime" -lvortex -o host
fi
./host "$out" "$seed" "$c" "$w" "$t" "$batch" "$nt" 2>&1 | tee "$out/$backend-$seed-c${c}-w${w}-t${t}-b${batch}-nt${nt}.log"
