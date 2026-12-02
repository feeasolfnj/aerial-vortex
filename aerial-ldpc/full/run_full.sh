#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
vectors=${AERIAL_ENCODING_VECTORS:-$(cd "$src/../.." && pwd)/fixtures}
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
build=$base/build
old=$HOME/vortex-aerial-ldpc-20261125
out=$HOME/vortex-aerial-full-20261125
backend=${1:-simx}
seed=${2:-seed20261022}
variant=${3:-bitwise}
nt=${VORTEX_FULL_BLOCK_THREADS:-16}
case "$nt" in 16|32|64|128|256) ;; *) exit 2;; esac
kernel_dir=$out
if [[ "$nt" != 16 ]]; then kernel_dir=$out/sweep-kernels/nt$nt; fi
case "$backend" in simx|rtlsim) ;; *) exit 2;; esac
case "$seed" in seed20261022|seed42|seed0|negative) ;; *) exit 2;; esac
case "$variant" in bitwise|packed) ;; *) exit 2;; esac
mkdir -p "$out"
export LD_LIBRARY_PATH=$build/sw/runtime:$tools/llvm-vortex/lib
export VORTEX_DRIVER=$backend
if [[ ! -e "$out/crc_tables_256.bin" || "$src/prepare_full.py" -nt "$out/crc_tables.bin" ]]; then
    PYTHONPATH="$old/python-deps" python3 "$src/prepare_full.py" "$vectors" "$out"
fi
test -e "$old/native.vxbin" && test -e "$old/table.bin"
mkdir -p "$kernel_dir"
cd "$kernel_dir"
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf"
       --gcc-toolchain="$tools/riscv32-gnu-toolchain" -Xclang -target-feature -Xclang +xvortex
       -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
       -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions
       -nostartfiles -nostdlib -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG
       -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32
       -I"$base/sw/kernel/include" -I"$build/sw" -I"$build/hw" -I"$base/sw/common")
for i in 1 2 3 4 5; do
    # Vortex modules are loaded at their linked device address. Keep the
    # original LDPC module at 0x80000000 and give four stages disjoint regions.
    printf -v addr '0x%x' "$((0x80000000 + i*0x10000))"
    links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
           "$build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc
           "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
    if [[ ! -e stage${i}r.vxbin || "$src/full_stage.cpp" -nt stage${i}r.vxbin || "$src/full_args.h" -nt stage${i}r.vxbin || "$src/run_full.sh" -nt stage${i}r.vxbin ]]; then
        "$clang" "${flags[@]}" -DFULL_STAGE="$i" -DFULL_BLOCK_THREADS="$nt" -c "$src/full_stage.cpp" -o stage$i.o
        "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o pre$i.elf
        read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
        "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o stage${i}r.elf
        OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" stage${i}r.elf stage${i}r.vxbin
    fi
done
cd "$out"
if [[ ! -x full_host || "$src/full_host.cpp" -nt full_host || "$src/full_args.h" -nt full_host ]]; then
    g++ -std=c++17 -O2 -Wall -Wextra -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" \
      -I"$build/sw" "$src/full_host.cpp" -L"$build/sw/runtime" -lvortex -o full_host
fi
if [[ ${VORTEX_FULL_BUILD_ONLY:-0} == 1 ]]; then exit 0; fi
if [[ "$nt" != 16 ]]; then echo 'Use the sweep driver for nondefault block sizes' >&2; exit 2; fi
if [[ "$variant" == bitwise ]]; then name="$backend-$seed.log"; else name="$backend-$seed-packed.log"; fi
./full_host "$out" "$seed" "$variant" 2>&1 | tee "$out/$name"
