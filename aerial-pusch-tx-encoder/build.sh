#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
build=$base/build
out=$HOME/vortex-aerial-tx-encoder-20261125
mkdir -p "$out";cd "$out"
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf"
       --gcc-toolchain="$tools/riscv32-gnu-toolchain" -Xclang -target-feature -Xclang +xvortex
       -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
       -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions
       -ffp-contract=off -nostartfiles -nostdlib -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG
       -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32
       -I"$base/sw/kernel/include" -I"$build/sw" -I"$build/hw" -I"$base/sw/common")
for i in 0 1 2 3; do
    printf -v addr '0x%x' "$((0x84000000+i*0x10000))"
    links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
          "$build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
    if [[ ! -e stage$i.vxbin || "$src/kernel.cpp" -nt stage$i.vxbin || "$src/args.h" -nt stage$i.vxbin || "$src/build.sh" -nt stage$i.vxbin ]]; then
        "$clang" "${flags[@]}" -DTXENC_STAGE="$i" -c "$src/kernel.cpp" -o stage$i.o
        "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o pre$i.elf
        read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
        "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o stage$i.elf
        OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" stage$i.elf stage$i.vxbin
    fi
done
