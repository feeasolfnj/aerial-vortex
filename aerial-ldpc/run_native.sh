#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
build=$base/build
out=${AERIAL_LDPC_OUT:-$HOME/vortex-aerial-ldpc-20261125}
backend=${1:-simx}
shift || true
if [[ $# == 0 ]]; then set -- 1 8 0 16; fi
mkdir -p "$out"
if [[ ! -e "$out/reference.bin" || ! -e "$out/table.bin" ]]; then
    python3 "$src/generate_vectors.py" "${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}/cuPHY/src/cuphy/error_correction/nrLDPC.cuh" "$out"
fi
cd "$out"
export LD_LIBRARY_PATH=$build/sw/runtime:$tools/llvm-vortex/lib
export VORTEX_DRIVER=$backend
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf"
       --gcc-toolchain="$tools/riscv32-gnu-toolchain" -Xclang -target-feature -Xclang +xvortex
       -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
       -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions
       -nostartfiles -nostdlib -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG
       -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 -DAERIAL_NATIVE_KERNEL
       -I"$base/sw/kernel/include" -I"$build/sw" -I"$build/hw" -I"$base/sw/common")
links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR=0x80000000
       "$build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc
       "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")

if [[ ! -e native.vxbin || "$src/ldpc_port.cpp" -nt native.vxbin || "$src/native_args.h" -nt native.vxbin ]]; then
    "$clang" "${flags[@]}" -c "$src/ldpc_port.cpp" -o native_kernel.o
    "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o native_start.o
    "$clang" "${flags[@]}" native_start.o native_kernel.o "${links[@]}" -o native_pre.elf
    read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" native_pre.elf)"
    "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o native_start.o
    "$clang" "${flags[@]}" native_start.o native_kernel.o "${links[@]}" -o native.elf
    OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" native.elf native.vxbin
fi
if [[ ! -x native_host || "$src/native_host.cpp" -nt native_host || "$src/native_args.h" -nt native_host ]]; then
    g++ -std=c++17 -O2 -Wall -Wextra -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" \
      -I"$build/sw" "$src/native_host.cpp" -L"$build/sw/runtime" -lvortex -o native_host
fi
./native_host "$out" "$@" 2>&1 | tee "$out/native-$backend-$1-$2-$3-$4.log"
