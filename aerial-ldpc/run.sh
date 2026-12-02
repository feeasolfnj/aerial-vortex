#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
build=$base/build
out=${AERIAL_LDPC_OUT:-$HOME/vortex-aerial-ldpc-20261125}
aerial=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
mkdir -p "$out"

export HIP_CLANG_PATH=$tools/llvm-vortex/bin
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$tools/chipstar/lib:$tools/pocl/lib:$build/sw/runtime:$tools/llvm-vortex/lib
# Generate the local ICD descriptor rather than shipping a machine-specific path.
printf '%s\n' "$tools/pocl/lib/libpocl.so.2.14.0" > "$out/pocl.icd"
export OCL_ICD_VENDORS="$out/pocl.icd"
export CHIP_BE=opencl CHIP_PLATFORM=0 CHIP_DEVICE=0
export POCL_IGNORE_CL_STD=1 POCL_VORTEX_XLEN=32 LLVM_PREFIX=$tools/llvm-vortex
export POCL_PATH_LLVM_SPIRV=$tools/llvm-vortex/bin/llvm-spirv
export POCL_VORTEX_BINTOOL="OBJCOPY=$tools/llvm-vortex/bin/llvm-objcopy $base/sw/kernel/scripts/vxbin.py"
export POCL_VORTEX_CFLAGS="--target=riscv32-unknown-elf -O3 -mcmodel=medany --sysroot=$tools/riscv32-gnu-toolchain/riscv32-unknown-elf --gcc-toolchain=$tools/riscv32-gnu-toolchain -fno-rtti -fno-exceptions -nostartfiles -nostdlib -fdata-sections -ffunction-sections -I$build/sw -I$build/hw -I$base/sw/kernel/include -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 -DNDEBUG -D__VORTEX__ -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all -march=rv32imaf -mabi=ilp32f"
export POCL_VORTEX_LDFLAGS="-fuse-ld=lld -Wl,-z,norelro -Wl,-Bstatic,--gc-sections,-T$base/sw/kernel/scripts/link32.ld,--defsym=STARTUP_ADDR=0x80000000 $build/sw/kernel/libvortex2.a -L$tools/libc32/lib -lm -lc $tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a"
export VORTEX_DRIVER=${1:-simx}
shift || true

if [[ ! -e "$out/reference.bin" ]]; then
    python3 "$src/generate_vectors.py" "$aerial/cuPHY/src/cuphy/error_correction/nrLDPC.cuh" "$out"
fi
if [[ ! -x "$out/ldpc_port" || "$src/ldpc_port.cpp" -nt "$out/ldpc_port" ]]; then
    "$tools/chipstar/bin/hipcc" -std=c++17 -O2 --offload-pointer-width=32 \
      --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 --hip-path="$tools/chipstar" \
      -L"$tools/chipstar/lib" -Wl,-rpath,"$tools/chipstar/lib" \
      -Wl,-rpath-link,"$build/sw/runtime" -Wl,-rpath-link,"$tools/pocl/lib" \
      -Wl,-rpath-link,"$tools/llvm-vortex/lib" "$src/ldpc_port.cpp" -o "$out/ldpc_port" \
      2>&1 | tee "$out/compile.log"
fi

cd "$out"
if [[ $# == 0 ]]; then set -- 1 8 0 16; fi
"$out/ldpc_port" "$out" "$@" 2>&1 | tee "$out/${VORTEX_DRIVER}-$1-$2-$3-$4.log"
