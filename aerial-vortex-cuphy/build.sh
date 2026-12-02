#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$HOME/vortex-cuphy-api-20261125
base=${VORTEX_ROOT:-$HOME/vortex}
aerial=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
cuda=$out/cuda-headers
runtime=$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime
front=$HOME/vortex-aerial-frontend-20261125
symbol=$HOME/vortex-aerial-symbol-20261125
dec=$HOME/vortex-aerial-decoder-20261125
enc=$HOME/vortex-aerial-tx-encoder-20261125
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
mkdir -p "$out/assets"
[[ -f "$cuda/cuda_runtime.h" ]] || { echo 'Missing CUDA ABI type headers from local development container';exit 2; }
for i in 0 1 4 5 6; do cp "$front/stage$i.vxbin" "$out/assets/front$i.vxbin"; done
for i in 0 1 2 3 4; do cp "$symbol/stage$i.vxbin" "$out/assets/symbol$i.vxbin"; done
for i in 0 1 2 3; do cp "$dec/stage-parallel-$i.vxbin" "$out/assets/decode$i.vxbin"; done
for i in 0 1 2 3; do cp "$enc/stage$i.vxbin" "$out/assets/encode$i.vxbin"; done
cp "$symbol/gold_lut.bin" "$dec/link50/table.bin" "$out/assets/"
cd "$out"
clang=$tools/llvm-vortex/bin/clang++
kflags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf" --gcc-toolchain="$tools/riscv32-gnu-toolchain"
        -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
        -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions -ffp-contract=off -nostartfiles -nostdlib
        -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32
        -I"$base/sw/kernel/include" -I"$base/build/sw" -I"$base/build/hw" -I"$base/sw/common")
for i in 0 1; do
    printf -v addr '0x%x' "$((0x85000000+i*0x10000))"
    links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
       "$base/build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
    if [[ ! -e "assets/pdsch$i.vxbin" || "$src/pdsch_kernel.cpp" -nt "assets/pdsch$i.vxbin" || "$src/pdsch_args.h" -nt "assets/pdsch$i.vxbin" ]]; then
        "$clang" "${kflags[@]}" -DPDSCH_STAGE="$i" -c "$src/pdsch_kernel.cpp" -o pdsch$i.o
        "$clang" "${kflags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${kflags[@]}" start$i.o pdsch$i.o "${links[@]}" -o pre$i.elf
        read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
        "$clang" "${kflags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${kflags[@]}" start$i.o pdsch$i.o "${links[@]}" -o pdsch$i.elf
        OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" pdsch$i.elf "assets/pdsch$i.vxbin"
    fi
done
inc=(-I"$aerial/cuPHY/src/cuphy" -I"$cuda" -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" -I"$base/build/sw")
g++ -std=c++17 -O2 -fPIC -shared "${inc[@]}" -DCUPHY_VORTEX_DEFAULT_ASSETS="\"$out/assets\"" \
    "$src/backend.cpp" "$src/python_bridge.cpp" -L"$runtime" -lvortex -Wl,-z,defs -Wl,-soname,libcuphy_vortex.so -o libcuphy_vortex.so
g++ -std=c++17 -O2 "${inc[@]}" "$src/api_smoke.cpp" -L"$out" -lcuphy_vortex -L"$runtime" -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$runtime" -o api_smoke
g++ -std=c++17 -O2 "${inc[@]}" "$src/pdsch_api_smoke.cpp" -L"$out" -lcuphy_vortex -L"$runtime" -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$runtime" -o pdsch_api_smoke
