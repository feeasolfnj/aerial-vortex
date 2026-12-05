#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(cd "$src/.." && pwd)
out=${VORTEX_MEAS_ROOT:-$HOME/vortex-measurement-20261126}
sdk=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
oai=${OAI_SOURCE:-$work/../xsai-channel-rvv-publish-20261106/vendor/openairinterface5g}
bench=${XSAI_BENCHMARK:-$work/../xsai-module-benchmark}
base=${VORTEX_ROOT:-$HOME/vortex};tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
mkdir -p "$out/assets";cd "$out"
if [[ ${1:-} == --aerial-only ]];then
  test -f "$sdk/5GModel/nr_matlab/shared/measureRssi.m"
else
  PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps python3 "$src/prepare.py" "$oai" "$bench" "$sdk" "$out/assets"
  g++ -O2 -std=c++17 -mavx2 -ffp-contract=off -fno-strict-aliasing -fPIC -shared assets/oai_reference.cpp -o liboai_reference.so
fi
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf" --gcc-toolchain="$tools/riscv32-gnu-toolchain"
       -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
       -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions -ffp-contract=off -nostartfiles -nostdlib
       -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32
       -I"$base/sw/kernel/include" -I"$base/build/sw" -I"$base/build/hw" -I"$base/sw/common")
for i in $(seq 0 5);do
  printf -v addr '0x%x' "$((0x8e000000+i*0x20000))"
  links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
         "$base/build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
  "$clang" "${flags[@]}" -DSTAGE="$i" -c "$src/kernel.cpp" -o stage$i.o
  "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
  "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o pre$i.elf
  read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
  "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
  "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o stage$i.elf
  OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" stage$i.elf "assets/stage$i.vxbin"
done
g++ -std=c++17 -O2 -fPIC -shared -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" -I"$base/build/sw" "$src/host.cpp" -L"$runtime" -lvortex -Wl,-z,defs -o libmeasurement_vortex.so
