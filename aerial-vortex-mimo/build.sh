#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${VORTEX_MIMO_ROOT:-$HOME/vortex-mimo-20261126}
base=${VORTEX_ROOT:-$HOME/vortex};tools=${VORTEX_TOOLS:-$HOME/vortex-tools};runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
mkdir -p "$out/assets";cd "$out"
export LD_LIBRARY_PATH="$tools/llvm-vortex/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf" --gcc-toolchain="$tools/riscv32-gnu-toolchain" -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions -ffp-contract=off -nostartfiles -nostdlib -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 -I"$base/sw/kernel/include" -I"$base/build/sw" -I"$base/build/hw" -I"$base/sw/common")
compile(){
  local file=$1 index=$2 stage=$3 name=$4 include=$5 addr
  printf -v addr '0x%x' "$((0x93000000+index*0x40000))"
  local links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr" "$base/build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
  local extra=();if [[ $index -ge 8 ]];then extra+=(-DVORTEX_MIMO_LAYER_CODEWORD);fi
  "$clang" "${flags[@]}" "${extra[@]}" -I"$include" -DSTAGE="$stage" -c "$file" -o "$name.o"
  "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o "$name-start.o"
  "$clang" "${flags[@]}" "$name-start.o" "$name.o" "${links[@]}" -o "$name-pre.elf"
  local startup;read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" "$name-pre.elf")"
  "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o "$name-start.o"
  "$clang" "${flags[@]}" "$name-start.o" "$name.o" "${links[@]}" -o "$name.elf"
  OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" "$name.elf" "$name.vxbin"
}
for i in $(seq 0 7);do
  if [[ ! -e assets/stage$i.vxbin || "$src/kernel.cpp" -nt assets/stage$i.vxbin || "$src/args.h" -nt assets/stage$i.vxbin ]];then compile "$src/kernel.cpp" "$i" "$i" "assets/stage$i" "$src";fi
done
g++ -std=c++17 -O2 -fPIC -shared -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" -I"$base/build/sw" "$src/host.cpp" -L"$runtime" -lvortex -Wl,-z,defs -o libmimo_vortex.next.so
mv libmimo_vortex.next.so libmimo_vortex.so
if [[ $# -eq 3 ]];then
  rb=$1;mcs=$2;layers=$3;profile="$out/rb${rb}-mcs${mcs}-l${layers}";mkdir -p "$profile"
  python3 "$src/prepare.py" "$profile" "$rb" "$mcs" "$layers"
  for i in $(seq 0 7); do cp "assets/stage$i.vxbin" "$profile/stage$i.vxbin";done
  source="$src/../aerial-vortex-official-notebook/kernel.cpp";stages=(0 1 13 14 2 9 10 11 12)
  for i in $(seq 0 8);do
    j=$((8+i));compile "$source" "$j" "${stages[i]}" "$profile/stage$j" "$profile"
  done
fi
