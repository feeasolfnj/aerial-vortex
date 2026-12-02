#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${VORTEX_UCI_ROOT:-$HOME/vortex-pusch-uci-20261127};base=${VORTEX_ROOT:-$HOME/vortex};tools=${VORTEX_TOOLS:-$HOME/vortex-tools};runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
mimo="$src/../aerial-vortex-mimo";ctrl="$src/../aerial-vortex-control";coding="$src/../aerial-vortex-official-notebook"
mkdir -p "$out/assets";cd "$out"
export LD_LIBRARY_PATH="$tools/llvm-vortex/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$src:$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}";export PYTHONDONTWRITEBYTECODE=1
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf" --gcc-toolchain="$tools/riscv32-gnu-toolchain" -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions -ffp-contract=off -nostartfiles -nostdlib -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 -I"$base/sw/kernel/include" -I"$base/build/sw" -I"$base/build/hw" -I"$base/sw/common")
compile(){
  local file=$1 index=$2 stage=$3 name=$4 include=$5 addr;shift 5
  printf -v addr '0x%x' "$((0x96000000+index*0x40000))"
  local links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr" "$base/build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
  "$clang" "${flags[@]}" "$@" -I"$include" -DSTAGE="$stage" -c "$file" -o "$name.o"
  "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o "$name-start.o"
  "$clang" "${flags[@]}" "$name-start.o" "$name.o" "${links[@]}" -o "$name-pre.elf"
  local startup;read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" "$name-pre.elf")"
  "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o "$name-start.o"
  "$clang" "${flags[@]}" "$name-start.o" "$name.o" "${links[@]}" -o "$name.elf"
  OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" "$name.elf" "$name.vxbin"
}
common(){ local file=$1 id=$2 stage=$3 include=$4; if [[ ! -e assets/stage$id.vxbin || "$file" -nt assets/stage$id.vxbin || "$include/args.h" -nt assets/stage$id.vxbin ]];then compile "$file" "$id" "$stage" "assets/stage$id" "$include";fi; }
for i in $(seq 0 7);do common "$mimo/kernel.cpp" "$i" "$i" "$mimo";done
for i in $(seq 0 2);do common "$src/kernel.cpp" "$((17+i))" "$i" "$src";done
stages=(7 8 9 10 22 23 24 25 15)
for i in $(seq 0 8);do common "$ctrl/kernel.cpp" "$((20+i))" "${stages[i]}" "$ctrl";done
common "$src/kernel.cpp" 29 3 "$src";common "$src/kernel.cpp" 30 4 "$src"
g++ -std=c++17 -O2 -fPIC -shared -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" -I"$base/build/sw" "$mimo/host.cpp" -L"$runtime" -lvortex -Wl,-z,defs -o libmimo_vortex.next.so
mv libmimo_vortex.next.so libmimo_vortex.so
for case_name in "$@";do
  python3 "$src/make_case.py" "$case_name" "$out"
  profile="$out/$case_name"
  for i in $(seq 0 7) $(seq 17 30);do cp "assets/stage$i.vxbin" "$profile/stage$i.vxbin";done
  code_stages=(0 1 13 14 2 9 10 11 12)
  for i in $(seq 0 8);do j=$((8+i));compile "$coding/kernel.cpp" "$j" "${code_stages[i]}" "$profile/stage$j" "$profile" -DVORTEX_MIMO_LAYER_CODEWORD -DVORTEX_PUSCH_UCI_UNSCRAMBLED;done
done
