#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd);work=$(cd "$src/.." && pwd)
out=${VORTEX_FFT_ROOT:-$HOME/vortex-fft-20261126}
sdk=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
oai=${OAI_TOOLS_SOURCE:-$work/../xsai-channel-rvv-publish-20261106/vendor/openairinterface5g/openair1/PHY/TOOLS}
bench=${XSAI_BENCHMARK:-$work/../xsai-module-benchmark}
base=${VORTEX_ROOT:-$HOME/vortex};tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
mkdir -p "$out/assets";cd "$out"
export LD_LIBRARY_PATH="$tools/llvm-vortex/lib:${LD_LIBRARY_PATH:-}"
if [[ ${1:-} == --aerial-only ]];then
  test -f "$sdk/5GModel/nr_matlab/util/bluestein_fft.m"
  test -f "$sdk/5GModel/nr_matlab/util/bluestein_ifft.m"
else
  PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps python3 "$src/prepare.py" "$out/assets" "$oai" "$bench" "$sdk"
  "$tools/llvm-vortex/bin/clang" --target=riscv64-linux-gnu --gcc-toolchain=/usr -march=rv64gcv -mabi=lp64d -O2 -std=gnu11 -I"$oai" -static "$src/rvv_reference.c" -lm -o rvv_reference
  if [[ ${SKIP_RVV_REFERENCE:-0} != 1 ]];then
    qemu=${QEMU_RISCV64:-qemu-riscv64}; if [[ -x "$out/qemu-riscv64-static.download" && ! ${QEMU_RISCV64+x} ]];then qemu="$out/qemu-riscv64-static.download"; fi
    "$qemu" --version | head -1 | tee assets/qemu-version.log
    "$qemu" -cpu rv64,v=true,vlen=256,elen=64,vext_spec=v1.0 ./rvv_reference assets/q15-input.bin assets/q15-reference.bin assets/q15-twiddle.bin 9 | tee assets/rvv-reference.log
  fi
fi
clang=$tools/llvm-vortex/bin/clang++
flags=(--target=riscv32-unknown-elf --sysroot="$tools/riscv32-gnu-toolchain/riscv32-unknown-elf" --gcc-toolchain="$tools/riscv32-gnu-toolchain"
       -Xclang -target-feature -Xclang +xvortex -Xclang -target-feature -Xclang +zicond -mllvm -disable-loop-idiom-all
       -march=rv32imaf -mabi=ilp32f -O3 -mcmodel=medany -fno-rtti -fno-exceptions -ffp-contract=off -nostartfiles -nostdlib
       -fdata-sections -ffunction-sections -D__VORTEX__ -DNDEBUG -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32
       -I"$base/sw/kernel/include" -I"$base/build/sw" -I"$base/build/hw" -I"$base/sw/common")
for i in $(seq 0 12);do
  printf -v addr '0x%x' "$((0x90000000+i*0x20000))"
  links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
         "$base/build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
  if [[ ! -e assets/stage$i.vxbin || "$src/kernel.cpp" -nt assets/stage$i.vxbin || "$src/args.h" -nt assets/stage$i.vxbin ]];then
    "$clang" "${flags[@]}" -DSTAGE="$i" -c "$src/kernel.cpp" -o stage$i.o
    "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
    "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o pre$i.elf
    read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
    "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
    "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o stage$i.elf
    OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" stage$i.elf "assets/stage$i.vxbin"
  fi
done
g++ -std=c++17 -O2 -fPIC -shared -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" -I"$base/build/sw" "$src/host.cpp" -L"$runtime" -lvortex -Wl,-z,defs -o libfft_vortex.next.so
mv libfft_vortex.next.so libfft_vortex.so
