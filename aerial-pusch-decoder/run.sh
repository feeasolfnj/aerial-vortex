#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
workspace=$(cd "$src/.." && pwd)
aerial=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
base=${VORTEX_ROOT:-$HOME/vortex}
tools=${VORTEX_TOOLS:-$HOME/vortex-tools}
build=$base/build
out=$HOME/vortex-aerial-decoder-20261125
symout=$HOME/vortex-aerial-symbol-20261125
backend=${1:-simx};case_id=${2:-link50};c=${3:-2};w=${4:-4};t=${5:-32};nt=${6:-128};in=${7:--}
crc_mode=${VORTEX_DEC_CRC_MODE:-parallel}
case "$crc_mode" in serial) par=0;; parallel) par=1;; *)exit 2;; esac
case "$backend" in simx|rtlsim) ;; *) exit 2;; esac
case "$case_id" in z224|link50|link50-errors|link50-badcrc|link50-noisy|link50-front-flat|link50-front-selective|link50-front-awgn18) ;; *) exit 2;; esac
mkdir -p "$out"
if [[ ! -e "$out/manifest.json" || "$src/prepare.py" -nt "$out/manifest.json" ]]; then
    PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps python3 "$src/prepare.py" \
      "${AERIAL_ENCODING_VECTORS:-$workspace/fixtures}/full-z224-seed20261022.h5" \
      "$aerial/cuPHY/src/cuphy/error_correction/nrLDPC.cuh" "$out" "$symout" 2>&1 | tee "$out/prepare.log"
fi
runtime=$HOME/vortex-aerial-sweep-20261125/c${c}-w${w}-t${t}/runtime
[[ -e "$runtime/libvortex-$backend.so" ]] || { echo 'Missing Vortex runtime';exit 2; }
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
for i in 0 1 2 3; do
    printf -v addr '0x%x' "$((0x82000000+i*0x10000))"
    links=(-Wl,-Bstatic,--gc-sections,-T,"$base/sw/kernel/scripts/link32.ld",--defsym=STARTUP_ADDR="$addr"
           "$build/sw/kernel/libvortex2.a" -L"$tools/libc32/lib" -lm -lc "$tools/libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a")
    bin=stage-$crc_mode-$i.vxbin
    if [[ ! -e "$bin" || "$src/kernel.cpp" -nt "$bin" || "$src/args.h" -nt "$bin" || "$src/run.sh" -nt "$bin" ]]; then
        "$clang" "${flags[@]}" -DDEC_STAGE="$i" -DDEC_PARALLEL_CRC="$par" -c "$src/kernel.cpp" -o stage$i.o
        "$clang" "${flags[@]}" -DNEED_GP -DNEED_TLS -DNEED_INITFINI -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o pre$i.elf
        read -r -a startup <<< "$(bash "$base/sw/kernel/scripts/kernel_startup.sh" "$tools/llvm-vortex/bin/llvm-objdump" pre$i.elf)"
        "$clang" "${flags[@]}" "${startup[@]}" -DKMU_ENABLE -c "$base/sw/kernel/src/vx_start.S" -o start$i.o
        "$clang" "${flags[@]}" start$i.o stage$i.o "${links[@]}" -o stage$i.elf
        OBJCOPY="$tools/llvm-vortex/bin/llvm-objcopy" python3 "$base/sw/kernel/scripts/vxbin.py" stage$i.elf "$bin"
    fi
done
if [[ ! -x host || "$src/host.cpp" -nt host || "$src/args.h" -nt host ]]; then
    g++ -std=c++17 -O2 -Wall -Wextra -I"$base/sw/runtime/include" -I"$base/sw/kernel/include" \
      -I"$build/sw" "$src/host.cpp" -L"$runtime" -lvortex -o host
fi
suffix=$crc_mode
if [[ "$in" == resident:* || "$in" == frontend:* ]]; then suffix=$crc_mode-resident; fi
if [[ -n "${VORTEX_FRONTEND_ENCODER_ROOT:-}" && "$in" == frontend:* ]]; then suffix=$crc_mode-full-TB; fi
stdbuf -oL -eL ./host "$out" "$case_id" "$c" "$w" "$t" "$nt" "$in" "$crc_mode" 2>&1 | tee "$out/$backend-$case_id-c${c}-w${w}-t${t}-nt${nt}-$suffix.log"
