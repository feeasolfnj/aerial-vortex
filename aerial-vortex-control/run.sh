#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${VORTEX_CTL_ROOT:-$HOME/vortex-control-20261125}
runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
export VORTEX_DRIVER=${VORTEX_DRIVER:-simx}
export VORTEX_CTL_ROOT=$out
export LD_LIBRARY_PATH="$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib"
export PYTHONPATH="$src:$src/../aerial-vortex-reference-signals:$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}"
mode=${1:-all}
if [[ "$mode" == all || "$mode" == control ]]; then python3 -u "$src/test_control.py" 2>&1 | tee "$out/run-$VORTEX_DRIVER.log"; fi
if [[ "$mode" == all || "$mode" == polar ]]; then python3 -u "$src/test_polar.py" 2>&1 | tee "$out/polar-$VORTEX_DRIVER.log"; fi
if [[ "$mode" == all || "$mode" == downlink ]]; then python3 -u "$src/test_downlink.py" 2>&1 | tee "$out/downlink-$VORTEX_DRIVER.log"; fi
if [[ "$mode" == all || "$mode" == uci ]]; then python3 -u "$src/test_uci.py" 2>&1 | tee "$out/uci-$VORTEX_DRIVER.log"; fi
if [[ "$mode" == all || "$mode" == f3 ]]; then python3 -u "$src/test_f3.py" 2>&1 | tee "$out/f3-$VORTEX_DRIVER.log"; fi
