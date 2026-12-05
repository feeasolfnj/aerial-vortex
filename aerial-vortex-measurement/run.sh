#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${VORTEX_MEAS_ROOT:-$HOME/vortex-measurement-20261126}
runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
export VORTEX_MEAS_ROOT=$out VORTEX_DRIVER=${VORTEX_DRIVER:-simx}
export LD_LIBRARY_PATH="$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib"
export PYTHONPATH="$src:$src/../aerial-reference:$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}"
python3 -u "$src/test_measurement.py" "$@" 2>&1 | tee "$out/run-$VORTEX_DRIVER.log"
