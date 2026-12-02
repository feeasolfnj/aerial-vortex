#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${VORTEX_RS_ROOT:-$HOME/vortex-reference-signals-20261125}
sdk=${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}
runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
export VORTEX_DRIVER=${VORTEX_DRIVER:-simx}
export VORTEX_RS_ROOT=$out
export LD_LIBRARY_PATH="$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib"
export PYTHONPATH="$src:$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}"
python3 -u "$src/test_geometry.py"
python3 -u "$src/run_notebooks.py" --sdk "$sdk" "$@" 2>&1 | tee "$out/run-$VORTEX_DRIVER.log"
