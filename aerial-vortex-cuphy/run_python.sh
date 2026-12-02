#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$HOME/vortex-cuphy-api-20261125
runtime=$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime
export LD_LIBRARY_PATH=$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib
export VORTEX_DRIVER=simx
export AERIAL_BACKEND=vortex
export CUPHY_VORTEX_ASSET_DIR=$out/assets
export PYTHONPATH=$src:$HOME/vortex-aerial-ldpc-20261125/python-deps
python3 -u "$src/python_smoke.py" "$out/pdsch-fixtures" $HOME/vortex-aerial-frontend-20261125 $HOME/vortex-aerial-decoder-20261125 2>&1 | tee "$out/simx-python-api.log"
