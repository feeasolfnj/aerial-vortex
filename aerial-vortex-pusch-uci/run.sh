#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
export VORTEX_UCI_ROOT=${VORTEX_UCI_ROOT:-$HOME/vortex-pusch-uci-20261127}
export VORTEX_MIMO_ROOT="$VORTEX_UCI_ROOT"
export VORTEX_CTL_ROOT=${VORTEX_CTL_ROOT:-$HOME/vortex-control-20261125}
export VORTEX_RUNTIME=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
export VORTEX_DRIVER=${VORTEX_DRIVER:-simx}
export LD_LIBRARY_PATH="$VORTEX_RUNTIME:$VORTEX_UCI_ROOT:$HOME/vortex-tools/llvm-vortex/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$src:$src/../aerial-vortex-control:$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export VORTEX_CP_POLL_TIMEOUT_S=${VORTEX_CP_POLL_TIMEOUT_S:-180}
cd "$VORTEX_UCI_ROOT"
python3 -u "$src/pusch_uci.py" "$@"
