#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
export VORTEX_FFT_ROOT=${VORTEX_FFT_ROOT:-$HOME/vortex-fft-20261126}
export VORTEX_OFFICIAL_ROOT=${VORTEX_OFFICIAL_ROOT:-$HOME/vortex-official-notebook-20261125/profiles/rb273-mcs2}
export VORTEX_RUNTIME=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
export VORTEX_DRIVER=simx
export LD_LIBRARY_PATH="$VORTEX_RUNTIME:$VORTEX_FFT_ROOT:$VORTEX_OFFICIAL_ROOT:$HOME/vortex-tools/llvm-vortex/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$src:$src/../aerial-reference:$src/../aerial-vortex-official-notebook:$HOME/vortex-aerial-ldpc-20261125/python-deps:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export VORTEX_CP_POLL_TIMEOUT_S=${VORTEX_CP_POLL_TIMEOUT_S:-180}
cd "$VORTEX_FFT_ROOT"
python3 -u "$src/test_aerial_link.py"
