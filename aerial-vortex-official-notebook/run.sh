#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
rb=${VORTEX_RB:-50};mcs=${VORTEX_MCS:-2}
out=${VORTEX_OFFICIAL_BASE:-$HOME/vortex-official-notebook-20261125}/profiles/rb${rb}-mcs${mcs}
log=notebook.log
if [[ -n ${VORTEX_ENABLE_MEASUREMENT+x} ]];then log=notebook-measurement.log;fi
runtime=${VORTEX_RUNTIME:-$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime}
export LD_LIBRARY_PATH=$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib
export VORTEX_DRIVER=simx
export VORTEX_OFFICIAL_ROOT="$out"
export PYTHONPATH=$src:$HOME/vortex-aerial-ldpc-20261125/python-deps
if [[ ${1:-} == --harq-test ]]; then
  python3 -u "$src/test_harq.py" 2>&1 | tee "$out/harq.log"
elif [[ ${1:-} == --preflight-only ]]; then
  python3 -u "$src/run_notebook.py" --sdk "${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}" "$@" 2>&1 | tee "$out/preflight.log"
else
  python3 -u "$src/run_notebook.py" --sdk "${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}" "$@" 2>&1 | tee "$out/$log"
fi
