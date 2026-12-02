#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$HOME/vortex-cuphy-api-20261125
backend=${1:-simx}
case "$backend" in simx|rtlsim) ;; *)exit 2;;esac
runtime=$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime
export LD_LIBRARY_PATH=$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib
export VORTEX_DRIVER=$backend
export CUPHY_VORTEX_ASSET_DIR=$out/assets
if [[ ! -e "$out/pdsch-fixtures/manifest.json" || "$src/prepare_pdsch.py" -nt "$out/pdsch-fixtures/manifest.json" ]];then
  PYTHONPATH=$HOME/vortex-aerial-ldpc-20261125/python-deps python3 "$src/prepare_pdsch.py" "${AERIAL_SDK:-$HOME/aerial-cuda-accelerated-ran}/cuPHY/src/cuphy/error_correction/nrLDPC.cuh" "$out/pdsch-fixtures"
fi
cd "$out"
ldd ./pdsch_api_smoke | tee "$out/$backend-pdsch-deps.txt"
if grep -E 'libcuda(rt)?\.so|libnvrtc\.so|libnvidia' "$out/$backend-pdsch-deps.txt";then exit 2;fi
stdbuf -oL -eL ./pdsch_api_smoke "$out/pdsch-fixtures" 2>&1 | tee "$out/$backend-pdsch-api.log"
