#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$HOME/vortex-cuphy-api-20261125
backend=${1:-simx};positive_only=${2:-0}
case "$backend" in simx|rtlsim) ;; *) exit 2;; esac
runtime=$HOME/vortex-aerial-sweep-20261125/c2-w4-t32/runtime
export LD_LIBRARY_PATH=$runtime:$out:$HOME/vortex-tools/llvm-vortex/lib
export VORTEX_DRIVER=$backend
export CUPHY_VORTEX_ASSET_DIR=$out/assets
cd "$out"
ldd ./api_smoke | tee "$out/$backend-deps.txt"
if grep -E 'libcuda(rt)?\.so|libnvrtc\.so|libnvidia' "$out/$backend-deps.txt"; then echo 'Unexpected NVIDIA dependency'; exit 2; fi
stdbuf -oL -eL ./api_smoke $HOME/vortex-aerial-frontend-20261125 $HOME/vortex-aerial-decoder-20261125 "$positive_only" 2>&1 | tee "$out/$backend-api.log"
