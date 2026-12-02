#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
backend=${1:-simx};c=${2:-2};w=${3:-4};t=${4:-32};nt=${5:-128}
out=$HOME/vortex-aerial-decoder-20261125
symout=$HOME/vortex-aerial-symbol-20261125
# Initial preparation (also validates the standalone Zc224 regression).
if [[ ! -e "$out/manifest.json" ]]; then bash "$src/run.sh" "$backend" z224 "$c" "$w" "$t" "$nt"; fi
export VORTEX_SYMBOL_EXPORT_FINAL="$out/$backend-link50-device-llr.bin"
bash "$src/../aerial-pusch-symbol/run.sh" "$backend" link50 "$c" "$w" "$t" 1 "$nt"
bash "$src/run.sh" "$backend" link50 "$c" "$w" "$t" "$nt" "$VORTEX_SYMBOL_EXPORT_FINAL"
