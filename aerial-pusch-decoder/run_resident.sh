#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
backend=${1:-simx};c=${2:-2};w=${3:-4};t=${4:-32};nt=${5:-128}
out=$HOME/vortex-aerial-decoder-20261125
symout=$HOME/vortex-aerial-symbol-20261125
# Build/prepare first if this computer has not yet run the independent stages.
if [[ ! -e "$out/manifest.json" || ! -e "$symout/stage4.vxbin" || ! -e "$symout/link50/rx.bin" ]]; then
    bash "$src/run_link.sh" simx "$c" "$w" "$t" "$nt"
fi
bash "$src/run.sh" "$backend" link50 "$c" "$w" "$t" "$nt" "resident:$symout"
