#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$HOME/vortex-aerial-decoder-20261125
backend=${1:-simx};c=${2:-2};w=${3:-4};t=${4:-32};nt=${5:-128}
if [[ -e "$out/$backend-link50-device-llr.bin" ]]; then
  bash "$src/run.sh" "$backend" link50 "$c" "$w" "$t" "$nt" "$out/$backend-link50-device-llr.bin"
else
  bash "$src/run_link.sh" "$backend" "$c" "$w" "$t" "$nt"
fi
for case_id in z224 link50-errors link50-badcrc link50-noisy; do
  bash "$src/run.sh" "$backend" "$case_id" "$c" "$w" "$t" "$nt"
done
