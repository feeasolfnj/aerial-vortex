#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=$HOME/vortex-aerial-symbol-20261125
for seed in seed42 seed0; do
    bash "$src/run.sh" simx "$seed" 2 4 32 1 128
done
if bash "$src/run.sh" simx negative 2 4 32 1 128; then
    echo 'ERROR: corrupt reference was accepted'; exit 1
fi
grep -q 'FINAL_CHECK strict_mismatches=1 nonfinite=0 gold_errors=0' "$out/simx-negative-c2-w4-t32-b1-nt128.log"
grep -q 'FAILED! errors=' "$out/simx-negative-c2-w4-t32-b1-nt128.log"
echo 'Negative control rejected the deliberately corrupted final reference.'
bash "$src/run.sh" simx seed20261022 1 4 4 1 16
bash "$src/run.sh" simx seed20261022 8 4 32 1 128
bash "$src/run.sh" simx seed20261022 8 4 32 16 128
