#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
out=${VORTEX_OFFICIAL_BASE:-$HOME/vortex-official-notebook-20261125}
export VORTEX_CP_POLL_TIMEOUT_S=90
for p in '50 2' '51 9' '48 14' '25 20' '273 2' '127 14'; do
  read -r rb mcs <<< "$p"
  bash "$src/build.sh" "$rb" "$mcs" > "$out/build-rb${rb}-mcs${mcs}.log" 2>&1
  VORTEX_RB=$rb VORTEX_MCS=$mcs bash "$src/run.sh" --preflight-only
done
echo VORTEX_ALL_PROFILES_PASSED!
