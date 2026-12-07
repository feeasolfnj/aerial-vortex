#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
export VORTEX_OFFICIAL_BASE=${1:?new independent output base required}
for spec in 4:2 4:14 50:2 51:9 48:14 25:20 127:14 273:2; do
  bash "$here/../../aerial-vortex-official-notebook/build.sh" "${spec%:*}" "${spec#*:}"
done
