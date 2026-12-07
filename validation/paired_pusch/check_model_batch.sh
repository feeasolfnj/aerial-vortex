#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
profiles=$1;vectors=$2;out=$3
mkdir -p "$out"
run_case() {
  local profile=$1
  VORTEX_OFFICIAL_ROOT="$profiles/$profile" python3 -u "$here/check_model_vectors.py" \
    --vectors "$vectors/$profile" --out "$out/$profile.json"
}
for group in 0 1; do
  pids=()
  if ((group==0)); then names=(rb4-mcs2 rb4-mcs14 rb50-mcs2 rb51-mcs9); else names=(rb48-mcs14 rb25-mcs20 rb127-mcs14 rb273-mcs2); fi
  for profile in "${names[@]}"; do
    run_case "$profile" >"$out/$profile.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then failed=1; tail -20 "$out/${names[$i]}.log"; fi
  done
  if ((failed)); then exit 1; fi
  for profile in "${names[@]}"; do tail -1 "$out/$profile.log"; done
done
