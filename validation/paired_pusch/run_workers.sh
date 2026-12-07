#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
vectors=$1
out=$2
workers=${3:-4}
mkdir -p "$out"
pids=()
for ((i=0;i<workers;i++)); do
  python3 -u "$here/run_vortex_vectors.py" --vectors "$vectors" --out "$out" \
    --worker "$i" --workers "$workers" --tx-check first >"$out/worker-$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    status=1
    tail -n 30 "$out/worker-$i.log" >&2
  fi
done
if ((status)); then exit 1; fi
python3 "$here/summarize.py" --vectors "$vectors" --results "$out"
