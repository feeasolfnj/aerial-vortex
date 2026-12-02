#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
variant=${1:-bitwise}
case "$variant" in bitwise) suffix=;; packed) suffix=-packed;; *) exit 2;; esac
for backend in simx rtlsim; do
    for seed in seed20261022 seed42 seed0; do
        bash "$src/run_full.sh" "$backend" "$seed" "$variant"
    done
    if bash "$src/run_full.sh" "$backend" negative "$variant"; then
        echo "ERROR: negative reference unexpectedly passed" >&2
        exit 3
    else
        rc=$?
        test "$rc" -eq 1
        grep -q 'VERIFY rate_selection_bit_errors=1 final_bit_errors=1' "$HOME/vortex-aerial-full-20261125/$backend-negative$suffix.log"
        echo "$backend: intentional one-bit reference error correctly rejected"
    fi
done
