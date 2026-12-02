#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
backend=${1:-simx};c=${2:-2};w=${3:-4};t=${4:-32};nt=${5:-128}
for case_id in link50-front-flat link50-front-selective link50-front-awgn18; do
    bash "$src/run.sh" "$backend" "$case_id" "$c" "$w" "$t" "$nt"
done
