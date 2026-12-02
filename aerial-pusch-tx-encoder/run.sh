#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
backend=${1:-simx};case_id=${2:-link50-front-awgn18};c=${3:-2};w=${4:-4};t=${5:-32};nt=${6:-128}
bash "$src/build.sh"
export VORTEX_FRONTEND_ENCODER_ROOT=$HOME/vortex-aerial-tx-encoder-20261125
bash "$src/../aerial-pusch-frontend/run.sh" "$backend" "$case_id" "$c" "$w" "$t" "$nt"
