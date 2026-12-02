#!/usr/bin/env bash
set -uo pipefail
cd "${VORTEX_ROOT:-$HOME/vortex}/build" || exit 1
results=${VORTEX_TEST_RESULTS:-$HOME/vortex-local-20261125-results}
mkdir -p "$results"
backend=${1:-simx}
shift || true
if [[ $# -eq 0 ]]; then set -- vecadd dotproduct sgemm conv3; fi
status=0
for app in "$@"; do
    echo "=== $backend / $app ==="
    start=$SECONDS
    bash ci/blackbox.sh --driver="$backend" --cores=2 --perf=1 --app="$app" > "$results/$backend-$app.log" 2>&1
    rc=$?
    echo "$backend $app exit=$rc wall_seconds=$((SECONDS-start))" | tee -a "$results/test-status.log"
    if [[ $rc -ne 0 ]]; then
        tail -n 16 "$results/$backend-$app.log"
        status=1
    else
        grep -E 'PASSED|Passed|PERF:|elapsed|time:|cycles=' "$results/$backend-$app.log" | tail -n 20 || true
    fi
done
exit "$status"
