#!/usr/bin/env bash
set -euo pipefail
out=$HOME/vortex-cuphy-api-20261125
readelf -d "$out/libcuphy_vortex.so" | grep NEEDED
nm -D --defined-only "$out/libcuphy_vortex.so" | grep -E 'cuphy(Create|Setup|Run|Destroy)(PuschRx|PdschTx)|cuphy(Create|Set|Get|Destroy)TensorDescriptor|cuphyVortexPy(Create|Run)(Pusch|Pdsch)'
for p in $(pgrep -x api_smoke || true); do
  if [[ -r /proc/$p/maps ]]; then
    echo "ACTIVE_PROCESS $p"
    grep -E 'lib(vortex|cuda|cudart|nvidia)' "/proc/$p/maps" | awk '{print $NF}' | sort -u || true
  fi
done
