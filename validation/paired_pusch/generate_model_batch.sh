#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
model=$1
new=$2
prior=$3
out=$4
mkdir -p "$out"
for spec in 'rb4-mcs2:20' 'rb4-mcs14:20' 'rb50-mcs2:8' 'rb51-mcs9:8' 'rb48-mcs14:8' 'rb25-mcs20:8' 'rb127-mcs14:4' 'rb273-mcs2:4'; do
  profile=${spec%:*}
  count=${spec#*:}
  in="$new/$profile/assets/manifest.json"
  if [[ ! -f "$in" ]]; then in="$prior/$profile/assets/manifest.json"; fi
  octave-cli --quiet --no-init-file --no-site-file --eval \
     "addpath('$here'); generate_model_vectors('$model','$in','$out/$profile',$count);"
done
