#!/bin/bash
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
tag="${1:?specify a recipe tag}"
test -f "recipes/$tag.json"
if [[ "$tag" == reserved* ]]; then python guard.py "$tag"; fi
if [[ "$tag" == "mean12" ]];then
  python mean_control.py
  exit 0
fi
if grep -q depth_base64 "recipes/$tag.json"; then
  if grep -q '"pca": true' "recipes/$tag.json" && [[ ! -f work/pca.q5 ]];then
    OPENBLAS_NUM_THREADS=2 OMP_THREAD_LIMIT=2 python pca.py
  fi
  script=blocks
elif grep -q ple_lsb_base64 "recipes/$tag.json";then
  script=ple
else
  script=compact
fi
python "$script.py" "$BASE/Q4_0.gguf" "recipes/$tag.json" "work/$tag.gguf"
