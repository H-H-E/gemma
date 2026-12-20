#!/bin/bash
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
export LD_LIBRARY_PATH="$PWD/work/reader:$BASE/build/bin:${LD_LIBRARY_PATH:-}"
if [[ "$1" == *reserved* ]]; then
  python guard.py "$1"
  file=$(basename "$1")
  export PLE_GUARD="$PWD/work/${file%.*}.guard"
fi
exec work/generate-compact "$@"
