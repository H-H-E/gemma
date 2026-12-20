#!/bin/bash
set -euo pipefail
tag="${1:?specify a tag}"
export BASE="${BASE:-$PWD/work/base}"
export CONFIRM=1
mkdir -p results/confirm
(cd confirm; sha256sum -c SHA256SUMS)
python inputs.py
LD_LIBRARY_PATH="$BASE/build/bin" work/measure "$BASE/Q4_0.gguf" results/confirm/base 2>logs/confirm-base.log
LD_LIBRARY_PATH="$PWD/work/reader:$BASE/build/bin" work/measure-compact "work/$tag.e2c" "results/confirm/$tag" 2>"logs/confirm-$tag.log"
python score.py
python trace.py
python stats.py
unset CONFIRM
python inputs.py
