#!/bin/bash
set -euo pipefail
export CP=${CP:-"$(cd ../compact && pwd)"}
export RR=${RR:-"$(cd ../recovery && pwd)"}
export BASE=${BASE:-"$CP/work/base"}
export LD_LIBRARY_PATH="$CP/work/reader:$BASE/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$RR:$CP:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=5
mkdir -p work logs results recipes
for f in tokenize quant.so train.npz eng.npz; do
  if [[ -e "$CP/work/$f" ]]; then ln -sfn "$CP/work/$f" "work/$f"; fi
done
