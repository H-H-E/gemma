#!/bin/bash
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
export BANK=1
mkdir -p results/bank
(cd bank; sha256sum -c SHA256SUMS)
python inputs.py
python -u reserve.py
bash distribute.sh reserved
export LD_LIBRARY_PATH="$BASE/build/bin"
work/measure "$BASE/Q4_0.gguf" results/bank/base 2>logs/bank-base.log
export LD_LIBRARY_PATH="$PWD/work/reader:$BASE/build/bin"
work/measure-compact work/pm_64_0.gguf results/bank/pm_64_0 2>logs/bank-pm_64_0.log
PLE_GUARD=work/reserved.guard work/measure-compact work/reserved.e2c results/bank/reserved 2>logs/bank-reserved.log
bash analyze.sh
unset BANK
python inputs.py
