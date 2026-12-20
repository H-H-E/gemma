#!/bin/bash
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
export BANK=1
export LD_LIBRARY_PATH="$PWD/work/reader:$BASE/build/bin"
mkdir -p results/bank/replay
python replay.py
bash distribute.sh reserved_plus
python inputs.py
PLE_GUARD=work/reserved_plus.guard work/measure-compact work/reserved_plus.e2c results/bank/replay/reserved_plus 2>logs/replay.log
python replay.py verify
unset BANK
python inputs.py
