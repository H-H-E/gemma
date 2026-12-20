#!/bin/bash
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
export LD_LIBRARY_PATH="$PWD/work/reader:$BASE/build/bin"
export CONFIRM=1
python inputs.py
work/measure-compact work/pm_64_0.e2c results/confirm/pm_64_0 2>logs/paired-pm64.log
bash analyze.sh
python -B verify_quality.py pm_64_0 --confirm >results/confirm/pm_64_0.quality.json
unset CONFIRM
export BANK=1
python inputs.py
work/measure-compact work/pu_12_0.e2c results/bank/pu_12_0 2>logs/paired-pu12.log
bash analyze.sh
unset BANK
python inputs.py
