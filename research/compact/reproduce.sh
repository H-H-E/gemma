#!/bin/bash
# Use in a fresh unpacked copy. Outputs go to work/ and a new results/ directory.
set -euo pipefail
export BASE="${BASE:-$PWD/work/base}"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=5
test -d work/reader || bash setup.sh
python download.py
if [[ -e results/recorded ]]; then echo "Use a fresh copy" >&2; exit 1; fi
mkdir -p work logs
test ! -e work/recorded || { echo "Use a fresh copy" >&2; exit 1; }
mkdir work/recorded
mv results recipes work/recorded/
mkdir results recipes
cp work/recorded/results/code.json results/
python data.py
python inputs.py
python select_vocab.py
(cd work/masks; sha256sum -c ../../work/recorded/results/selection.sha256)
python coverage.py
work/measure "$BASE/Q4_0.gguf" results/base 2>logs/base.log
export RETAIN=pu_12_0
python produce.py family80 family64 family96 freq80
python ple.py run hot32 hot64 hot16
OMP_THREAD_LIMIT=2 python pca.py
python english_prior.py
python blocks.py run z_16_4 p_16_0 zg_64_0 p_32_0 pm_48_0 pu_8_0 pu_12_0 pm_32_0
bash analyze.sh
chosen=$(python automatic.py)
if [[ "$chosen" != pu_12_0 ]]; then
    echo "Selection changed on this machine. Inspect results/locked.json before confirmation." >&2
    exit 1
fi
bash distribute.sh "$chosen"
bash confirm.sh "$chosen"
python blocks.py run zu_12_0
python mean_control.py --score
bash analyze.sh
python independent_blocks.py "$chosen" >"results/$chosen.audit.json"
python -B verify_quality.py "$chosen" >"results/$chosen.quality.json"
python -B verify_quality.py "$chosen" --confirm >"results/confirm/$chosen.quality.json"
bash bank.sh
bash distribute.sh pm_64_0
python independent_ple.py reserved >results/reserved.audit.json
python independent_blocks.py pm_64_0 >results/pm_64_0.audit.json
python verify_bank.py >results/bank/conditional.json
bash paired.sh
bash replay.sh
python independent_ple.py reserved_plus >results/reserved_plus.audit.json
python check.py
