#!/bin/bash
# Full refit in a disposable COPY of the repository. Preserves archived results in work/recorded.
set -euo pipefail
cd "$(dirname "$0")"
source init.sh
if [[ -e work/recorded ]]; then echo "Use a clean checkout or extraction"; exit 2;fi
bash bootstrap.sh
(
 cd "$CP"
 python data.py
 python english_prior.py
 if [[ ! -s work/pu_12_0.e2c ]];then
    if [[ ! -s work/pu_12_0.gguf ]];then bash pack.sh pu_12_0;fi
    bash distribute.sh pu_12_0
 fi
)
source init.sh
mkdir work/recorded
mv recipes results work/recorded/
mkdir recipes results
cp work/recorded/results/pud_lengths.json results/
python prepare.py
python shortlist.py
work/impact "$BASE/Q4_0.gguf" work/pca.q5 192 <work/shortlist.txt >results/impact.csv 2>logs/impact.log
python layer_probe.py
python control.py
python build.py lean adaptive freq impact script
bash score.sh train orig lean
python fit.py lean
bash score.sh dev orig lean adaptive freq impact old lean_lora script
python summarize.py dev
python lock.py --freeze
python prepare.py blind
for panel in blind1 blind2;do bash score.sh "$panel" orig;done
bash blind.sh
python special_inputs.py
mkdir -p results/specialist
work/special work/lean.e2c - work/tune <work/tune.prompts 2>logs/special-train
cp work/tune.csv results/specialist/
OPENBLAS_NUM_THREADS=1 python special_fit.py
bash special_eval.sh
bash spillover.sh
bash replicate.sh
python special_summary.py
python subgroups.py
python refine.py
bash followup.sh
bash combine.sh
python combine.py
python storage.py
python diagnostics.py
python figures.py
bash speed.sh
echo 'Completed. Compare results/ against work/recorded/results/ before drawing conclusions.'
