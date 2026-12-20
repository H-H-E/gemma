#!/bin/bash
# Run from research/optic after rebuilding the two-rate and restore models.
source init.sh
sha256sum -c third/lock.sha256
python -B third/freeze.py
python -B third/package.py
python -B mcq.py --input work/third.tsv >work/third.in
bash third/build.sh
mkdir -p results/third
python -B third/equivalence.py
for name in ref optic tiered restore tier_restore; do
  model=work/body.e2c; side="work/$name.ople"
  if [[ "$name" == ref ]];then model="$BASE/Q4_0.gguf";side=-;fi
  echo "$name" "$(date -u)"
  work/third_mcq "$model" "$side" "results/third/$name" <work/third.in 2>"logs/third-$name.log"
  tail -1 "results/third/$name.mcq.time.csv"
done
python -B third/score_followup.py --collect
python -B panels.py stress >work/stress.in
work/third_diagnostic work/body.e2c work/tier_restore.ople results/third/tier_restore <work/stress.in 2>logs/third-stress.log
echo 'tag,doc,inputs,load_ms,first_ms,steps,decode_ms,tps,peak_kib,top,xor' >results/third/speed.csv
work/third_bench work/body.e2c work/tier_restore.ople tier_restore <speed.tsv >>results/third/speed.csv 2>logs/third-speed.log
