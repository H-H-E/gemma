#!/bin/bash
# Run only after the public task cache is prepared.
source init.sh
sha256sum -c SECOND.sha256
python -B tasks/replicate.py
python -B mcq.py --input work/second.tsv >work/second.in
echo '54c67d632d8a1b1ac57522529d64293e11eebcefa97e63d8235079f8de1b9923  work/second.in' | sha256sum -c -
mkdir -p results/second
for name in ref optic tiered spread bridge micro;do
  model=work/body.e2c
  side="work/$name.ople"
  case "$name" in
    ref) model=$BASE/Q4_0.gguf;side=-;;
    bridge) model=$RR/work/bridge.e2c;side=-;;
  esac
  echo "$name" "$(date -u)"
  work/mcq "$model" "$side" "results/second/$name" <work/second.in 2>"logs/second-$name.log"
  tail -1 "results/second/$name.mcq.time.csv"
done
python -B replicate_score.py --collect
