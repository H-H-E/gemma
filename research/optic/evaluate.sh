#!/bin/bash
# No answer key is passed to either executable.
source init.sh
python -B panels.py stress >work/stress.in
python -B mcq.py >work/exam.txt
for name in "$@"; do
  MODEL=work/body.e2c
  SIDE="work/$name.ople"
  case "$name" in
    ref) MODEL=$BASE/Q4_0.gguf; SIDE=-;;
    bridge) MODEL=$RR/work/bridge.e2c; SIDE=-;;
  esac
  echo "$name" "$(date -u)"
  work/mcq "$MODEL" "$SIDE" "work/$name" < work/exam.txt 2>"logs/$name.log"
  work/diagnostic "$MODEL" "$SIDE" "work/$name" < work/stress.in 2>"logs/${name}diag.log"
  tail -1 "work/$name.mcq.time.csv"
  tail -1 "work/$name.time.csv"
done
