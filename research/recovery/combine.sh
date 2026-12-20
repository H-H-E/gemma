#!/bin/bash
source init.sh
python combine.py prepare
for t in bridge bridge_guarded;do
    a=-
    if [[ "$t" == bridge_guarded ]];then a=work/guarded.q4;fi
    nice -n 5 work/special work/bridge.e2c "$a" "work/comb_$t" <work/combined.prompts 2>"logs/comb_$t"
    cp "work/comb_$t.csv" "results/combined/$t.csv"
done
