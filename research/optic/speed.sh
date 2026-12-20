#!/bin/bash
source init.sh
python -B control_copy.py
out=results/speed.csv
echo 'tag,doc,inputs,load_ms,first_ms,steps,decode_ms,tps,peak_kib,top,xor' >"$out"
for a in ref spread tiered micro optic restore small frequency bridge;do
  m=work/body.e2c
  c="work/$a.ople"
  if [[ "$a" == ref ]];then m=work/ref.e2c;c=-;fi
  if [[ "$a" == bridge ]];then m="$RR/work/bridge.e2c";c=-;fi
  work/bench "$m" "$c" "$a" <speed.tsv >>"$out" 2>"logs/$a.speed.log"
  tail -1 "$out"
done
