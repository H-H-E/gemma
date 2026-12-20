#!/bin/bash
source init.sh
for tag in orig lean syllables guarded;do
  m=work/lean.e2c
  a=-
  if [[ $tag == orig ]];then m="$BASE/Q4_0.gguf";fi
  if [[ $tag == syllables || $tag == guarded ]];then a=work/$tag.q4;fi
  for part in exam seen;do
    echo "$tag $part"
    nice -n 5 work/special "$m" "$a" "work/${part}_$tag" <work/$part.prompts 2>"logs/${part}_$tag"
    cp "work/${part}_$tag.csv" results/specialist/
  done
done
