#!/bin/bash
source init.sh
group=$1
shift
mkdir -p results/"$group"
for tag in "$@"; do
  name=${tag%_lora}
  model=work/$name.e2c
  case "$name" in
    orig) model=$BASE/Q4_0.gguf ;;
    old) model=$CP/work/pu_12_0.e2c ;;
  esac
  adapter=-
  if [ "$tag" != "$name" ]; then adapter=work/$name.lora; fi
  target=results/$group/$tag
  flags=()
  if [ "$group" = train ]; then target=work/${tag}_train; flags=(capture); fi
  echo "Running $group $tag"
  work/score_model "$model" "$adapter" "$target" "${flags[@]}" <"work/$group.in" 2>"logs/${tag}_$group.log"
  tail -1 "$target.time.csv"
done
