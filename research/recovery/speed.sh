#!/bin/bash
source init.sh
mkdir -p results/speed
for i in {1..5};do
  printf 'Q\tExplain how the tilt of the Earth produces seasons. Write a detailed explanation in five sentences.\n'
done >work/speed.in
bash score.sh speed orig lean script bridge
python speed.py
