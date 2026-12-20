#!/bin/bash
source init.sh
python lock.py
for tag in adaptive script lean lean_lora old freq impact; do
   for group in blind1 blind2; do
     bash score.sh "$group" "$tag"
   done
done
for group in blind1 blind2 blind1+blind2;do
   python summarize.py "$group" orig old freq impact adaptive script lean lean_lora
done
