#!/bin/bash
# Additional out-of-domain check for the frozen adapters, identical prompt sets and thread count.
source init.sh
python - <<'PY'
from common import *
for f,h in json.loads(Path('results/specialist/frozen.json').read_text()).items():
    assert digest(f)==h
with open('work/other.prompts','w') as out:
    for group in ['blind1','blind2']:
        for q in read(group+'/prompts.tsv'):print(q['prompt'],file=out)
PY
for tag in lean syllables guarded;do
    a=-
    if [[ $tag != lean ]];then a=work/$tag.q4;fi
    echo "$tag"
    nice -n 5 work/special work/lean.e2c "$a" "work/other_$tag" <work/other.prompts 2>"logs/other_$tag"
    cp "work/other_$tag.csv" results/specialist/
done
