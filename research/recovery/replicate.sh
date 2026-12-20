#!/bin/bash
source init.sh
(cd specialist/replication && sha256sum -c SHA256SUMS)
python - <<'PY'
from common import *
folder=Path('specialist/replication')
for f,h in json.loads(Path('results/specialist/frozen.json').read_text()).items():assert digest(f)==h
t=read(folder/'test.tsv')
c=read(folder/'controls.tsv')
assert (len(t),len(c))==(96,16)
old=[r for tag in ('train','test','val') for r in read('specialist/'+tag+'.tsv')]
assert not {w['word'].casefold() for w in old}&{w['word'].casefold() for w in t}
pool=old+read('specialist/test-controls.tsv')+read('synthetic/train_chat.tsv')+read('blind1/prompts.tsv')+read('blind2/prompts.tsv')+read(CP/'confirm/chat.tsv')
assert not {w['prompt'].strip().casefold() for w in pool}&{w['prompt'].strip().casefold() for w in t+c}
Path('work/rep.prompts').write_text(''.join(r['prompt']+'\n' for r in t+c))
files=['work/rep.prompts','recipes/guarded.json','recipes/syllables.json','specialist/replication/SHA256SUMS','recipes/lean.json','special.cpp']
Path('results/specialist/rep_frozen.json').write_text(json.dumps({k:digest(k) for k in files},indent=2)+'\n')
PY
for tag in orig lean syllables guarded;do
  m=work/lean.e2c
  a=-
  if [[ $tag == orig ]];then m="$BASE/Q4_0.gguf";fi
  if [[ $tag == syllables || $tag == guarded ]];then a=work/$tag.q4;fi
  echo "$tag replication"
  nice -n 5 work/special "$m" "$a" "work/rep_$tag" <work/rep.prompts 2>"logs/rep_$tag"
  cp "work/rep_$tag.csv" results/specialist/
done
