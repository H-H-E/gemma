"""Third panel excludes prompts as well as source IDs from both earlier panels."""
import csv,sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path('tasks').resolve()))
import prepare as p
seed='optic-qa-20261220-third-v1'
old=[]
for name in ('index','replication'):
    with (p.HERE/f'{name}.tsv').open() as f:old+=list(csv.DictReader(f,delimiter='\t'))
used={r['id'] for r in old};texts={r['sha256'] for r in old}
pool=[r for r in p.candidates() if r['id'] not in used and r['sha256'] not in texts]
idx=Path('third/index.tsv');meta=Path('third/manifest.json')
if '--freeze' in sys.argv:
    assert not idx.exists() and not meta.exists()
    p.lengths(pool,Path(os.environ['CP'])/'work/tokenize',Path(os.environ['BASE'])/'Q4_0.gguf')
    p.SRC['seed']=seed
    chosen,stats=p.choose(pool)
else:
    available={r['id']:r for r in pool}
    with idx.open() as f:
        chosen=[dict(available[r['id']],tokens=int(r['tokens'])) for r in csv.DictReader(f,delimiter='\t')]
    stats=json.loads(meta.read_text())['tasks']
b=p.tsv(chosen,['task','id','source','row','tokens','sha256'])
t=p.tsv(chosen,['task','id','prompt','gold'])
obj=dict(seed=seed,tasks=stats,index_sha256=p.sha(b),test_sha256=p.sha(t))
if '--freeze' in sys.argv:
    idx.write_bytes(b);meta.write_text(json.dumps(obj,indent=2)+'\n')
assert b==idx.read_bytes() and obj==json.loads(meta.read_text())
assert len(chosen)==len({r['id'] for r in chosen})==160
assert len(used|{r['id'] for r in chosen})==len(texts|{r['sha256'] for r in chosen})==480
Path('work/third.tsv').write_bytes(t)
print('Frozen third panel',obj['test_sha256'],sum(r['tokens'] for r in chosen))
