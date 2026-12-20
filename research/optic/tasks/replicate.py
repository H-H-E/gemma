"""A second selection, disjoint by original row and normalized prompt."""
import prepare as p
import sys,csv,json
HERE=p.HERE
seed="optic-replication-20261220-02"
rows=list(p.candidates())
with (HERE/'index.tsv').open() as f:first=list(csv.DictReader(f,delimiter='\t'))
exclude={r['id'] for r in first}
hashes={r['sha256'] for r in first}
pool=[r for r in rows if r['id'] not in exclude and r['sha256'] not in hashes]
index=HERE/'replication.tsv'
meta=HERE/'replication.json'
if '--freeze' in sys.argv or '--rank' in sys.argv:
    import os
    p.lengths(pool,p.Path(os.environ['CP'])/'work/tokenize',p.Path(os.environ['BASE'])/'Q4_0.gguf')
    p.SRC['seed']=seed
    chosen,stats=p.choose(pool)
else:
    available={r['id']:r for r in pool}
    with index.open() as f:
        chosen=[dict(available[r['id']],tokens=int(r['tokens'])) for r in csv.DictReader(f,delimiter='\t')]
    stats=json.loads(meta.read_text())['tasks']
b=p.tsv(chosen,['task','id','source','row','tokens','sha256'])
t=p.tsv(chosen,['task','id','prompt','gold'])
obj=dict(seed=seed,tasks=stats,index_sha256=p.sha(b),test_sha256=p.sha(t))
if '--freeze' in sys.argv:
    assert not index.exists() and not meta.exists()
    index.write_bytes(b);meta.write_text(json.dumps(obj,indent=2)+'\n')
assert b==index.read_bytes() and obj==json.loads(meta.read_text())
assert len(chosen)==len({r['id'] for r in chosen})==160
assert not ({r['sha256'] for r in chosen}&hashes)
(HERE.parent/'work/second.tsv').write_bytes(t)
print('Disjoint replication, 160 questions',obj['test_sha256'],sum(r['tokens'] for r in chosen))
