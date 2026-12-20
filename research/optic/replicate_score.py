"""Second-panel estimates and balanced pooled comparisons, including paired changes."""
from common import *
import sys
from math import comb
D=Path('results/second')
MODELS='ref optic tiered spread bridge micro'.split()
def collect():
    q=read('work/second.tsv')
    assert digest('work/second.tsv')==json.loads(Path('tasks/replication.json').read_text())['test_sha256']
    save([dict(doc=i,task=r['task'],id=r['id'],gold=r['gold']) for i,r in enumerate(q)],D/'labels.csv')
def retention(s,r):return np.minimum(1,s/r).prod(axis=0)**.25
def pct(f):return round(100*float(f),5)
def data():
    tasks=['piqa','mmlu_redux','arc_challenge','boolq']
    scores={a:[] for a in MODELS}
    ids=set();hashes=set()
    for key,path,folder in [('index','results/labels.csv',Path('results/raw')),('replication',D/'labels.csv',D)]:
        keys=read(path);index=read('tasks/'+key+'.tsv')
        assert len(keys)==len(index)==160
        assert [x['task'] for x in keys]==[k for k in tasks for _ in range(40)]
        for j,(r,q) in enumerate(zip(keys,index)):
            assert r['id']==q['id'] and q['task']==r['task'] and int(r['doc'])==j
            assert q['id'] not in ids and q['sha256'] not in hashes
            ids.add(q['id']);hashes.add(q['sha256'])
        for task in tasks:
            y=np.unique([i['gold'] for i in keys if i['task']==task],return_counts=True)[1]
            assert y.min()==y.max() and y.sum()==40
        for a in MODELS:
            records=read(folder/f'{a}.mcq.csv')
            assert len(records)==len(keys)
            if a=='ref':base=records
            correct=[]
            for j,(r,q) in enumerate(zip(records,keys)):
                n=2 if q['task'] in ('piqa','boolq') else 4
                v=np.array([float(r[c]) for c in 'abcd'[:n]])
                assert (r['doc'],r['n'],r['batch'])==(str(j),base[j]['n'],base[j]['batch'])
                assert int(r['choices'])==n and np.isfinite(v).all()
                assert 'ABCD'[v.argmax()]==r['pred']
                correct.append(r['pred']==q['gold'])
            scores[a].append(np.asarray(correct).reshape(4,40))
    rows=[];pairs=[]
    for p,panel in enumerate(['replication','pooled']):
        rng=np.random.default_rng(9683+p)
        draws=[rng.integers(40,size=(20000,40)) for _ in range(4*(p+1))]
        obs={};dist={};answer={}
        for a in MODELS:
            matrices=scores[a] if p else scores[a][1:]
            y=answer[a]=np.hstack(matrices)
            correct=y.sum(1)
            # Retrace independently within each task and panel.
            counts=sum(np.vstack([z[j,draws[4*i+j]].sum(1) for j in range(4)]) for i,z in enumerate(matrices))
            if a=='ref':
                ref=y;rc=correct;rd=counts
                assert rd.min()>0
            obs[a]=retention(correct,rc)
            dist[a]=retention(counts,rd)
            lo,hi=np.quantile(dist[a],[.025,.975])
            rows.append(dict(panel=panel,tag=a,**dict(zip(tasks,correct)),n=y.size,
                             correct=y.sum(),accuracy=pct(y.mean()),retention=pct(obs[a]),low=pct(lo),high=pct(hi),
                             kept=int((ref&y).sum()),kept_pct=pct((ref&y).sum()/ref.sum()),
                             losses=int((ref&~y).sum()),gains=int((~ref&y).sum()),raw_ratio=pct(y.sum()/ref.sum())))
            print(panel,a,correct,y.sum(),pct(obs[a]))
        for a in ('spread','micro'):
            for b in ('optic','tiered','bridge','ref'):
                x,y=answer[a],answer[b]
                win,loss=int((x&~y).sum()),int((~x&y).sum())
                lo,hi=np.quantile(dist[a]-dist[b],[.025,.975])
                pr=min(1.,sum(comb(win+loss,i) for i in range(min(win,loss)+1))*2./2**(win+loss))
                pairs.append(dict(panel=panel,candidate=a,comparator=b,wins=win,losses=loss,
                                  acc_gap=pct(x.mean()-y.mean()),p_two_sided=round(pr,7),
                                  retention_gap=pct(obs[a]-obs[b]),low=pct(lo),high=pct(hi)))
    save(rows,'results/replication.csv')
    save(pairs,'results/replication_pairs.csv')
if __name__=='__main__':
    if '--collect' in sys.argv:collect()
    data()
