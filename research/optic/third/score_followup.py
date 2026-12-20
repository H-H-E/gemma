"""Report the third disjoint comparison separately from the original experiment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from common import *
from math import comb
D=Path('results/third')
MODELS='ref optic tiered restore tier_restore'.split()
def pct(x):return round(100*float(x),5)
def exact(w,l):
    return round(min(1.,sum(comb(w+l,k) for k in range(min(w,l)+1))*2/2**(w+l)),7)
def run():
    if '--collect' in sys.argv:
        assert digest('work/third.tsv')==json.loads(Path('third/manifest.json').read_text())['test_sha256']
        save([dict(doc=i,task=q['task'],id=q['id'],gold=q['gold']) for i,q in enumerate(read('work/third.tsv'))],D/'labels.csv')
    Y=read(D/'labels.csv')
    tasks=['piqa','mmlu_redux','arc_challenge','boolq']
    allrows=[x for k in ('tasks/index.tsv','tasks/replication.tsv','third/index.tsv') for x in read(k)]
    assert len(allrows)==len({r['id'] for r in allrows})==len({r['sha256'] for r in allrows})==480
    assert [r['id'] for r in Y]==[r['id'] for r in allrows[-160:]]
    assert [r['task'] for r in Y]==[task for task in tasks for _ in range(40)]
    for task in tasks:
        counts=np.unique([r['gold'] for r in Y if r['task']==task],return_counts=True)[1]
        assert counts.min()==counts.max()
    sizes={r['tag']:int(r['bytes']) for r in read('results/summary.csv')}
    sizes['tier_restore']=json.loads(Path('third/model.json').read_text())['bytes']
    rng=np.random.default_rng(9683)
    sample=rng.integers(0,40,(4,20000,40))
    answers={};boots={};ret={};out=[];pairs=[]
    for tag in MODELS:
        pred=read(D/f'{tag}.mcq.csv')
        assert len(pred)==160
        if tag=='ref':rp=pred
        assert sum(int(x['n']) for x in pred)==9229
        for j,(v,q) in enumerate(zip(pred,Y)):
            k=2 if q['task'] in ('piqa','boolq') else 4
            assert (v['doc'],v['batch'],v['n'])==(str(j),rp[j]['batch'],rp[j]['n'])
            logits=np.array([float(v[c]) for c in 'abcd'[:k]])
            assert int(v['choices'])==k and np.isfinite(logits).all() and v['pred']=='ABCD'[logits.argmax()]
        a=answers[tag]=np.array([x['gold']==y['pred'] for x,y in zip(Y,pred)]).reshape(4,40)
        c=a.sum(1)
        resamp=a[np.arange(4)[:,None,None],sample].sum(2)
        if tag=='ref':base=a;orig=c;denom=resamp
        assert (denom>0).all()
        b=boots[tag]=np.minimum(1.,resamp/denom).prod(0)**.25
        cap=ret[tag]=np.minimum(1.,c/orig).prod()**.25
        lo,hi=np.quantile(b,[.025,.975])
        out.append(dict(tag=tag,bytes=sizes[tag],saving_pct=round(100*(1-sizes[tag]/sizes['ref']),8),**dict(zip(tasks,c)),
                        correct=int(c.sum()),accuracy=pct(a.mean()),retention=pct(cap),low=pct(lo),high=pct(hi),
                        kept=int((a&base).sum()),kept_pct=pct((a&base).sum()/base.sum()),gains=int((a&~base).sum()),losses=int((~a&base).sum())))
        print(out[-1])
    name='tier_restore'
    for tag in MODELS[:-1]:
        x,y=answers[name],answers[tag];w,l=int((x&~y).sum()),int((~x&y).sum())
        lo,hi=np.quantile(boots[name]-boots[tag],[.025,.975])
        pairs.append(dict(candidate=name,comparator=tag,wins=w,losses=l,accuracy_gap=pct(x.mean()-y.mean()),
                          p_two_sided=exact(w,l),retention_gap=pct(ret[name]-ret[tag]),low=pct(lo),high=pct(hi)))
    save(out,D/'summary.csv');save(pairs,D/'pairs.csv')
if __name__=='__main__':run()
