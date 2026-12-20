"""Paired topic resampling and full-prefix scores using the saved token rows."""
from pathlib import Path
import csv,sys
import numpy as np

ARMS=('reference','target128','target1024','energy_control','random_control')
PUD=('zh','ja','en','ar','fr','ko')

def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def summarize(out):
    manifest=read(out/'manifest.csv')
    assert len(manifest)==104
    rows=read(out/'eval.csv')
    byarm={a:np.zeros((104,7),dtype=float) for a in ARMS}
    expected={}
    seen=set()
    for r in rows:
        a=r['trial']
        d,k=int(r['doc']),int(r['pos'])
        assert 0<=d<104 and 0<=k<=16 and (a,d,k) not in seen
        seen.add((a,d,k))
        top,ref,target=map(int,(r['top'],r['ref_top'],r['target']))
        loss,base,kl=map(float,(r['nll'],r['ref_nll'],r['kl']))
        if a=='reference':
            expected[d,k]=(r['input'],target,top,loss)
        assert expected[d,k]==(r['input'],target,ref,base)
        if k:
            byarm[a][d]+=[1,loss-base,kl,top==target,ref==target,top!=ref,base]
    assert len(seen)==len(ARMS)*len(expected)
    ix={p:np.array([i for i,m in enumerate(manifest) if m['panel']==p])
        for p in (*PUD,'hans','hant','mix','latin')}
    rng=np.random.default_rng(19126)
    draws={n:rng.integers(0,n,(10000,n)) for n in (12,8)}
    table=[]
    contrast={}
    for a,totals in byarm.items():
        assert np.all(totals[:,0]>0)
        deltas={}
        for p,indices in ix.items():
            x=totals[indices]
            n,delta,kl,hits,ref,flips,loss=x.sum(axis=0)
            boot=x[draws[len(x)]].sum(axis=1)
            effects=np.r_[delta/n,boot[:,1]/boot[:,0]]
            deltas[p]=effects
            low,high=np.quantile(100*np.expm1(effects[1:]),[.025,.975])
            table.append(dict(mask=a,panel=p,positions=int(n),
                              ppl_change_pct=100*np.expm1(effects[0]),
                              ppl_lo=low,ppl_hi=high,kl_nats=kl/n,
                              accuracy_change_pp=100*(hits-ref)/n,top_flips=int(flips)))
        contrast[a]=deltas['zh']-np.mean([deltas[p] for p in PUD[1:]],axis=0)
    write(out/'neurons.csv',table)
    result=[]
    for t in ARMS[1:]:
        for c in (('reference','energy_control','random_control') if t=='target1024' else ('reference',)):
            pair=contrast[t]-contrast[c]
            lo,hi=np.quantile(pair[1:],[.025,.975])
            result.append(dict(target=t,control=c,delta_nll_contrast_nats=pair[0],ci_lo=lo,ci_hi=hi))
    write(out/'contrasts.csv',result)
    questions=read(Path(__file__).resolve().parents[1]/'results/chat.csv')
    answers=[]
    for r in read(out/'chat.csv'):
        item=questions[int(r['doc'])]
        text=bytes.fromhex(r['hex']).decode('utf8',errors='replace')
        v=text.strip()
        if item['group']!='copy':
            v=v.rstrip('.。!?！？，،؟').strip()
        ok=r['finished']=='1' and v in item['accepted'].split('|')
        answers.append(dict(doc=r['doc'],group=item['group'],arm=r['trial'],
                            finished=r['finished'],reply=text,match=ok))
    assert len(answers)==100
    write(out/'answers.csv',answers)

if __name__=='__main__':
    summarize(Path(sys.argv[1]))
