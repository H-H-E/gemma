"""Choose complete BPE paths with no access to evaluation text."""
import json,os
from pathlib import Path
import numpy as np
from compact import Model,N,encode_mask
from data import tok,pud,SRC

BUDGETS=[49152,65536,81920,98304,114688]


def ancestry(model):
    # Replay the minimum-rank BPE merge on the isolated piece. This is a
    # heuristic for pre-tokenized spans and does not assume rank = frequency.
    words=[x.decode() for x in model.tokens]
    index={x:i for i,x in enumerate(words)}
    rank={(int(i),int(j)):(r,int(k)) for r,(i,j,k) in enumerate(model.edges) if model.valid[r]}
    parents={}
    for t,w in enumerate(words):
        if len(w)<2 or t<512 or model.types[t]!=1:continue
        ids=[index.get(c,-1) for c in w]
        while len(ids)>1:
            best=len(rank)+1
            step=None
            for j in range(len(ids)-1):
                pair=(ids[j],ids[j+1])
                match=rank.get(pair)
                if match and match[0]<best:
                    best,step=match[0],(j,pair,match[1])
            if step is None:break
            j,pair,out=step
            parents[out]=pair
            ids[j:j+2]=[out]
    return words,parents


def masks(m):
    counts=np.load('work/train.npz')
    freq=counts['wiki']+counts['ewt']
    words,parents=ancestry(m)
    singles=np.array([len(w)==1 for w in words])
    fixed=(np.arange(N)<512)|(m.types!=1)|singles
    # Shared descendants contribute to the same parent's estimated traffic.
    # Positive tie break towards a shorter then lower-ID piece.
    length=np.array(list(map(len,words)))
    descending=sorted(parents,key=lambda x:-len(words[x]))
    def propagate(direct):
        visits=direct.astype(float).copy()
        for i in descending:
            for p in parents[i]:visits[p]+=visits[i]
        return visits
    # A lexical backoff for rare spelling, identifier, casing and whitespace variants.
    norm=[w.lstrip('▁').casefold() for w in words]
    family={}
    for i in np.flatnonzero(freq):
        family[norm[i]]=family.get(norm[i],0)+int(freq[i])
    latin=np.array([w.replace('▁',' ').isascii() for w in words])
    prior=latin*(1/(1+np.arange(N)/30000.)+np.array(
          [0.24*np.log1p(family.get(k,0)) if len(k)>1 else 0 for k in norm]))
    for label,score in [('freq',freq),('path',propagate(freq)),
                        ('family',propagate(counts['wiki']+4*counts['ewt']+prior))]:
        idx=np.lexsort((np.arange(N),length if label!='freq' else np.zeros(N),-score,~fixed))
        for n in BUDGETS:
            k=np.zeros(N,bool)
            k[idx[:n]]=True
            yield label,n,k


def comparison(ref,seq,idx,ok):
    original=sum(map(len,ref))
    actual=sum(map(len,seq))
    equal=sum(np.array_equal(a,idx[b]) for a,b in zip(ref,seq))
    supported=np.zeros(N,bool)
    supported[idx]=True
    covered=sum(supported[a].all() for a in ref)
    return dict(docs=len(seq),exact=int(ok.sum()),same_ids=int(equal),
                covered=int(covered),original=original,tokens=actual,
                expansion=actual/original-1)


if __name__=='__main__':
    import csv
    m=Model(SRC/'Q4_0.gguf')
    rows=pud('dev')
    reference,ok=tok(m.path,rows,'dev-ref')
    assert ok.all()
    masks_dir=Path('work/masks')
    masks_dir.mkdir(exist_ok=True)
    stats=[]
    for label,n,mask in masks(m):
        tag=f'{label}{n//1024}'
        p=Path('work/preview.gguf')
        info=m.build(mask,p,True)
        seq,ok=tok(p,rows,tag+'-dev')
        comp=comparison(reference,seq,np.flatnonzero(mask),ok)
        print(tag,info['bytes'],comp['same_ids'],comp['covered'],comp['exact'],round(100*comp['expansion'],3),flush=True)
        stats.append(dict(tag=tag,**info,**comp))
        (masks_dir/(tag+'.json')).write_text(json.dumps(dict(tag=tag,mask_lsb_base64=encode_mask(mask)))+'\n')
        p.unlink()
    with open('results/dev.csv','w') as f:
        w=csv.DictWriter(f,lineterminator='\n',fieldnames=stats[0])
        w.writeheader()
        w.writerows(stats)
