"""Compute paired text and exact-answer changes from token-level logs. No model calls."""
from common import *
import math,sys
def inputs(group):
    if group=='dev':
        names=json.loads(Path('results/dev/selected.json').read_text())
        byid={r['id']:r for r in read('synthetic/dev.tsv')}
        texts=[byid[n] for n in names];qs=read(CP/'confirm/chat.tsv')
    else:
        texts=read(group+'/texts.tsv');qs=read(group+'/prompts.tsv')
        answers={x['id']:x['gold'] for x in read(group+'/gold.tsv')}
        for x in qs:x['gold']=answers[x['id']]
        sizes=json.loads(Path('results/pud_lengths.json').read_text())[group]
        texts+=[dict(category='pud',id='pud-'+str(i*25+int(group[-1])-1),size=s) for i,s in enumerate(sizes)]
    for r in texts:
        if 'text' in r:r['size']=len(r['text'].encode())
    return texts,qs
def size(tag):
    if tag=='orig':return REF
    if tag=='old':return 1489526519
    a=json.loads(Path('recipes/'+tag+'.json').read_text())
    if tag.endswith('_lora'):return size(tag[:-5])+a['bytes']
    return a['package']['bytes']
def load(group,tag):
    p=f'results/{group}/{tag}.'
    texts,qs=inputs(group)
    ids=read(p+'loss.csv')
    out=read(p+'chat.csv')
    tm=read(p+'time.csv')[0]
    assert int(tm['tokens'])==len(ids) and int(tm['docs'])==len(texts) and int(tm['chats'])==len(qs)==len(out)
    for i,(a,b) in enumerate(zip(qs,out)):
        assert int(b['doc'])==i
        s=bytes.fromhex(b['reply_hex']).decode('utf-8','replace').strip()
        a.update(reply=s,stopped=int(b['stopped']),ok=int(b['stopped']=='1' and s==a['gold']),ttft=float(b['first_ms']))
    for r in texts:r.update(nll=0.,n=0)
    for r in ids:
        d=texts[int(r['doc'])]
        assert d['n']==int(r['pos'])
        d['n']+=1;d['nll']+=float(r['nll'])
    assert all(t['n'] and np.isfinite(t['nll']) for t in texts)
    return dict(texts=texts,qs=qs,tm=tm,ids=ids)

def summarize(groups,tags):
    rng=np.random.default_rng(575)
    base=[load(g,'orig') for g in groups]
    flat=lambda runs,k:sum([r[k] for r in runs],[])
    bt=flat(base,'texts');bq=flat(base,'qs');bi=flat(base,'ids')
    summaries=[];details=[];trials=[]
    ix=rng.integers(0,len(bt),size=(5000,len(bt)))
    for tag in tags:
        runs=[load(g,tag) for g in groups]
        t=flat(runs,'texts');q=flat(runs,'qs');ids=flat(runs,'ids')
        assert len(ids)==len(bi)
        assert all(all(x[k]==y[k] for k in ['doc','pos','input','target']) for x,y in zip(ids,bi))
        passed=True;worst=-1
        for cat in sorted({x['category'] for x in t})+['all']:
            use=lambda r:cat=='all' or r['category']==cat
            filtered=[r for r in t if use(r)]
            nll=sum(r['nll'] for r in filtered)
            bpb=nll/(sum(r['size'] for r in filtered)*math.log(2))
            rel=nll/sum(r['nll'] for r in bt if use(r))-1
            ok=rel<=(.01 if cat=='all' else .02)
            if cat!='all':worst=max(worst,rel)
            passed &= ok
            details.append(dict(tag=tag,category=cat,docs=len(filtered),positions=sum(r['n'] for r in filtered),bpb=round(bpb,7),delta_pct=round(100*rel,5),loss_pass=int(ok)))
        delta=np.array([r['nll'] for r in t])[ix].sum(1)/np.array([r['nll'] for r in bt])[ix].sum(1)-1
        lo,hi=np.quantile(delta,[.025,.975])
        lost=sum(x['ok']>y['ok'] for x,y in zip(bq,q))
        gains=sum(x['ok']<y['ok'] for x,y in zip(bq,q))
        for p,r in zip(groups,runs):
            for x in r['qs']:
                trials.append(dict(group=p,tag=tag,id=x['id'],category=x['category'],stopped=x['stopped'],correct=x['ok'],reply_hex=x['reply'].encode().hex()))
        s=size(tag)
        summaries.append(dict(tag=tag,bytes=s,saved_pct=round(100*(1-s/REF),5),
              bpb=round(bpb,7),delta_pct=round(rel*100,5),ci_low=round(100*lo,4),ci_high=round(100*hi,4),worst_pct=round(100*worst,5),
              top_changed=sum(x['top']!=y['top'] for x,y in zip(bi,ids)),positions=len(ids),correct=sum(r['ok'] for r in q),
              prompts=len(q),lost=lost,gained=gains,replies_changed=sum((x['reply'],x['stopped'])!=(y['reply'],y['stopped']) for x,y in zip(bq,q)),
              first_ms=round(float(np.median([x['ttft'] for x in q])),2),peak_kib=max(int(r['tm']['peak_kib']) for r in runs),
              passes=int(s<=LIMIT and passed and lost==0)))
    return summaries,details,trials
if __name__=='__main__':
    groups=sys.argv[1].split('+')
    tags=sys.argv[2:] or ['orig']+sorted(p.name.split('.')[0] for p in Path('results/'+groups[0]).glob('*.time.csv') if p.stat().st_size and not p.name.startswith('orig'))
    summaries,details,trials=summarize(groups,tags)
    dst=Path('results/'+('pooled' if len(groups)>1 else groups[0]))
    dst.mkdir(exist_ok=True)
    for stem,rs in [('summary',summaries),('details',details),('answers',trials)]:save(rs,dst/(stem+'.csv'))
    print((dst/'summary.csv').read_text().strip())
