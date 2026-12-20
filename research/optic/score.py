"""Recompute paired quality and resource tables from frozen CSVs, no model access."""
from collect import D,MODELS
from common import *
from math import comb,log,exp
from pack import ORIG
def pct(a):return round(100*float(a),5)
def score():
    labels=read('results/labels.csv')
    orig_index=read('tasks/index.tsv')
    assert len(labels)==len(orig_index)==160
    assert all(r['id']==s['id'] and r['task']==s['task'] for r,s in zip(labels,orig_index))
    tasks=list(dict.fromkeys(x['task'] for x in labels))
    cuts=[np.array([i for i,q in enumerate(labels) if q['task']==k]) for k in tasks]
    for j,ix in enumerate(cuts):
        assert len(ix)==40
        q=np.unique([labels[i]['gold'] for i in ix],return_counts=True)[1]
        assert q.max()==q.min()
    t=read('stress/texts.tsv');qs=read('stress/prompts.tsv')
    g={q['id']:q['gold'] for q in read('stress/gold.tsv')}
    sizes={d['tag']:int(d['bytes']) for f in ('sizes','tier_sizes') for d in read('results/'+f+'.csv')}
    sizes['ref']=ORIG
    sizes['bridge']=json.loads((ROOT/'recipes/bridge.json').read_text())['package']['bytes']
    answers={};full=[];details=[];flips=[];capped={};bootstrap={}
    rng=np.random.default_rng(9683)
    # A paired draw uses the same indices on every model.
    draw=[rng.choice(ix,(20000,len(ix))) for ix in cuts]
    for name in MODELS:
        mc=read(D/f'{name}.mcq.csv')
        loss=read(D/f'{name}.loss.csv')
        gen=read(D/f'{name}.chat.csv')
        assert len(mc)==160 and len(loss)==495 and len(gen)==32
        cols=('a','b','c','d')
        scores=np.array([[float(r[k]) for k in cols] for r in mc])
        assert np.isfinite(scores).all()
        for j,r in enumerate(mc):
            k=2 if labels[j]['task'] in ('boolq','piqa') else 4
            assert k==int(r['choices']) and int(r['doc'])==j and r['pred']==chr(65+np.argmax(scores[j,:k]))
        assert sum(int(r['n']) for r in mc)==9596
        if name=='ref':
            rm=mc;rl=loss;rg=gen
        assert all((r['n'],r['batch'])==(s['n'],s['batch']) for r,s in zip(mc,rm))
        assert all(all(r[k]==s[k] for k in ('doc','pos','input','target')) for r,s in zip(loss,rl))
        assert all(r['doc']==str(i) and r['prompt_tokens']==rg[i]['prompt_tokens'] for i,r in enumerate(gen))
        correct=np.array([x['gold']==y['pred'] for x,y in zip(labels,mc)])
        chat=np.array([r['stopped']=='1' and bytes.fromhex(r['reply_hex']).decode('utf8',errors='replace').strip()==g[q['id']] for r,q in zip(gen,qs)])
        loss_sum=np.bincount([int(x['doc']) for x in loss],[float(x['nll']) for x in loss],minlength=24)
        tok=np.bincount([int(x['doc']) for x in loss],minlength=24)
        assert len(loss_sum)==24 and np.isfinite(loss_sum).all()
        bp=lambda z:float(loss_sum[z].sum()/log(2)/sum(len(t[i]['text'].encode('utf8')) for i in z))
        bpb=bp(np.arange(24))
        answers[name]=correct
        counts=np.array([correct[ix].sum() for ix in cuts])
        sampled=np.stack([correct[d].sum(1) for d in draw])
        if name=='ref':
            ref,base,rs,rc,ob=correct,counts,sampled,chat,bpb
            assert np.all(rs>0)
        boot=np.minimum(1.,sampled/rs).prod(axis=0)**.25
        ret=min(1.,float(np.minimum(1.,counts/base).prod()**.25))
        capped[name]=ret;bootstrap[name]=boot
        lo,hi=np.quantile(boot,[.025,.975])
        prob=[]
        for j,r in enumerate(mc):
            s=scores[j,:int(r['choices'])]
            prob.append(np.logaddexp.reduce(s)-s[ord(labels[j]['gold'])-65])
        n=correct.sum()
        full.append(dict(tag=name,bytes=sizes[name],saving_pct=round(100*(1-sizes[name]/ORIG),9),
                         **dict(zip(tasks,map(int,counts))),correct=int(n),accuracy=pct(n/160),
                         retention=pct(ret),low=pct(lo),high=pct(hi),raw_ratio=pct(n/ref.sum()),
                         kept=int((ref&correct).sum()),kept_pct=pct((ref&correct).sum()/ref.sum()),
                         losses=int((ref&~correct).sum()),gains=int((~ref&correct).sum()),
                         choice_nll=round(float(np.mean(prob)),7),chat=int(chat.sum()),
                         chat_lost=int((rc&~chat).sum()),chat_gained=int((chat&~rc).sum()),
                         bpb=round(bpb,7),bpb_delta=pct(bpb/ob-1),ppl=round(exp(loss_sum.sum()/tok.sum()),6),
                         top_agree=pct(np.mean([x['top']==y['top'] for x,y in zip(loss,rl)]))))
        for task,ix in zip(tasks,cuts):
            details.append(dict(tag=name,kind='restricted',stratum=task,n=40,correct=int(correct[ix].sum()),
                                lost=int((ref[ix]&~correct[ix]).sum()),gained=int((~ref[ix]&correct[ix]).sum()),bpb=''))
        for cat in sorted({q['category'] for q in qs}):
            ix=[j for j,q in enumerate(qs) if q['category']==cat]
            details.append(dict(tag=name,kind='greedy',stratum=cat,n=len(ix),correct=int(chat[ix].sum()),
                                lost=int((rc[ix]&~chat[ix]).sum()),gained=int((~rc[ix]&chat[ix]).sum()),bpb=''))
        for cat in sorted({q['category'] for q in t}):
            ix=[j for j,q in enumerate(t) if q['category']==cat]
            details.append(dict(tag=name,kind='text',stratum=cat,n=len(ix),correct='',lost='',gained='',bpb=round(bp(ix),7)))
        for j in np.flatnonzero(ref!=correct):
            flips.append(dict(tag=name,task=labels[j]['task'],id=labels[j]['id'],change='lost' if ref[j] else 'gained'))
        for j in np.flatnonzero(rc!=chat):
            flips.append(dict(tag=name,task='stress_'+qs[j]['category'],id=qs[j]['id'],change='lost' if rc[j] else 'gained'))
        print(name,counts,n,pct(ret),int(chat.sum()),pct(bpb/ob-1))
    pairs=[]
    for a in ('spread','micro','small','restore','frequency','bridge'):
        for b in ('ref','optic','tiered','frequency','bridge'):
            if a==b:continue
            x,y=answers[a],answers[b]
            win,lose=int((x&~y).sum()),int((~x&y).sum())
            p=min(1.,2.*sum(comb(win+lose,i) for i in range(min(win,lose)+1))/2**(win+lose))
            delta=bootstrap[a]-bootstrap[b]
            lo,hi=np.quantile(delta,[.025,.975])
            pairs.append(dict(candidate=a,comparator=b,extra_bytes=sizes[a]-sizes[b],wins=win,losses=lose,
                              delta_acc_pp=pct((win-lose)/160),p_two_sided=round(p,7),
                              delta_capped_pp=pct(capped[a]-capped[b]),low=pct(lo),high=pct(hi)))
    for key,rows in [('summary',full),('strata',details),('flips',flips),('pairs',pairs)]:
        save(rows,'results/'+key+'.csv')
if __name__=='__main__':score()
