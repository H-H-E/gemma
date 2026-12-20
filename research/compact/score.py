"""Recompute the paired quality screen from per-position and per-request logs."""
from collections import defaultdict
import csv,json,math
from pathlib import Path
import numpy as np
from compact import decode_mask, N
from inputs import lengths,read,ROOT
SIZE=3041378400

def load(name):
    with open(ROOT/name) as f: return list(csv.DictReader(f))

def save(name,rows):
    with open(ROOT/name,'w') as f:
        writer=csv.DictWriter(f,lineterminator='\n',fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def aggregate(tag,docs):
    runs=load(tag+'.run.csv')
    assert len(runs)==1
    run=runs[0]
    n=int(run['vocab'])
    if tag=='base':
        mask=np.ones(N,bool)
        size=SIZE
    else:
        cfg=json.loads(Path(f'recipes/{tag}.json').read_text())
        mask=decode_mask(cfg['mask_lsb_base64']) if 'mask_lsb_base64' in cfg else np.ones(N,bool)
        size=cfg['file']['bytes']
    assert mask.sum()==n
    src=np.flatnonzero(mask)
    rows=load(tag+'.loss.csv')
    losses=np.zeros(len(docs))
    tokens=[[] for t in docs]
    top=[[] for t in docs]
    for row in rows:
        i=int(row['doc'])
        assert int(row['pos'])==len(tokens[i])
        losses[i]+=float(row['nll'])/math.log(2)
        tokens[i].append(src[int(row['id'])])
        top[i].append(src[int(row['top'])])
    assert all(tokens) and np.isfinite(losses).all()
    answers=load(tag+'.chat.csv')
    gold=read('chat')
    assert len(answers)==len(gold)==24
    output=[]
    for i,(r,g) in enumerate(zip(answers,gold)):
        assert int(r['doc'])==i
        val=bytes.fromhex(r['hex']).decode('utf-8','replace')
        output.append(dict(tag=tag,id=g['id'],category=g['category'],gold=g['gold'],
                           answer=val,correct=int(val.strip()==g['gold'] and int(r['finished']))))
    bench=load(tag+'.time.csv')
    assert len(bench)==3
    if any(int(row['steps'])!=31 for row in bench):
        assert tag=='reserved'
        bench=[]
    result=dict(tag=tag,ids=n,bytes=size,saved=round(1-size/SIZE,7),
                correct=sum(a['correct'] for a in output),finished=sum(int(r['finished']) for r in answers),
                peak_KiB=int(run['maxrss_KiB']),ttft_ms=np.median([float(r['ttft_ms']) for r in bench]) if bench else '',
                tok_s=np.median([float(r['tok_s']) for r in bench]) if bench else '')
    return dict(info=result,tokens=tokens,losses=losses,top=top,output=output,mask=mask)


def main():
    docs=lengths()
    reference=aggregate('base',docs)
    mass_path=ROOT/'base.mass.f64'
    mass=np.fromfile(mass_path,'<f8') if mass_path.exists() else None
    if mass is not None:
        assert len(mass)==N and abs(mass.sum()-sum(map(len,reference['tokens'])))<1e-5
    cached=json.loads((ROOT/'mass.json').read_text()) if (ROOT/'mass.json').exists() else {}
    sizes=np.array([int(t['bytes']) for t in docs])
    groups=sorted({t['category'] for t in docs})+['all']
    assert len(docs)==88 and len(groups)==6
    report=[];scores=[];answers=[];paired=[]
    models=['base']+sorted(p.name.split('.')[0] for p in ROOT.glob('*.run.csv') if p.name!='base.run.csv')
    for tag in models:
        r=reference if tag=='base' else aggregate(tag,docs)
        summary=r['info']
        rc=reference['output']
        lost=sum(a['correct'] and not b['correct'] for a,b in zip(rc,r['output']))
        gained=sum(not a['correct'] and b['correct'] for a,b in zip(rc,r['output']))
        changed=sum(a['answer']!=b['answer'] for a,b in zip(rc,r['output']))
        answers.extend(r['output'])
        if mass is not None:
            dropped=round(float(mass[~r['mask']].sum()/mass.sum()),8)
        else:
            dropped=cached[tag]
        summary.update(lost=lost,gained=gained,changed=changed,ref_removed_mass=dropped)
        passes=lost==0
        for i,t in enumerate(docs):
            paired.append(dict(tag=tag,id=t['id'],category=t['category'],nbytes=sizes[i],
                         tokens=len(r['tokens'][i]),same_ids=int(reference['tokens'][i]==r['tokens'][i]),
                         bits=round(r['losses'][i],7),delta_bits=round(r['losses'][i]-reference['losses'][i],7)))
        for g in groups:
            sel=np.array([i for i,t in enumerate(docs) if g=='all' or t['category']==g])
            orig=sum(len(reference['tokens'][i]) for i in sel)
            tok=sum(len(r['tokens'][i]) for i in sel)
            same=[i for i in sel if r['tokens'][i]==reference['tokens'][i]]
            diff=sum(x!=y for i in same for x,y in zip(reference['top'][i],r['top'][i]))
            total=sum(len(r['tokens'][i]) for i in same)
            bits=r['losses'][sel].sum()
            baseline=reference['losses'][sel].sum()
            d=bits/baseline-1
            bpb=bits/sizes[sel].sum()
            passed=d<=(0.01 if g=='all' else 0.02)
            passes=passes and passed
            if g=='all':
                summary.update(bpb=round(bpb,6),delta=round(d,7),same_docs=len(same),tokens=tok)
            scores.append(dict(tag=tag,group=g,docs=len(sel),same_docs=len(same),bytes=sizes[sel].sum(),
                       original=orig,tokens=tok,bpb=round(bpb,7),delta=round(d,7),changed_top=diff,
                       common_positions=total,pass_loss=int(passed)))
        summary['pass_screen']=int(passes)
        report.append(summary)
        print(tag,summary['bytes'],summary['correct'],lost,changed,round(100*summary['delta'],3),
              [float(round(100*x['delta'],2)) for x in scores[-6:-1]],summary['pass_screen'])
    if mass is not None:
        (ROOT/'mass.json').write_text(json.dumps({x['tag']:x['ref_removed_mass'] for x in report},indent=2)+'\n')
    save('summary.csv',report)
    save('scores.csv',scores)
    save('answers.csv',answers)
    save('paired.csv',paired)
if __name__=='__main__':main()
