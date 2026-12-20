from common import *
import sys,math
R=Path('results/specialist')
def records(group):
    if group=='seen':return read(CP/'confirm/chat.tsv')
    if group=='exam':return read('specialist/test.tsv')+read('specialist/test-controls.tsv')
    if group=='rep':return read('specialist/replication/test.tsv')+read('specialist/replication/controls.tsv')
    if group=='other':
        out=[]
        for g in ('blind1','blind2'):
            y={r['id']:r['gold'] for r in read(g+'/gold.tsv')}
            for r in read(g+'/prompts.tsv'):
                r.update(gold=y[r['id']],id=g+'-'+r['id'])
                out.append(r)
        return out
def score():
    for f,h in json.loads((R/'frozen.json').read_text()).items():assert digest(f)==h
    rows=[];pairs=[]
    for group in ('exam','seen','other','rep'):
        if group in ('rep','other') and '--early' in sys.argv:continue
        data=records(group)
        runs={}
        for tag in (['orig'] if group!='other' else [])+['lean','syllables','guarded']:
            a=read(R/f'{group}_{tag}.csv')
            assert len(a)==len(data)
            for j,(r,s) in enumerate(zip(a,data)):
                assert j==int(r['doc'])
                reply=bytes.fromhex(r['reply_hex']).decode('utf8','replace').strip()
                r.update(reply=reply,ok=int(r['stopped']=='1' and reply==s['gold']))
            runs[tag]=a
        for tag,rs in runs.items():
            for cat in (['syllables','control'] if group in ('exam','rep') else ['all']):
                filt=[i for i,r in enumerate(data) if cat=='all' or r['category']==cat]
                n=len(filt);cur=runs[tag];base=runs['lean']
                losses=gains=changed=correct=compensated=damaged=0
                for i in filt:
                    s=data[i];r=cur[i];x=base[i]
                    assert r['n']==x['n']
                    if tag in ('syllables','guarded'):
                        assert abs(float(r['other'])-float(x['other']))<1e-4
                        if r['top']==x['top']:assert r['reply_hex']==x['reply_hex']
                    losses+=int(x['ok']>r['ok'])
                    gains+=int(x['ok']<r['ok'])
                    changed+=int((x['reply'],x['stopped'])!=(r['reply'],r['stopped']))
                    correct+=r['ok']
                    if 'orig' in runs and runs['orig'][i]['ok'] and not x['ok']:
                        damaged+=1
                        compensated+=r['ok']
                    pairs.append(dict(group=group,category=s['category'],id=s['id'],tag=tag,ok=r['ok'],reply_hex=r['reply_hex']))
                discord=gains+losses
                exact_p=min(1.,2*sum(math.comb(discord,i) for i in range(min(gains,losses)+1))/2**discord)
                rows.append(dict(group=group,category=cat,tag=tag,correct=correct,n=n,vs_lean_lost=losses,vs_lean_gained=gains,replies_changed=changed,
                                 mcnemar_exact=round(exact_p,6),baseline_lost_by_pruning=damaged if 'orig' in runs else '',correct_of_those=compensated if 'orig' in runs else ''))
    save(rows,R/'summary.csv');save(pairs,R/'answers.csv')
    print((R/'summary.csv').read_text())
if __name__=='__main__':score()
